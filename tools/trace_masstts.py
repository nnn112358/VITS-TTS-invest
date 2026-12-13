"""MassTTS（FastPitch + BERT）と HiFi-GAN を動かし、文ごとに変数の形を記録する（中間の値は残さない）。

使い方:  uv run --no-project --python 3.13 --with torch --with librosa --with soundfile --with soxr --with pyworld --with 'setuptools<81' --with scipy --with matplotlib --with einops \\
             --with omegaconf --with pypinyin --with transformers --with tqdm --with packaging python -W ignore tools/trace_masstts.py
出力:  tools/masstts_trace.json
- 推論: train_demo.ipynb の 59, 60 番のセル（音素と BERT → FastPitch → HiFi-GAN）。重みは tools/train_masstts.py で学習したもの。
- 学習: TTSDataset で 1 文を読み、FastPitchModel.training_step を 1 回。録音は、学習に使っていない文。
- Python 3.13 を使うのは、dataset.py が locals() に値を書き込んで読み直すため。3.12 までは、行ごとに変数を見ると書き込んだ値が消える。
"""
import ast
import json
import shutil
import sys
import tempfile
import textwrap
from pathlib import Path

import numpy as np
import torch

import trace_core as tc

torch.stft = tc._stft  # NeMo は新しい API（複素数）で呼ぶので、元に戻す
import masstts_env as env  # noqa: E402

HERE = Path(__file__).resolve().parent
OUT = HERE / "masstts_trace.json"
W = env.WDIR / "masstts_aishell3"
UTT, TEXT = "SSB03800021", "开一间小精品店不会比较好吗"

_map = tc.stmt_map


def stmt_map(fname):
    """x.mul_(…) のように自分を書き換える文は、x を出力とみなす。x[条件] = 値 の条件は、出力に数えない"""
    if fname not in tc.STMTS:
        table = _map(fname)
        for node in ast.walk(ast.parse(Path(fname).read_text(encoding="utf-8"))):
            outs = None
            if isinstance(node, ast.Expr) and isinstance(node.value, ast.Call) and isinstance(f := node.value.func, ast.Attribute) and f.attr.endswith("_") and not f.attr.endswith("__"):
                base = f.value
                while isinstance(base, ast.Attribute):
                    base = base.value
                outs = [base.id] if isinstance(base, ast.Name) else None
            elif isinstance(node, (ast.Assign, ast.AugAssign)) and isinstance(t := node.targets[0] if isinstance(node, ast.Assign) else node.target, ast.Subscript) and isinstance(t.value, ast.Name):
                outs = [t.value.id]
            if outs:
                for ln in range(node.lineno, node.end_lineno + 1):
                    a, _, ins, split = table[ln]
                    table[ln] = (a, outs, list(dict.fromkeys(outs + ins)), split)
    return tc.STMTS[fname]


tc.stmt_map = stmt_map


def watch(tracer, name, module, pick=None):
    """1 行の中で呼ばれる部品の入出力を、フックで "name|out" に記録する"""
    def hook(m, args, kwargs, out):
        i, o = pick(args, kwargs, out) if pick else ({"input": args[0] if args else kwargs["input"]}, {"output": out})
        old = sys.gettrace()
        sys.settrace(None)
        tracer.data.setdefault(f"{name}|out", {"0": [{"in": {k: tc.shape(v) for k, v in i.items()}, "out": {k: tc.shape(v) for k, v in o.items()}}]})
        sys.settrace(old)
    module.register_forward_hook(hook, with_kwargs=True)


def names_of(net, voc):
    names = {id(m): n for n, m in net.named_modules() if not n.startswith("fastpitch")}
    names |= {id(m): n for n, m in net.fastpitch.named_modules()}
    names |= {id(m): f"voc.{n}".strip(".") for n, m in voc.generator.named_modules()}
    return names


def watch_seq(tracer, net):
    for n, m in net.fastpitch.named_modules():
        if isinstance(m, torch.nn.Sequential):
            for k, c in m.named_children():
                watch(tracer, f"{n}.{k}", c)
                if hasattr(c, "conv"):
                    watch(tracer, f"{n}.{k}.conv", c.conv)


def cell(i, args, ret):
    """セルのコードを関数で包む。1 行目が def になるので、記録の行番号は後で 1 つ戻す"""
    f = ROOT_TMP / f"nemo/cell{i}.py"
    f.write_text(f"def cell{i}({args}):\n" + textwrap.indent(env.cell(i).rstrip(), "    ") + f"\n    return {ret}\n", encoding="utf-8")
    ns = {}
    exec(compile(f.read_text(encoding="utf-8"), str(f), "exec"), ns)
    return ns


def check_dims(t_x, t_y):
    dims = {1, 2, 3, 4, 64, 80, 160, 192, 256, 384, 512, 513, 768, 1024, 1536}
    assert t_x not in dims and t_y not in dims and t_y % t_x, (t_x, t_y)


holder = tempfile.TemporaryDirectory()
ROOT_TMP = Path(holder.name)
g = env.setup(ROOT_TMP, numba=False)
torch.set_num_threads(8)
stat = json.loads((W / "config.json").read_text())
ckpt = torch.load(W / "model.pth", map_location="cpu", weights_only=True)
over = {k: stat[k] for k in ("pitch_mean", "pitch_std", "pitch_fmin", "pitch_fmax")}
# 高さの計算も通るように、キャッシュのない新しいフォルダを使う
net = env.fastpitch(g, env.config(W, sup_data_path=str(ROOT_TMP / "sup"), **over))
net.load_state_dict(ckpt["model"])
voc = env.vocoder(g)
T_C = len(TEXT) + 2
root = ROOT_TMP / "nemo"

# ---- 学習 ----
row = next(i for i, d in enumerate(net.ds_val.data) if UTT in d["audio_filepath"])
T_X = len(net.ds_val.data[row]["text_tokens"])
tr = tc.Tracer(names_of(net, voc), None, root)
net.train()
net.current_epoch = ckpt["epoch"]
torch.manual_seed(1234)
watch_seq(tr, net)
sys.settrace(tr)
item = net.ds_val[row]
sys.settrace(None)
batch = net.ds_val._collate_fn([item])
seen = {}
net.fastpitch.register_forward_hook(lambda m, a, o: seen.update(dur=o[8][0].int().tolist()))
sys.settrace(tr)
net.training_step(batch, 0)
sys.settrace(None)
T_Y = sum(seen["dur"])
check_dims(T_X, T_Y)

# ---- 推論 ----
net = env.fastpitch(g, env.config(W, sup_data_path=str(ROOT_TMP / "sup"), **over))
net.load_state_dict(ckpt["model"])
net.eval()
tok, lm = env.bert_model()
ti = tc.Tracer(names_of(net, voc), None, root)
watch_seq(ti, net)
ids = lambda kw: {"input_ids": kw["input_ids"]}
watch(ti, "bert", lm, lambda a, kw, o: (ids(kw), {"hidden_states[-3]": o["hidden_states"][-3]}))
watch(ti, "tok", lm, lambda a, kw, o: ({}, ids(kw)))
import pypinyin  # noqa: E402
c59 = cell(59, "raw_text", "bert, phoneme, _text")
c59.update(torch=torch, np=np, tokenizer=tok, bert_model=lm, device="cpu", lazy_pinyin=pypinyin.lazy_pinyin, Style=pypinyin.Style)
c60 = cell(60, "phoneme, bert", "audio, spectrogram")
c60.update(torch=torch, spec_gen_model=net, vocoder_model_pt=voc)
net.fastpitch.register_forward_hook(lambda m, a, o: seen.update(dur_i=(o[2][0] + .5).floor().int().tolist()))
torch.manual_seed(1234)
sys.settrace(ti)
bert, phoneme, _text = c59["cell59"](TEXT)
audio, mel = c60["cell60"](phoneme, bert)
sys.settrace(None)
I_Y = mel.shape[1]
assert bert.shape[2] == T_X and sum(seen["dur_i"]) == I_Y, (bert.shape, T_X, I_Y)
check_dims(T_X, I_Y)
for i in (59, 60):
    ti.data[f"|cell{i}"] = {str(int(k) - 1): v for k, v in ti.data[f"|cell{i}"].items()}

mods = tc.describe(net.fastpitch) | tc.describe(net.preprocessor, "preprocessor.") | tc.describe(voc.generator, "voc.") | {"bert": {"cls": type(lm).__name__, "repr": "", "own": {}, "params": sum(p.numel() for p in lm.parameters())}}
for k, m in net.named_children():
    if k.endswith("_loss_fn"):
        mods[k] = {"cls": type(m).__name__, "repr": "", "own": {}, "params": 0}
OUT.write_text(json.dumps({
    "torch": torch.__version__, "modules": mods, "dims": {"train": [T_X, T_Y], "infer": [T_X, I_Y]}, "train": tr.data, "infer": ti.data,
    "utt": {"id": UTT, "text": TEXT, "ph": [" "] + [t.lstrip("@") for t in _text] + [" "], "syms": _text, "dur": {"train": seen["dur"], "infer": seen["dur_i"]}, "tok": ["[CLS]"] + list(TEXT) + ["[SEP]"], "opts": {"pace": 1},
            "step": ckpt["step"], "epoch": ckpt["epoch"]} | over,
    "values": []}, ensure_ascii=False, separators=(",", ":")))
print(f"wrote {OUT}: T_x={T_X} T_y={T_Y}/{I_Y} T_c={T_C}", _text)
