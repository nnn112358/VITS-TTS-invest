"""Bert-VITS2 / Style-Bert-VITS2 / MeloTTS を実際に動かし、各行の変数の形と値を記録する。

使い方:  uv run --no-project --python 3.12 --with torch --with torchaudio --with librosa --with transformers --with safetensors \\
             --with pyopenjtalk-plus --with inflect --with num2words --with jaconv --with loguru --with pydantic --with pyannote.audio \\
             python -W ignore tools/trace_bert.py [bert_vits2|style_bert_vits2|melotts]
- 出力: tools/<モデル>_trace.json と tools/<モデル>_values.bin（build_vits_viz.py が読む）
- 学習: 公開されている事前学習モデルから、録音 1 文で train_and_evaluate を 1 step 実行する。ファインチューニングの最初の 1 step にあたる。
  bert_vits2        weights/bert_vits2_2.3_base/{G,D,DUR,WD}_0.pth（v2.3 の底模。Hugging Face の再配布 OedoSoldier/Bert-VITS2-2.3）
  style_bert_vits2  weights/sbv2_jp_extra_base/{G,D,WD}_0.safetensors（litagin/Style-Bert-VITS2-2.0-base-JP-Extra）
- 推論: JVNV コーパスの話者 F2 で学習した公開モデルで、同じ文を SynthesizerTrn.infer する。
  bert_vits2        weights/bert_vits2_2.3_jvnv_f2（Zuntan/JVNV-F2_Bert-VITS2_v2.3-Test）
  style_bert_vits2  weights/sbv2_jvnv_f2_jp（litagin/style_bert_vits2_jvnv）
- 録音: tools/JVNV_F2_anger_regular_36.wav（JVNV コーパス, CC BY-SA 4.0。前後の無音を切り、44.1 kHz に変換したもの）
- MeloTTS は、学習も推論も公開モデル weights/melotts_en（myshell-ai/MeloTTS-English）を使う。学習用の底模は、train.py に書かれた URL からは入手できなくなっている（404）。
  識別器の重みは公開されていないので初期値。録音は LJ001-0002（LJSpeech, パブリックドメイン）を 44.1 kHz に変換したもの。
- リポジトリは一時フォルダに写してから動かすので、repos/ の中は変わらない。
"""
from __future__ import annotations

import base64
import importlib
import json
import os
import shutil
import sys
import tempfile
import types
import wave
from pathlib import Path
from unittest.mock import MagicMock

os.environ |= {"PYTORCH_JIT": "0", "HF_HUB_OFFLINE": "1", "TOKENIZERS_PARALLELISM": "false"}
sys.dont_write_bytecode = True
import numpy as np
import torch
import torchaudio  # noqa: F401
import transformers
from librosa.filters import mel as slaney_mel
from safetensors.torch import load_file

from trace_core import MAS, Tracer, Values, describe, maximum_path_c, ns, shape

import torch._dynamo  # noqa: E402, F401  依存を差し替える前に、遅延読み込みされるものを読んでおく
transformers.AutoModel, transformers.AutoModelForMaskedLM, transformers.AutoTokenizer, transformers.DebertaV2ForMaskedLM, transformers.WavLMModel
HERE, ROOT = Path(__file__).resolve().parent, Path(__file__).resolve().parent.parent
MODEL = sys.argv[1]
SB = {"bert_vits2": False, "style_bert_vits2": True, "melotts": False}[MODEL]
ML = MODEL == "melotts"
OUT, WDIR = HERE / f"{MODEL}_trace.json", ROOT / "weights"
BERT, WAVLM = WDIR / "deberta-v2-large-japanese-char-wwm", WDIR / "wavlm-base-plus"
UTT, TEXT, STYLE = ("LJ001-0002", "in being comparatively modern.", "") if ML else ("JVNV_F2_anger_regular_36", "またお説教ですか？", "Angry")


def style_vector(wav: str) -> np.ndarray:
    """style_gen.py と同じ設定で、録音から 256 次元のスタイルベクトルを求める"""
    from pyannote.audio import Inference, Model
    with wave.open(wav) as w:
        x = np.frombuffer(w.readframes(w.getnframes()), "<i2").astype(np.float32) / 32768
        sr = w.getframerate()
    model = Model.from_pretrained(WDIR / "wespeaker-voxceleb-resnet34-LM" / "pytorch_model.bin")
    return np.asarray(Inference(model, window="whole")({"waveform": torch.from_numpy(x)[None], "sample_rate": sr}))


STYLE_REF = style_vector(str(HERE / f"{UTT}.wav")) if SB else None

TMP = tempfile.TemporaryDirectory()
REPO = Path(TMP.name) / "repo"
shutil.copytree(ROOT / "repos" / ("Style-Bert-VITS2" if SB else "MeloTTS" if ML else "Bert-VITS2"), REPO, ignore=shutil.ignore_patterns(".git", "img", "docs", "*.ipynb", "*.pickle"))
if ML:
    BERT = WDIR / "bert-base-uncased"
    sys.path.insert(0, str(REPO / "melo"))  # train.py は melo/ の中で動かす書き方になっている
else:
    jb = REPO / "bert/deberta-v2-large-japanese-char-wwm"
    shutil.rmtree(jb)
    jb.symlink_to(BERT)
os.chdir(REPO)
sys.path.insert(0, str(REPO))

# ---- 記録に関係しない依存を差し替える ----
for name in ["numba", "librosa", "librosa.util", "librosa.filters", "torch.utils.tensorboard", "tqdm", "utils", "data_utils", "config",
             "text.bert_utils", "onnxruntime", "default_style", "pyannote", "pyannote.audio", "transformers.trainer_pt_utils", "style_bert_vits2.voice",
             "g2p_en", "melo.text.japanese", "melo.download_utils"]:
    sys.modules[name] = MagicMock()
sys.modules["librosa.filters"].mel = lambda sr, n_fft, n_mels, fmin, fmax: slaney_mel(sr=sr, n_fft=n_fft, n_mels=n_mels, fmin=fmin, fmax=fmax)
sys.modules["numba"].jit = lambda *a, **k: lambda f: f
sys.modules["config"].get_config.return_value.style_gen_config.device = "cpu"
sys.modules["tqdm"].tqdm = lambda it, **k: it

if SB:
    from style_bert_vits2.constants import Languages
    from style_bert_vits2.models import commons, models_jp_extra as models, monotonic_alignment as ma
    from style_bert_vits2.nlp import bert_models, clean_text, cleaned_text_to_sequence
    from style_bert_vits2.nlp.japanese.bert_feature import extract_bert_feature as bert_feature
    from style_bert_vits2.nlp.symbols import SYMBOLS as symbols
    import losses
    import mel_processing
    import train_ms_jp_extra as train
    from style_bert_vits2.tts_model import TTSModel
    import style_gen
    setattr(ma, "__maximum_path_jit", maximum_path_c)
    LM = bert_models.load_model(Languages.JP, str(BERT)).float()  # CPU で動かすので 32 ビットにする
    bert_models.load_tokenizer(Languages.JP, str(BERT))
    norm_text, phone, tone, word2ph = clean_text(TEXT, Languages.JP, use_jp_extra=True, raise_yomi_error=False)
    phone_s = list(phone)
    phone, tone, language = cleaned_text_to_sequence(phone, tone, Languages.JP)
elif ML:
    import ast
    fn = next(f for f in ast.parse((REPO / "melo/text/japanese.py").read_text()).body if getattr(f, "name", "") == "distribute_phone")
    exec(ast.unparse(fn), vars(sys.modules["melo.text.japanese"]))  # 日本語用の依存を入れずに、英語の処理が使う 1 つの関数だけを取り出す
    sys.modules["g2p_en"].G2p.return_value = lambda w: [w] if w in ".,!?" else 1 / 0  # 辞書にない語だけが使う。ここでは句読点だけ
    AT, load_tok = transformers.AutoTokenizer, transformers.AutoTokenizer.from_pretrained
    AT.from_pretrained = lambda name: load_tok(WDIR / name)
    from melo import commons, models
    from melo.monotonic_align import core
    from melo.text import cleaned_text_to_sequence, english, english_bert
    import losses
    import mel_processing
    import train
    import melo.monotonic_align as ma
    ma.maximum_path_jit = maximum_path_c
    bert_feature = english_bert.get_bert_feature
    LM = english_bert.model = transformers.AutoModelForMaskedLM.from_pretrained(BERT, dtype=torch.float32)
    norm_text = english.text_normalize(TEXT)
    phone, tone, word2ph = english.g2p(norm_text)
    phone_s = list(phone)
    mcfg = json.loads((WDIR / "melotts_en/config.json").read_text())
    symbols = mcfg["symbols"]
    phone, tone, language = cleaned_text_to_sequence(phone, tone, "EN", {s: i for i, s in enumerate(symbols)})
else:
    import commons
    import losses
    import mel_processing
    import models
    import monotonic_align as ma
    import train_ms as train
    from text import cleaned_text_to_sequence, symbols
    from text.japanese import g2p, text_normalize
    from text.japanese_bert import get_bert_feature as bert_feature
    ma.maximum_path_jit = maximum_path_c
    from text import japanese_bert
    LM = japanese_bert.models["cpu"] = transformers.AutoModelForMaskedLM.from_pretrained(BERT, dtype=torch.float32)
    norm_text = text_normalize(TEXT)
    phone, tone, word2ph = g2p(norm_text)
    phone_s = list(phone)
    phone, tone, language = cleaned_text_to_sequence(phone, tone, "JP")
for name in ("tqdm", "pyannote", "pyannote.audio"):
    sys.modules.pop(name, None)

# ---- 入力をそろえる（infer.py / data_utils.py と同じ手順） ----
cfg = json.loads((REPO / ("configs/config_jp_extra.json" if SB else "melo/configs/config.json" if ML else "configs/config.json")).read_text())
if ML:
    assert cfg["model"] == mcfg["model"]
cfg["data"].pop("spk2id", None)
assert cfg["data"]["add_blank"]
phone, tone, language = (commons.intersperse(v, 0) for v in (phone, tone, language))
word2ph = [2 * n for n in word2ph]
word2ph[0] += 1
chars = ["_"] + [c for s in phone_s for c in (s, "_")]
T_X, T_C = len(phone), len(word2ph)
tokens = ["[CLS]", *(english.tokenizer.tokenize(norm_text) if ML else norm_text), "[SEP]"]
assert sum(word2ph) == T_X == len(chars) and len(tokens) == T_C, (word2ph, T_X, tokens)
HOP, SR = cfg["data"]["hop_length"], cfg["data"]["sampling_rate"]
SPEC, SEG = cfg["data"]["filter_length"] // 2 + 1, cfg["train"]["segment_size"]
T_W = (int(np.ceil(SEG * 16000 / SR)) - 400) // 320 + 1  # WavLM のフレーム数


def load(p):
    return load_file(p) if p.suffix == ".safetensors" else torch.load(p, map_location="cpu", weights_only=True)["model"]


def generator(p, train_mode):
    w = load(p)
    w.pop("iteration", None)
    spk = w["emb_g.weight"].shape[0] if "emb_g.weight" in w else 1
    extra = {"mas_noise_scale_initial": 0.01, "noise_scale_delta": 2e-6} if train_mode else {}
    if ML:
        extra |= {k: mcfg[k] for k in ("num_languages", "num_tones")}
    net = models.SynthesizerTrn(len(symbols), SPEC, SEG // HOP, n_speakers=spk, **extra, **cfg["model"])
    object.__setattr__(net, "module", net)  # train_ms.py は DDP で包まれた net_g.module を参照する
    r = net.load_state_dict(w, strict=False)
    miss = {".".join(k.split(".")[:2 if k.startswith("enc_p") else 1]) for k in r.missing_keys}
    assert not r.unexpected_keys and miss <= ({"emb_g", "emb_g.weight", "enc_p.style_proj"} if train_mode else {"enc_q"}), (r.unexpected_keys[:5], sorted(r.missing_keys)[:9])
    print(p.relative_to(WDIR), "話者数", spk, "重みがなく初期値のままの部品", miss)
    return net


def check_dims(t_x, t_y):
    """T_x, T_y がほかの次元と同じ数だと、どの軸が時間か区別できなくなる"""
    dims = {1, 2, 3, 4, 9, 10, 11, 13, 16, 29, 32, 64, 80, 96, 128, 192, 256, 384, 512, 768, 1024, 1025, T_C, T_W}
    assert len({t_x, t_y, T_C, T_W}) == 4 and t_x not in dims and t_y not in dims and t_y % t_x, (t_x, t_y, T_C, T_W)


def bert():
    """BERT の特徴 [1024, T_x]。中国語・英語用の入力は、どちらのリポジトリの書き方にも合わせる"""
    if SB:
        return (bert_feature(norm_text, word2ph, "cpu")[None],)
    ja = bert_feature(norm_text, word2ph, "cpu")
    if ML:
        return torch.zeros(1, 1024, T_X), ja[None]  # utils.py の get_text_for_tts_infer と data_utils.py の get_text は、使わない側にゼロを渡す
    return torch.randn(1, 1024, T_X), ja[None], torch.randn(1, 1024, T_X)  # 使わない言語には乱数を渡す実装


def tracer(net, others, values):
    names = {id(m): n for n, m in net.named_modules()}
    for prefix, m in others.items():
        names |= {id(c): f"{prefix}.{n}".strip(".") for n, c in m.named_modules()}
    return Tracer(names, values, REPO, again=("net_d", "net_wd", "sdp", "wl"))


def watch(tracer, name, module, pick=None):
    """1 行の中で呼ばれる部品や、リポジトリの外のモデルの入出力を、フックで "name|out" に記録する"""
    def hook(m, args, kwargs, out):
        i, o = pick(args, kwargs, out) if pick else ({"input": args[0]}, {"output": out})
        old = sys.gettrace()
        sys.settrace(None)
        tracer.data.setdefault(f"{name}|out", {"0": [{"in": {k: shape(v) for k, v in i.items()}, "out": {k: shape(v) for k, v in o.items()},
                                                     "vi": tracer.vals(i.items()), "vo": tracer.vals(o.items())}]})
        sys.settrace(old)
    return module.register_forward_hook(hook, with_kwargs=True)


def watch_all(tracer, net):
    hs = [watch(tracer, f"enc_p.{n}", getattr(net.enc_p, n)) for n in ("emb", "tone_emb", "language_emb")]
    ids = lambda kw: {"input_ids": kw["input_ids"]}
    return hs + [watch(tracer, "bert", LM, lambda a, kw, o: (ids(kw), {"hidden_states[-3]": o["hidden_states"][-3]})),
                 watch(tracer, "tok", LM, lambda a, kw, o: ({}, ids(kw)))]


Values.MAXL = 13  # WavLM の 13 層分
L = torch.LongTensor
buf = bytearray()
AXES = {T_C: "c", T_W: "w"}

# ---- 学習: 事前学習モデルから 1 step ----
with wave.open(str(HERE / f"{UTT}.wav")) as w:
    RATE = 22050 if ML else SR
    assert (w.getframerate(), w.getnchannels(), w.getsampwidth()) == (RATE, 1, 2)
    pcm = np.frombuffer(w.readframes(w.getnframes()), "<i2").astype(np.float32) / cfg["data"]["max_wav_value"]
if ML:
    pcm = torchaudio.functional.resample(torch.from_numpy(pcm), RATE, SR).numpy()
T_Y = len(pcm) // HOP
check_dims(T_X, T_Y)
y = torch.from_numpy(pcm[:T_Y * HOP].copy())[None]
spec = mel_processing.spectrogram_torch(y, cfg["data"]["filter_length"], SR, HOP, cfg["data"]["win_length"], center=False)
assert spec.shape == (1, SPEC, T_Y), spec.shape

ext, base = ("safetensors", WDIR / "sbv2_jp_extra_base") if SB else ("pth", WDIR / "bert_vits2_2.3_base")
hps = ns(cfg)
hps.train.bf16_run = False
torch.manual_seed(1234)
net_g = generator(WDIR / "melotts_en/checkpoint.pth" if ML else base / f"G_0.{ext}", True)
net_d, net_wd, wl = models.MultiPeriodDiscriminator(False), None, None
if not ML:
    slm = cfg["model"]["slm"]
    net_wd = models.WavLMDiscriminator(slm["hidden"], slm["nlayers"], slm["initial_channel"])
    net_d.load_state_dict(load(base / f"D_0.{ext}"))
    net_wd.load_state_dict(load(base / f"WD_0.{ext}"))
net_dur = None
if cfg["model"]["use_duration_discriminator"]:
    net_dur = models.DurationDiscriminator(192, 192, 3, 0.1, gin_channels=cfg["model"]["gin_channels"])
    if not ML:
        net_dur.load_state_dict(load(base / f"DUR_0.{ext}"))
if not ML:
    wl = losses.WavLMLoss(str(WAVLM), net_wd, SR, slm["sr"]).float()
if not SB and not ML:  # squeeze() で文の軸まで消えるので、文が 1 つのときだけ WavLM の手前で足し直す（実際の学習では 2 文以上なので起きない）
    fwd = wl.wavlm.forward
    wl.wavlm.forward = lambda input_values, **k: fwd(input_values if input_values.ndim == 2 else input_values[None], **k)
nets = [net_g, net_d, net_dur, net_wd, wl]
opt = [n and torch.optim.AdamW(n.parameters(), cfg["train"]["learning_rate"], betas=cfg["train"]["betas"], eps=cfg["train"]["eps"]) for n in nets[:3 if ML else 4]]
vt = Values(T_X, buf, AXES)
tr = tracer(net_g, ({"net_d": net_d} if ML else {"wl": wl, "net_wd": net_wd, "net_d": net_d}) | ({"net_dur_disc": net_dur} if net_dur else {}), vt)
seen = {}
net_g.register_forward_hook(lambda m, i, o: seen.update(dur=o[2][0, 0].sum(0).int().tolist(), slice=int(o[3][0])))


class Loader(list):
    batch_sampler = MagicMock()


hooks = watch_all(tr, net_g)
sys.settrace(tr)
feats = bert()
if SB:
    style_gen.inference = lambda path: STYLE_REF
    feats += (torch.from_numpy(style_gen.get_style_vector(f"{UTT}.wav"))[None],)
sys.settrace(None)
batch = (L([phone]), L([T_X]), spec, L([T_Y]), y[None], L([T_Y * HOP]), L([0]), L([tone]), L([language]), *feats)
sys.settrace(tr)
if ML:
    train.train_and_evaluate("cpu", 1, hps, nets[:3], opt, [None] * 3, torch.amp.GradScaler("cpu", enabled=False), [Loader([batch]), None], None, None)
else:
    train.train_and_evaluate(1, "cpu", 1, hps, nets, opt, [None] * 4, torch.amp.GradScaler("cpu", enabled=False), [Loader([batch]), None], None, None, *([None, 0] if SB else []))
sys.settrace(None)


def mas_rec(i, o):
    return [{"in": {k: shape(v) for k, v in i.items()}, "out": {k: shape(v) for k, v in o.items()},
             "vi": {k: vt.add(v) for k, v in i.items()}, "vo": {k: vt.add(v) for k, v in o.items()}}]


f, q = ("style_bert_vits2/models/monotonic_alignment.py", "__maximum_path_jit") if SB else ("melo/" * ML + "monotonic_align/core.py", "maximum_path_jit")
src = (REPO / f).read_text().splitlines()
at = lambda s: str(next(i for i, l in enumerate(src, 1) if s in l))
tr.data[f"|{q}"] = {at("value[y, x] += max("): mas_rec({"value": MAS["before"][0]}, {"value": MAS["after"][0]}),
                    at("path[y, index] = 1"): mas_rec({"value": MAS["after"][0]}, {"path": MAS["path"][0]})}
mp = next(v[0] for v in tr.data["|maximum_path"].values() if "path" in v[0]["in"] and not v[0]["out"])
mp["out"], mp["vo"] = {"path": shape(MAS["path"])}, {"path": vt.add(MAS["path"])}
vt.finish(T_Y)
train_mods = describe(net_g) | describe(net_d, "net_d.") | ({} if ML else describe(wl, "wl.") | describe(net_wd, "net_wd.")) | (describe(net_dur, "net_dur_disc.") if net_dur else {})
train_mods = {k: v for k, v in train_mods.items() if k == "wl.wavlm" or not k.startswith(("wl.wavlm.", "wl.wd"))}
for p, m in {"": net_g, "wl.": wl or torch.nn.Module(), "net_dur_disc.": net_dur or torch.nn.Module()}.items():  # LSTM, GRU は重みの名前が特殊なので引数だけ残す
    for n, c in m.named_modules():
        if isinstance(c, torch.nn.LSTM):
            train_mods[p + n]["own"] = {}
lm = describe(LM)[""]
train_mods["bert"] = lm | {"own": {}}
loss = {k: round(vt.meta[rec[0]["vo"][k]]["v"], 3) for rec in tr.data["|train_and_evaluate"].values() for k in rec[0]["vo"]
        if k.startswith("loss_") and not isinstance(rec[0]["vo"][k], list)}

# ---- 推論 ----
d = WDIR / ("sbv2_jvnv_f2_jp" if SB else "bert_vits2_2.3_jvnv_f2")
opts = {"sdp_ratio": .2, "noise_scale": .6, "noise_scale_w": .8, "length_scale": 1} if SB or ML else {"sdp_ratio": .5, "noise_scale": .6, "noise_scale_w": .9, "length_scale": 1}  # それぞれの WebUI の既定値
for h in hooks:
    h.remove()
net_g = generator(WDIR / "melotts_en/checkpoint.pth" if ML else d / ("jvnv-F2_e166_s20000.safetensors" if SB else "G_26000_c.pth"), False).eval()
values = Values(T_X, buf, AXES)
ti = tracer(net_g, {}, values)
watch_all(ti, net_g)
with torch.no_grad():
    torch.manual_seed(1236 if ML else 1234)  # 1234 だと T_y が T_x の倍数になり、軸を見分けられない
    sys.settrace(ti)
    feats = bert()
    if SB:
        sv = types.SimpleNamespace(style_vectors=np.load(d / "style_vectors.npy").astype(np.float32))
        feats += (torch.from_numpy(TTSModel.get_style_vector(sv, json.loads((d / "config.json").read_text())["data"]["style2id"][STYLE], 1.0))[None],)
    o, attn, *_ = net_g.infer(L([phone]), L([T_X]), L([0]), L([tone]), L([language]), *feats, **opts)
    sys.settrace(None)
I_Y = attn.shape[2]
check_dims(T_X, I_Y)
values.finish(I_Y)
off = len(vt.meta)  # 学習と推論の値を 1 本の列にまとめる
for fn in ti.data.values():
    for recs in fn.values():
        for rec in recs:
            for side in ("vi", "vo"):
                rec[side] = {k: [i + off for i in v] if isinstance(v, list) else v + off for k, v in rec[side].items()}
OUT.with_name(f"{MODEL}_values.bin").write_bytes(buf)
pcm = (o[0, 0].numpy() * 32767).clip(-32768, 32767).astype("<i2").tobytes()
OUT.write_text(json.dumps({
    "n_vocab": len(symbols), "torch": torch.__version__, "modules": train_mods, "modules_infer": {"emb_g": describe(net_g)["emb_g"]},
    "dims": {"train": [T_X, T_Y], "infer": [T_X, I_Y]}, "train": tr.data, "infer": ti.data,
    "utt": {"id": UTT, "text": TEXT, "ph": chars, "tok": tokens, "w2p": word2ph, "tw": 0 if ML else T_W, "style": STYLE if SB else "", "dur": {"train": seen["dur"], "infer": attn[0, 0].sum(0).int().tolist()},
            "slice": seen["slice"], "opts": opts, "sr": SR, "pcm": base64.b64encode(pcm).decode()},
    "values": vt.meta + values.meta,
}, ensure_ascii=False, separators=(",", ":")))
print(f"wrote {OUT}: T_x={T_X} T_y={T_Y}/{I_Y} T_c={T_C} T_w={T_W}, values {len(vt.meta)} + {len(values.meta)} ({len(buf) / 1e6:.1f} MB), slice {seen['slice']}, {loss}")
