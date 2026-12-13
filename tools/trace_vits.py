"""repos/vits, repos/vits2_p0p4k, repos/MB-iSTFT-VITS, repos/MB-iSTFT-VITS2 を実際に動かし、各行の変数の形と値を記録する。

使い方:  uv run --no-project --python 3.12 --with torch --with librosa python -W ignore tools/trace_vits.py [vits|vits2|mb_istft_vits|mb_istft_vits2]
- 出力: tools/<モデル>_trace.json（形・パラメータ数・値の見出し）と tools/<モデル>_values.bin（値を 1 バイトに丸めたもの）
- 重み:
  vits   weights/pretrained_ljs.pth（公式。README にある Google Drive から入手）。識別器の重みは公開されていないので初期値。
  vits2  weights/vits2_ljs_nosdp/{G,D}_64000.pth（リポジトリの README にある Google Drive から入手）。継続長の識別器だけは初期値。
  mb_istft_vits  weights/mb_istft_vits_ljs/pretrained_MB-iSTFT-VITS_ddp.pth（公式。README にある Google Drive から入手）。識別器の重みは公開されていないので初期値。
  mb_istft_vits2  weights/mb_istft_vits2_ko/best.pth（Hugging Face Space 94insane/TTS-MB-iSTFT-VITS2-KO。韓国語）。識別器の重みは公開されていないので初期値。
- 推論: LJ001-0002（mb_istft_vits2 は韓国語の 1 文）の音素列で SynthesizerTrn.infer を 1 回実行する。
- 学習: 同じ文の音素列と録音 tools/LJ001-0002.wav で、train.py の train_and_evaluate を 1 step 実行する。
  mb_istft_vits2 は、学習に使われた声の録音が公開されていないので、同じモデルが別の乱数で合成した音声を録音の代わりに使う。
"""
from __future__ import annotations

import ast
import base64
import hashlib
import json
import os
import sys
import types
import wave
from pathlib import Path
from unittest.mock import MagicMock

os.environ["PYTORCH_JIT"] = "0"  # @torch.jit.script の中も追えるようにする
import numpy as np
import torch
from librosa.filters import mel as slaney_mel

from trace_core import MAS, BandValues, Tracer, Values, describe, maximum_path_c, ns, shape

ROOT = Path(__file__).resolve().parent.parent
MODEL = sys.argv[1] if len(sys.argv) > 1 else "vits"
V2 = {"vits": False, "vits2": True, "mb_istft_vits": False, "mb_istft_vits2": True}[MODEL]
MB = MODEL == "mb_istft_vits2"
IS = MODEL.startswith("mb_")  # 4 帯域の iSTFT で波形を作るモデル
REPO = ROOT / "repos" / {"vits": "vits", "vits2": "vits2_p0p4k", "mb_istft_vits": "MB-iSTFT-VITS", "mb_istft_vits2": "MB-iSTFT-VITS2"}[MODEL]
OUT = Path(__file__).with_name(f"{MODEL}_trace.json")
sys.dont_write_bytecode = True
sys.path.insert(0, str(REPO))

# ---- 記録に関係しない依存を差し替える ----
for name in ["scipy", "scipy.signal", "scipy.io", "scipy.io.wavfile", "librosa", "librosa.util", "librosa.filters",
             "utils", "data_utils", "torch.utils.tensorboard", "unidecode", "phonemizer", "phonemizer.backend", "tqdm"]:
    if IS and name.startswith("scipy"):
        continue  # PQMF のフィルタと iSTFT の窓を作るのに使う
    sys.modules[name] = MagicMock()
sys.modules["librosa.filters"].mel = lambda sr, n_fft, n_mels, fmin, fmax: slaney_mel(sr=sr, n_fft=n_fft, n_mels=n_mels, fmin=fmin, fmax=fmax)


core = types.ModuleType("monotonic_align.monotonic_align.core")
core.maximum_path_c = maximum_path_c
sys.modules["monotonic_align.monotonic_align"] = types.ModuleType("monotonic_align.monotonic_align")
sys.modules["monotonic_align.monotonic_align.core"] = core

if MB:
    sys.modules["text.cleaners"] = MagicMock()
if IS:  # 新しい SciPy では kaiser が windows へ移った
    import scipy.signal
    scipy.signal.kaiser = scipy.signal.windows.kaiser
import models  # noqa: E402
if IS and not MB:
    import train_latest as train  # noqa: E402
else:
    import train  # noqa: E402
torch.autograd.set_detect_anomaly(False)
sys.modules.pop("tqdm")  # torch が中身を調べるので、差し替えは train の読み込みの間だけにする

WDIR = ROOT / "weights"
cfg = json.loads((REPO / "configs/mb_istft_vits2_base.json" if MB else WDIR / "vits2_ljs_nosdp/config.json" if V2 else REPO / ("configs/ljs_mb_istft_vits.json" if IS else "configs/ljs_base.json")).read_text())
if V2 and not MB:
    cfg["model"]["duration_discriminator_type"] = "dur_disc_2"  # 公開の config が作られた後に追加された設定
hps = ns(cfg)
hps.train.fp16_run = False
HOP = cfg["data"]["hop_length"]
# 韓国語モデルの記号表（Space の text/symbols.py と同じ並び）
KO = ["_", *';:,.!?¡¿—…"«»“” ', *"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyzㄱㄴㄷㄹㅁㅂㅅㅇㅈㅊㅋㅌㅍㅎㄲㄸㅃㅆㅉㅏㅓㅗㅜㅡㅣㅐㅔ",
      *"ɑɐɒæɓʙβɔɕçɗɖðʤəɘɚɛɜɝɞɟʄɡɠɢʛɦɧħɥʜɨɪʝɭɬɫɮʟɱɯɰŋɳɲɴøɵɸθœɶʘɹɺɾɻʀʁɽʂʃʈʧʉʊʋⱱʌɣɤʍχʎʏʑʐʒʔʡʕʢǀǁǂǃˈˌːˑʼʴʰʱʲʷˠˤ˞↓↑→↗↘'̩'ᵻ"]
symbols = KO if MB else train.symbols
n_vocab = len(symbols)
load = lambda p: torch.load(WDIR / p, map_location="cpu", weights_only=True)["model"]
weights = load("mb_istft_vits2_ko/best.pth" if MB else "vits2_ljs_nosdp/G_64000.pth" if V2 else "mb_istft_vits_ljs/pretrained_MB-iSTFT-VITS_ddp.pth" if IS else "pretrained_ljs.pth")
SPEC = cfg["data"]["n_mel_channels"] if V2 else cfg["data"]["filter_length"] // 2 + 1  # VITS2 の事後エンコーダはメルを受け取る


def generator():
    net = models.SynthesizerTrn(n_vocab, SPEC, cfg["train"]["segment_size"] // HOP, **cfg["model"],
                               **({"mas_noise_scale_initial": 0.01, "noise_scale_delta": 2e-6} if V2 else {}))
    object.__setattr__(net, "module", net)  # train.py は DDP で包まれた net_g.module を参照する
    net.load_state_dict(weights)
    return net


def check_dims(t_x, t_y):
    """T_x, T_y がほかの次元と同じ数だと、どの軸が時間か区別できなくなる"""
    dims = {1, 2, 3, 4, 9, 10, 11, 29, 32, 64, 80, 96, 128, 192, 256, 384, 512, 513}
    assert t_x not in dims and t_y not in dims and t_y % t_x, (t_x, t_y)


UTT = "合成" if MB else "LJ001-0002"
if MB:  # Space の korean_cleaners（g2pk2 で発音どおりに直し、ハングルを字母に分ける）の結果
    raw, text = "오늘은 날씨가 좋아요.", "ㅇㅗㄴㅡㄹㅡㄴ ㄴㅏㄹㅆㅣㄱㅏ ㅈㅗㅇㅏㅇㅣㅗ."
else:
    text = next(l.split("|")[1].strip() for f in sorted((REPO / "filelists").glob("ljs*.cleaned"))
                for l in f.read_text(encoding="utf-8").splitlines() if UTT in l)
    raw = next(l.split("|")[1].strip() for f in sorted((REPO / "filelists").glob("ljs*filelist.txt"))
               for l in f.read_text(encoding="utf-8").splitlines() if UTT in l)
chars = ["_"] + [c for s in text for c in (s, "_")] if cfg["data"]["add_blank"] else list(text)  # add_blank なら音素の間に空白記号を挟む
ids = [symbols.index(c) for c in chars]
T_X = len(ids)
buf = bytearray()
OPTS = {"noise_scale": .667, "noise_scale_w": .8, "length_scale": 1}  # 公式ノートブック、韓国語モデルの Space と同じ

# ---- 学習: 同じ文の録音で 1 step ----
if MB:
    torch.manual_seed(4321)
    with torch.no_grad():
        pcm = generator().eval().infer(torch.LongTensor([ids]), torch.LongTensor([T_X]), **OPTS)[0][0, 0].numpy()
else:
    with wave.open(str(Path(__file__).with_name(f"{UTT}.wav"))) as w:
        assert (w.getframerate(), w.getnchannels(), w.getsampwidth()) == (cfg["data"]["sampling_rate"], 1, 2)
        pcm = np.frombuffer(w.readframes(w.getnframes()), "<i2").astype(np.float32) / cfg["data"]["max_wav_value"]
T_Y = len(pcm) // HOP
check_dims(T_X, T_Y)
y = torch.from_numpy(pcm[:T_Y * HOP].copy())[None]
d = cfg["data"]
if V2:
    spec = train.mel_spectrogram_torch(y, d["filter_length"], d["n_mel_channels"], d["sampling_rate"], HOP, d["win_length"], d["mel_fmin"], d["mel_fmax"])
else:
    spec = train.mel_spectrogram_torch.__globals__["spectrogram_torch"](y, d["filter_length"], d["sampling_rate"], HOP, d["win_length"])
assert spec.shape == (1, SPEC, T_Y), spec.shape
batch = (torch.LongTensor([ids]), torch.LongTensor([T_X]), spec, torch.LongTensor([T_Y]), y[None], torch.LongTensor([T_Y * HOP]))


class Loader(list):
    batch_sampler = MagicMock()


torch.manual_seed(1234)
net_g, net_d = generator(), models.MultiPeriodDiscriminator(cfg["model"]["use_spectral_norm"])
names = {id(m): n for n, m in net_g.named_modules()}
names |= {id(m): ("net_d." + n).strip(".") for n, m in net_d.named_modules()}
nets = [net_g, net_d]
if V2:
    if not MB:
        net_d.load_state_dict(load("vits2_ljs_nosdp/D_64000.pth"))
    net_dur = (models.DurationDiscriminator2 if MB else models.DurationDiscriminatorV2)(192, 192, 3, 0.1, gin_channels=0)
    names |= {id(m): ("net_dur_disc." + n).strip(".") for n, m in net_dur.named_modules()}
    nets.append(net_dur)
opt = [torch.optim.AdamW(n.parameters(), cfg["train"]["learning_rate"], betas=cfg["train"]["betas"], eps=cfg["train"]["eps"]) for n in nets]
scaler = torch.amp.GradScaler("cpu", enabled=False)
BINS = {"bins": [n // 2 + 1 for n in cfg["train"]["fft_sizes"]]} if IS else {}  # 帯域ごとの STFT 損失の周波数の数
vt = (BandValues if IS else Values)(T_X, buf, BINS)
tr = Tracer(names, vt, REPO, again=("net_d", "|STFTLoss", "|Spectral", "|LogSTFT"))
seen = {}
net_g.register_forward_hook(lambda m, i, o: seen.update(dur=o[2 + IS][0, 0].sum(0).int().tolist(), slice=int(o[3 + IS][0])))
sys.settrace(tr)
train.train_and_evaluate(1, 1, hps, nets, opt, [None] * len(nets), scaler, [Loader([batch]), None], None, None)
sys.settrace(None)


def mas_rec(i, o):
    return [{"in": {k: shape(v) for k, v in i.items()}, "out": {k: shape(v) for k, v in o.items()},
             "vi": {k: vt.add(v) for k, v in i.items()}, "vo": {k: vt.add(v) for k, v in o.items()}}]


def sma():
    """S_monotonic_align.maximum_path1 の 2 つの for 文は T_y 回ずつ回る。途中の列は残さず、始める前と終わった後だけを記録する"""
    rec, src = tr.data["|maximum_path1"], (REPO / "S_monotonic_align.py").read_text().splitlines()
    top = next(i for i, l in enumerate(src, 1) if "def maximum_path1" in l)
    at = lambda s, k=0: [i for i, l in enumerate(src, 1) if i > top and s in l][k]
    fwd, bwd, end = at("for ty in range(1, Ty)"), at("for ty in range(Ty - 1, 0, -1)"), at("path *= attn_mask")
    ln = {"dp": at("logp[:, :, ty] += "), "bt": at("path[ty - 1, arange, ids] = 1")}
    big = lambda k, i, s, v: np.where(a := vt.pending[rec[str(ln[k])][i][s][v]], a, a)
    lo = lambda a: np.where(a < -1e30, a[a > -1e30].min(), a)  # 届かないマスの −1e32 は、残りの最小値に置き換えて表示する
    before, after = lo(big("dp", 0, "vi", "logp")), lo(big("dp", -1, "vo" if rec[str(ln["dp"])][-1]["vo"] else "vi", "logp"))
    path = next(r[0] for l, r in rec.items() if int(l) > end and "path" in r[0]["vo"])["vo"]["path"]
    path = np.array(vt.pending[path])
    for l in [l for l in rec if fwd <= int(l) < at("ids = torch.ones_like") or bwd <= int(l) < end]:
        del rec[l]
    rec[str(ln["dp"])] = mas_rec({"logp": before}, {"logp": after})
    rec[str(ln["bt"])] = mas_rec({"logp": after}, {"path": path})
    for l, r in rec.items():  # [T_y, b, T_x] は b=1 の軸が中にあって描けないので、外した形で持つ
        for side in ("vi", "vo"):
            for k, i in r[0][side].items():
                if not isinstance(i, list) and vt.pending[i].ndim == 3 and vt.pending[i].shape[1] == 1:
                    r[0][side][k] = vt.add(vt.pending[i][:, 0])
                elif not isinstance(i, list) and (vt.pending[i] < -1e30).any() and vt.pending[i].size > 1:
                    r[0][side][k] = vt.add(lo(vt.pending[i]))


if MB:
    sma()
else:
    pyx = (REPO / "monotonic_align/core.pyx").read_text().splitlines()
    at = lambda s: str(next(i for i, l in enumerate(pyx, 1) if s in l and "def " not in l))
    tr.data["|maximum_path_each"] = {at("value[y, x] += max("): mas_rec({"value": MAS["before"][0]}, {"value": MAS["after"][0]}),
                                     at("path[y, index] = 1"): mas_rec({"value": MAS["after"][0]}, {"path": MAS["path"][0]})}
    tr.data["|maximum_path_c"] = {at("maximum_path_each(paths[i]"): mas_rec({"values": MAS["before"]}, {"paths": MAS["path"]})}
    mp = next(v[0] for v in tr.data["|maximum_path"].values() if "path" in v[0]["in"] and not v[0]["out"])
    mp["out"], mp["vo"] = {"path": shape(MAS["path"])}, {"path": vt.add(MAS["path"])}

vt.finish(T_Y)
train_mods = describe(net_g) | describe(net_d, "net_d.") | (describe(net_dur, "net_dur_disc.") if V2 else {})
loss = {k: round(vt.meta[rec[0]["vo"][k]]["v"], 3) for rec in tr.data["|train_and_evaluate"].values() for k in rec[0]["vo"]
        if k.startswith("loss_") and not isinstance(rec[0]["vo"][k], list)}

# ---- 推論: 文だけから合成 ----
net_g = generator().eval()
names = {id(m): n for n, m in net_g.named_modules()}
values = (BandValues if IS else Values)(T_X, buf, BINS)
ti = Tracer(names, values, REPO)
with torch.no_grad():
    torch.manual_seed(1234)
    sys.settrace(ti)
    o, *_, attn = (net_g.infer(torch.LongTensor([ids]), torch.LongTensor([len(ids)]), **OPTS))[:2 + IS]
    sys.settrace(None)
I_Y = attn.shape[2]
check_dims(T_X, I_Y)
if IS:
    values.extra[16 * I_Y + 1] = "y"  # 反射パディングで 1 列増えた iSTFT のフレーム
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
    "n_vocab": n_vocab, "torch": torch.__version__, "modules": train_mods,
    "dims": {"train": [T_X, T_Y], "infer": [T_X, I_Y]}, "train": tr.data, "infer": ti.data,
    "utt": {"id": UTT, "text": raw, "ph": chars, "dur": {"train": seen["dur"], "infer": attn[0, 0].sum(0).int().tolist()}, "slice": seen["slice"], "opts": OPTS, "sr": cfg["data"]["sampling_rate"], "pcm": base64.b64encode(pcm).decode()},
    "values": vt.meta + values.meta,
}, ensure_ascii=False, separators=(",", ":")))
print(f"wrote {OUT}: T_x={T_X} T_y={T_Y}/{I_Y}, values {len(vt.meta)} + {len(values.meta)} ({len(buf) / 1e6:.1f} MB), slice {seen['slice']}, {loss}")
