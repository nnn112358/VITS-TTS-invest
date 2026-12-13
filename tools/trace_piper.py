"""repos/piper1-gpl, repos/piper-plus を実際に動かし、各行の変数の形と値を記録する。

使い方:
  uv run --no-project --python 3.12 --with torch --with librosa python -W ignore tools/trace_piper.py piper
  uv run --no-project --python 3.12 --with torch --with torchaudio --with librosa --with onnxruntime python -W ignore tools/trace_piper.py piper_plus
- 出力: tools/<モデル>_trace.json（形・パラメータ数・値の見出し）と tools/<モデル>_values.bin（値を 1 バイトに丸めたもの）
- 重み:
  piper       weights/piper_ljspeech_medium/lj-med_1000.ckpt（Hugging Face rhasspy/piper-checkpoints の en/en_US/ljspeech/medium）
  piper_plus  weights/piper_plus_zs_v1/base.ckpt と campplus.onnx（Hugging Face ayousanz/piper-plus-base の releases/zs-v1）
  どちらも識別器の重みまで入っている。
- 学習: 1 つの文と録音で VitsModel.training_step を 1 回実行する。Lightning は使わず、必要なメソッドだけをこのファイルで用意する。
- 推論: 同じ文で SynthesizerTrn.infer を 1 回実行する。piper_plus の checkpoint には移動平均した重み（EMA）も入っているが、ここでは使わない。
"""
from __future__ import annotations

import base64
import inspect
import json
import os
import pathlib
import sys
import types
import wave
from pathlib import Path
from unittest.mock import MagicMock

os.environ["PYTORCH_JIT"] = "0"  # @torch.jit.script の中も追えるようにする
os.environ["PIPER_PLUS_FORCE_CPU_ORT"] = "1"
import numpy as np
import torch

import trace_core
from trace_core import MAS, BandValues, Tracer, Values, describe, maximum_path_c, shape

torch.stft = trace_core._stft  # どちらのリポジトリも新しい書き方なので、元の関数に戻す

ROOT = Path(__file__).resolve().parent.parent
MODEL = sys.argv[1] if len(sys.argv) > 1 else "piper"
PP = {"piper": False, "piper_plus": True}[MODEL]
REPO = ROOT / "repos" / ("piper-plus" if PP else "piper1-gpl")
SUB = "src/python/piper_train/vits" if PP else "src/piper_tts/train/vits"
WDIR = ROOT / "weights" / ("piper_plus_zs_v1" if PP else "piper_ljspeech_medium")
OUT = Path(__file__).with_name(f"{MODEL}_trace.json")
sys.dont_write_bytecode = True


# ---- 記録に関係しない依存を差し替える ----
class LightningModule(torch.nn.Module):
    """VitsModel が使うメソッドだけを持つ、Lightning の代わり"""
    device, global_step, current_epoch, batch_idx = torch.device("cpu"), 0, 0, 0

    def save_hyperparameters(self):
        loc = inspect.currentframe().f_back.f_locals
        self.hparams = types.SimpleNamespace(**{k: v for k, v in loc.items() if k not in ("self", "kwargs", "__class__")}, **loc.get("kwargs", {}))

    def optimizers(self):
        return self.opts

    def manual_backward(self, loss):
        loss.backward()

    def log(self, *a, **k):
        pass

    log_dict = log


pl = types.ModuleType("lightning")
pl.LightningModule, pl.Trainer = LightningModule, type("Trainer", (), {})
sys.modules["lightning"] = sys.modules["pytorch_lightning"] = pl
pkg = types.ModuleType("pv")
pkg.__path__ = [str(REPO / SUB)]  # piper_tts / piper_train の __init__ を通さずに vits だけを読み込む
sys.modules["pv"] = pkg
for name in ("dataset", "mos"):
    sys.modules[f"pv.{name}"] = MagicMock()
for name in ("pv.monotonic_align.monotonic_align", "pv.monotonic_align.monotonic_align.core", "pv.monotonic_align.core"):
    sys.modules[name] = types.ModuleType(name)
    sys.modules[name].maximum_path_c = maximum_path_c
import pv.commons as commons  # noqa: E402
import pv.lightning as pll  # noqa: E402
import pv.mel_processing as mel_processing  # noqa: E402
import pv.monotonic_align  # noqa: E402, F401

if PP:
    pll.VitsModel._load_datasets = lambda *a: None
cfg = json.loads((WDIR / "config.json").read_text(encoding="utf-8"))
torch.serialization.add_safe_globals([pathlib.PosixPath])
ckpt = torch.load(WDIR / ("base.ckpt" if PP else "lj-med_1000.ckpt"), map_location="cpu", weights_only=True)
accepts = inspect.signature(pll.VitsModel.__init__).parameters
hp = {k: v for k, v in ckpt["hyper_parameters"].items() if k in accepts and k not in ("dataset", "grad_clip")}
if PP:
    hp["speaker_encoder_path"] = str(WDIR / "campplus.onnx")  # 公開時に経路が消されているので、同梱の CAM++ を指す


def build():
    m = pll.VitsModel(**hp)
    sd = ckpt["state_dict"]
    if PP:
        sd, _ = commons.normalize_checkpoint_state_dict(sd, m.state_dict())
    m.load_state_dict(sd)
    return m


def check_dims(t_x, t_y):
    """T_x, T_y がほかの次元と同じ数だと、どの軸が時間か区別できなくなる"""
    dims = {1, 2, 3, 4, 9, 10, 11, 16, 18, 29, 32, 64, 72, 80, 96, 128, 192, 208, 256, 384, 512, 513}
    assert t_x not in dims and t_y not in dims and t_y % t_x, (t_x, t_y)


idmap = {k: v[0] for k, v in cfg["phoneme_id_map"].items()}
if PP:  # リポジトリの JapanesePhonemizer（pyopenjtalk）と PiperEncoder の結果。数値の組は A1, A2, A3
    UTT, raw = "JVNV F2 anger_regular_36", "またお説教ですか？"
    seq = [("m", -1, 1, 2), ("a", -1, 1, 2), "[", ("t", 0, 2, 1), ("a", 0, 2, 1), ("o", -3, 1, 8), "[", ("s", -2, 2, 7), ("e", -2, 2, 7), ("", -1, 3, 6),
           ("", 0, 4, 5), ("o", 0, 4, 5), "]", ("o", 1, 5, 4), ("d", 2, 6, 3), ("e", 2, 6, 3), ("s", 3, 7, 2), ("U", 3, 7, 2), ("k", 4, 8, 1), ("a", 4, 8, 1), "?"]
    show = {"": "cl", "": "ky"}  # 2 文字以上の音素は、外字 1 文字に置き換えて番号を引いている
    WAV = "JVNV_F2_anger_regular_36.wav"
else:  # espeak-ng の en-us の結果
    UTT, raw = "LJ001-0002", "in being comparatively modern."
    seq, show, WAV = list("ɪn bˌiːʲɪŋ kəmpˈæɹətˌɪvli mˈɑːdɚn."), {}, "LJ001-0002.wav"
sym = ["^", "_"] + [c for s in seq for c in (s[0], "_")] + ["$"]
ids = [idmap[c] for c in sym]
chars = [show.get(c, c) for c in sym]
T_X = len(ids)
x, x_len = torch.LongTensor([ids]), torch.LongTensor([T_X])

hps = ckpt["hyper_parameters"]
SR, HOP, NFFT, WIN = hps["sample_rate"], hps["hop_length"], hps["filter_length"], hps["win_length"]
with wave.open(str(Path(__file__).with_name(WAV))) as w:
    assert (w.getnchannels(), w.getsampwidth()) == (1, 2)
    pcm, sr = np.frombuffer(w.readframes(w.getnframes()), "<i2").astype(np.float32) / 32768, w.getframerate()
if sr != SR:
    import librosa
    pcm = librosa.resample(pcm, orig_sr=sr, target_sr=SR)
T_Y = len(pcm) // HOP
check_dims(T_X, T_Y)
y = torch.from_numpy(pcm[:T_Y * HOP].copy())[None]
spec = mel_processing.spectrogram_torch(y, NFFT, SR, HOP, WIN, center=False)
assert spec.shape == (1, 513, T_Y), spec.shape
buf = bytearray()
EXTRA = {"bins": [n // 2 + 1 for n in hps["sub_stft_fft_sizes"]]} if PP else {}
V = BandValues if PP else Values
OPTS = {"noise_scale": .4, "noise_scale_w": .5, "length_scale": 1} if PP else {"noise_scale": .667, "noise_scale_w": .8, "length_scale": 1}  # それぞれの infer の既定値
extra_in = {}
if PP:
    import onnxruntime as ort
    ort.set_default_logger_severity(3)
    emb = pll.CamPPSpeakerEncoder(str(WDIR / "campplus.onnx"), source_sr=SR)(y)
    pros = torch.zeros(1, T_X, 3, dtype=torch.long)
    for i, s in enumerate(seq):
        if len(s) > 1:
            pros[0, 2 + 2 * i] = torch.tensor(s[1:])
    extra_in = dict(lid=torch.LongTensor([0]), prosody_features=pros, speaker_embeddings=emb)


def names_of(m):
    names = {}
    for attr in ("spk_proj_teacher", "pqmf", "sub_stft_loss"):
        if getattr(m, attr, None) is not None:
            names |= {id(s): f"{attr}.{n}".strip(".") for n, s in getattr(m, attr).named_modules()}
    names |= {id(s): n for n, s in m.model_g.named_modules()}
    return names | {id(s): f"net_d.{n}".strip(".") for n, s in m.model_d.named_modules()}


# ---- 学習 ----
torch.manual_seed(1234)
model = build().train()
model.current_epoch = ckpt["epoch"] + 1
lr_d, betas_d = getattr(model.hparams, "learning_rate_d", model.hparams.learning_rate), getattr(model.hparams, "betas_d", model.hparams.betas)
model.opts = [torch.optim.AdamW(model.model_g.parameters(), lr=model.hparams.learning_rate, betas=model.hparams.betas, eps=model.hparams.eps),
              torch.optim.AdamW(model.model_d.parameters(), lr=lr_d, betas=betas_d, eps=model.hparams.eps)]
batch = types.SimpleNamespace(phoneme_ids=x, phoneme_lengths=x_len, audios=y[None], audio_lengths=torch.LongTensor([T_Y * HOP]), spectrograms=spec, spectrogram_lengths=torch.LongTensor([T_Y]),
                              speaker_ids=None, language_ids=extra_in.get("lid"), prosody_features=extra_in.get("prosody_features"), speaker_embeddings=extra_in.get("speaker_embeddings"))
if PP:
    model._log_with_batch_info = lambda *a, **k: None
seen, hook = {}, model.model_g.register_forward_hook(lambda m, i, o: seen.update(dur=o[2][0, 0].sum(0).int().tolist(), slice=int(o[3][0])))
vt = V(T_X, buf, EXTRA)
tr = Tracer(names_of(model), vt, REPO, again=("net_d", "sub_stft_loss"))
sys.settrace(tr)
model.training_step(batch, 0)
sys.settrace(None)


def mas_rec(i, o):
    return [{"in": {k: shape(v) for k, v in i.items()}, "out": {k: shape(v) for k, v in o.items()},
             "vi": {k: vt.add(v) for k, v in i.items()}, "vo": {k: vt.add(v) for k, v in o.items()}}]


pyx = (REPO / SUB / "monotonic_align/core.pyx").read_text(encoding="utf-8").splitlines()
at = lambda s: str(next(i for i, l in enumerate(pyx, 1) if s in l and "def " not in l))
tr.data["|maximum_path_each"] = {at("value[y, x] += max("): mas_rec({"value": MAS["before"][0]}, {"value": MAS["after"][0]}),
                                 at("path[y, index] = 1"): mas_rec({"value": MAS["after"][0]}, {"path": MAS["path"][0]})}
tr.data["|maximum_path_c"] = {at("maximum_path_each(paths[i]"): mas_rec({"values": MAS["before"]}, {"paths": MAS["path"]})}
mp = next(v[0] for v in tr.data["|_maximum_path_core" if PP else "|maximum_path"].values() if "path" in v[0]["in"] and not v[0]["out"])
mp["out"], mp["vo"] = {"path": shape(MAS["path"])}, {"path": vt.add(MAS["path"])}
vt.finish(T_Y)
mods = describe(model.model_g) | describe(model.model_d, "net_d.")
if PP:
    for a in ("spk_proj_teacher", "pqmf", "sub_stft_loss"):
        mods |= describe(getattr(model, a), a + ".")
loss = {k: round(vt.meta[v]["v"], 3) for f in tr.data if "VitsModel" in f for rec in tr.data[f].values() for k, v in rec[0]["vo"].items()
        if k.startswith("loss_") and not isinstance(v, list) and "v" in vt.meta[v]}
hook.remove()

# ---- 推論 ----
model = build().eval()
values = V(T_X, buf, EXTRA)
ti = Tracer(names_of(model), values, REPO)
with torch.no_grad():
    torch.manual_seed(1234)
    sys.settrace(ti)
    o, attn, *_ = model.model_g.infer(x, x_len, **OPTS, **extra_in)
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
    "n_vocab": hps["num_symbols"], "torch": torch.__version__, "modules": mods,
    "dims": {"train": [T_X, T_Y], "infer": [T_X, I_Y]}, "train": tr.data, "infer": ti.data,
    "utt": {"id": UTT, "text": raw, "ph": chars, "dur": {"train": seen["dur"], "infer": attn[0, 0].sum(0).int().tolist()}, "slice": seen["slice"], "opts": OPTS, "sr": SR, "pcm": base64.b64encode(pcm).decode()},
    "values": vt.meta + values.meta,
}, ensure_ascii=False, separators=(",", ":")))
print(f"wrote {OUT}: T_x={T_X} T_y={T_Y}/{I_Y}, values {len(vt.meta)} + {len(values.meta)} ({len(buf) / 1e6:.1f} MB), slice {seen['slice']}, {loss}")
