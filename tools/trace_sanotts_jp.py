"""repos/sanoTTS-jp を実際に動かし、各行の変数の形と値を記録する。

使い方:
  uv run --no-project --with torch --with numpy python -W ignore tools/trace_sanotts_jp.py
出力:
  tools/sanotts_jp_trace.json と tools/sanotts_jp_values.bin
重み:
  weights/sanotts_jp/saanotts-jp-v4-stage4.pt（公式リリース v1.0.0 の Stage 4 完成モデル。
  Duration / Erho / Acoustic / Decoder / FirstDifferenceDiscriminator の 5 つすべて学習済み）
"""
from __future__ import annotations

import base64
import json
import sys
import types
from pathlib import Path
from unittest.mock import MagicMock

import numpy as np
import torch

import trace_core
from trace_core import Tracer, Values, describe, shape

torch.stft = trace_core._stft  # 新 API（複素数）を使うので元に戻す

ROOT = Path(__file__).resolve().parent.parent
REPO = ROOT / "repos/sanoTTS-jp"
WPATH = ROOT / "weights/sanotts_jp/saanotts-jp-v4-stage4.pt"
OUT = Path(__file__).with_name("sanotts_jp_trace.json")
sys.dont_write_bytecode = True

sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "scripts"))
sys.modules.setdefault("soundfile", MagicMock())

import kana_g2p  # noqa: E402
import synthesize_student as synth  # noqa: E402
import train_student  # noqa: E402
from saanotts_jp._param_reference import Acoustic, Decoder, Duration, Erho  # noqa: E402
from saanotts_jp.discriminator import FirstDifferenceDiscriminator  # noqa: E402
from saanotts_jp.losses import duration_loss  # noqa: E402
from saanotts_jp.vocab import BOS, EOS, PAD, TOKENS, map_ids  # noqa: E402

SR, HOP = 22050, 256
TEXT = "今日は良い天気ですね。"
INTERMEDIATE = "きょ][おわよ][いて][んきです°ね"

table, _ = kana_g2p.mora_table(prefer_frozen=True)
from gen_g2p_vectors import encode as encode_student  # noqa: E402

ids_list = encode_student(INTERMEDIATE, table)["ids"]
ids_np = np.array(ids_list, dtype=np.int64)
chars = [TOKENS[i] for i in ids_list]
T_X = len(ids_list)


def check_dims(t_x, t_y):
    dims = {1, 2, 3, 4, 12, 32, 40, 48, 57, 64, 76, 88, 128, 192, 256, 304, 512, 513, 1024, 1539}
    assert t_x not in dims and t_y not in dims and t_y % t_x, (t_x, t_y)


ckpt = torch.load(WPATH, map_location="cpu", weights_only=False)


def load_all():
    dur = Duration()
    erho = Erho()
    ac = Acoustic()
    dec = Decoder()
    disc = FirstDifferenceDiscriminator()
    dur.load_state_dict(ckpt["state"]["duration"])
    erho.load_state_dict(ckpt["state"]["erho"])
    ac.load_state_dict(ckpt["state"]["acoustic"])
    dec.load_state_dict(ckpt["state"]["decoder"])
    disc.load_state_dict(ckpt["state"]["disc"])
    return dur, erho, ac, dec, disc


def names_of(dur, erho, ac, dec, disc):
    m = {}
    for prefix, mod in (("dur", dur), ("erho", erho), ("ac", ac), ("dec", dec), ("disc", disc)):
        for n, sub in mod.named_modules():
            m[id(sub)] = f"{prefix}.{n}".strip(".")
    return m


# ---- 推論 ----
dur, erho, ac, dec, disc = load_all()
for m in (dur, erho, ac, dec, disc):
    m.eval()

buf = bytearray()
vi = Values(T_X, buf)
ti = Tracer(names_of(dur, erho, ac, dec, disc), vi, REPO)
with torch.no_grad():
    torch.manual_seed(1234)
    sys.settrace(ti)
    pcm_f32, info = synth.synthesize((dur, ac, dec), ids_np, torch.device("cpu"), s_v=synth.S_V, beta=0.0)
    sys.settrace(None)

I_Y = info["frames"]
check_dims(T_X, I_Y)
vi.finish(I_Y)

# 推論の継続長を取得
with torch.no_grad():
    x_t = torch.from_numpy(ids_np).long()[None]
    log_d_i = dur(x_t)
    d_i = torch.clamp(torch.round(synth.S_V * torch.exp(log_d_i)), synth.CLIP_LO, synth.CLIP_HI).long()
    dur_infer = d_i[0].tolist()

# ---- 学習（Stage 4 結合蒸留の 1 step）----
dur, erho, ac, dec, disc = load_all()
for p in erho.parameters():
    p.requires_grad_(False)
dur.train(); ac.train(); dec.train(); disc.train(); erho.eval()

# 教師パック（piper-plus 出力）は公開されていないため、
# 教師継続長には推論結果、教師波形には推論出力、教師潜在 z には乱数（[1, 192, T_Y]）を用いる
T_Y = I_Y
torch.manual_seed(1234)
z_teacher = torch.randn(1, 192, T_Y)
y_teacher = torch.from_numpy(pcm_f32.copy())[None]  # [1, 256*T_Y]
d_teacher = d_i.clone()
x_batch = torch.from_numpy(ids_np).long()[None]

gen_params = list(ac.parameters()) + list(dec.parameters())
opt_g = torch.optim.AdamW(gen_params, lr=2e-4)
opt_d = torch.optim.AdamW(disc.parameters(), lr=2e-4)

vt = Values(T_X, buf)
tr = Tracer(names_of(dur, erho, ac, dec, disc), vt, REPO, again=("disc",))

sys.settrace(tr)
log_d_tr = dur(x_batch)
loss_dur, _ = duration_loss(log_d_tr, d_teacher.float())
with torch.no_grad():
    c_t = erho(z_teacher)
c_h = ac(x_batch, d_teacher)
mix = 0.5
mag_tr, cos_tr, sin_tr = dec(mix * c_h + (1.0 - mix) * c_t)
y_hat = Decoder.istft(mag_tr, cos_tr, sin_tr)
loss_g, log_g, loss_d = train_student._gan_step({}, gen_params, disc, opt_g, opt_d, y_hat, y_teacher, c_pair=(c_h, c_t))
sys.settrace(None)
vt.finish(T_Y)

# 学習と推論の値を 1 本の列にまとめる（vt が先、vi が後）
# ただし buf は vi -> vt の順で書かれているので meta の結合順も vi + vt にして、tr 側の index をずらす
off = len(vi.meta)
for fn in tr.data.values():
    for recs in fn.values():
        for rec in recs:
            for side in ("vi", "vo"):
                rec[side] = {k: [i + off for i in v] if isinstance(v, list) else v + off for k, v in rec[side].items()}

mods = (
    {"": {"cls": "sanoTTS-jp (D+A+G)", "params": sum(p.numel() for m in (dur, ac, dec) for p in m.parameters())}}
    | describe(dur, "dur.")
    | describe(erho, "erho.")
    | describe(ac, "ac.")
    | describe(dec, "dec.")
    | describe(disc, "disc.")
)
OUT.with_name("sanotts_jp_values.bin").write_bytes(buf)
pcm_i16 = (pcm_f32 * 32767.0).clip(-32768, 32767).astype("<i2").tobytes()

OUT.write_text(json.dumps({
    "n_vocab": len(TOKENS),
    "torch": torch.__version__,
    "modules": mods,
    "dims": {"train": [T_X, T_Y], "infer": [T_X, I_Y]},
    "train": tr.data,
    "infer": ti.data,
    "utt": {
        "id": "demo_kanji",
        "text": TEXT,
        "intermediate": INTERMEDIATE,
        "ph": chars,
        "dur": {"train": dur_infer, "infer": dur_infer},
        "opts": {"s_v": synth.S_V, "beta": 0.0},
        "sr": SR,
        "pcm": base64.b64encode(pcm_i16).decode(),
    },
    "values": vi.meta + vt.meta,
}, ensure_ascii=False, separators=(",", ":")))

print(f"wrote {OUT}: T_x={T_X} T_y={T_Y}/{I_Y}, values {len(vi.meta)} + {len(vt.meta)} ({len(buf) / 1e6:.2f} MB), "
      f"loss_dur={float(loss_dur):.3f}, loss_g={float(loss_g):.3f}, loss_d={float(loss_d):.3f}")
