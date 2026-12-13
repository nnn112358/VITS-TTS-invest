"""repos/sanoTTS（amy-en-1p46m, 1,454,284 params）を実際に動かし、各行の変数の形と値を記録する。

使い方:
  uv run --no-project --with torch --with numpy python -W ignore tools/trace_sanotts.py
出力:
  tools/sanotts_trace.json と tools/sanotts_values.bin
重み:
  weights/sanotts_amy/pt/{duration,latent,decoder}-student.pt
  （Hugging Face ampixa/sanoTTS の amy-en-1p46m パッケージを repack_package_to_checkpoints.py で復元したもの）
"""
from __future__ import annotations

import base64
import json
import sys
from pathlib import Path
from unittest.mock import MagicMock

import numpy as np
import torch
import torch.nn.functional as F

import importlib.machinery
for _mod in ("onnxruntime", "soundfile", "scipy", "scipy.signal"):
    if _mod not in sys.modules:
        _m = MagicMock()
        _m.__spec__ = importlib.machinery.ModuleSpec(_mod, None)
        sys.modules[_mod] = _m

import trace_core
from trace_core import Tracer, Values, describe

torch.stft = trace_core._stft  # 新 API（複素数）を使うので元に戻す

ROOT = Path(__file__).resolve().parent.parent
REPO = ROOT / "repos/sanoTTS"
WDIR = ROOT / "weights/sanotts_amy"
PTDIR = WDIR / "pt"
OUT = Path(__file__).with_name("sanotts_trace.json")
sys.dont_write_bytecode = True

sys.path.insert(0, str(REPO / "tools"))
sys.path.insert(0, str(REPO / "src"))

import train_roota_piper_decoder_student as dec_mod  # noqa: E402
import train_roota_piper_duration_student as dur_mod  # noqa: E402
import train_roota_piper_latent_student as lat_mod  # noqa: E402

SR, HOP = 22050, 256
# VITS / Piper と同じ LJSpeech LJ001-0002 の文（Piper の IPA 音素列）
UTT = "LJ001-0002"
TEXT = "in being comparatively modern."
# Piper (en_US) 音素列: ^ + 音素間に _ (pad=0) を挟む形式
PH_STR = "ɪn bˈiːɪŋ kəmpˈæɹətɪvli mˈɑːdɚn."

pcfg = json.loads((WDIR / "piper-phoneme-config.json").read_text(encoding="utf-8"))
pmap = {k: v[0] for k, v in pcfg["phoneme_id_map"].items()}
id2sym = {v[0]: k for k, v in pcfg["phoneme_id_map"].items()}

# Piper と同様に BOS(^) + 0 挟み音素列 + EOS($)
ids_list = [pmap["^"], 0]
for ch in PH_STR:
    if ch in pmap:
        ids_list.append(pmap[ch])
        ids_list.append(0)
ids_list.append(pmap["$"])
chars = [id2sym.get(i, "?") for i in ids_list]
T_X = len(ids_list)


def check_dims(t_x, t_y):
    dims = {1, 2, 3, 4, 5, 7, 8, 24, 32, 48, 64, 96, 128, 129, 145, 192, 256, 512, 513}
    assert t_x not in dims and t_y not in dims and t_y % t_x, (t_x, t_y)


def load_models():
    d_ck = torch.load(PTDIR / "duration-student.pt", map_location="cpu", weights_only=False)
    a_ck = torch.load(PTDIR / "latent-student.pt", map_location="cpu", weights_only=False)
    g_ck = torch.load(PTDIR / "decoder-student.pt", map_location="cpu", weights_only=False)

    dc = d_ck["config"]
    dur = dur_mod.DurationStudent(
        vocab_size=int(dc["vocab_size"]),
        hidden=int(dc["hidden"]),
        depth=int(dc["depth"]),
        kernel_size=int(dc["kernel_size"]),
        max_tokens=int(dc["max_tokens"]),
    )
    dur.load_state_dict(d_ck["model_state_dict"], strict=True)

    ac_c = a_ck["config"]
    ac = lat_mod.ContextualLatentStudent(
        vocab_size=int(ac_c["vocab_size"]),
        hidden=int(ac_c["hidden"]),
        depth=int(ac_c["depth"]),
        token_depth=int(ac_c["token_depth"]),
        kernel_size=int(ac_c["kernel_size"]),
        out_channels=int(ac_c["out_channels"]),
    )
    ac.load_state_dict(a_ck["model_state_dict"], strict=True)

    gc = g_ck["config"]
    dec = dec_mod.DecoderStudent(
        in_channels=int(gc["in_channels"]),
        channels=tuple(int(c) for c in gc["channels"]),
        res_layers=int(gc.get("res_layers", 1)),
        variant=str(gc["variant"]),
        rank_ratio=float(gc.get("rank_ratio", 0.5)),
        activation=str(gc.get("activation", "leaky_relu")),
        stage_affine=bool(gc.get("stage_affine", False)),
        factorized_pre_rank=int(gc.get("factorized_pre_rank", 0)),
        piper_res_factor_rank_ratio=float(gc.get("piper_res_factor_rank_ratio", 0.0)),
        res_bank_scale_mode=str(gc.get("res_bank_scale_mode", "kept")),
        stage0_branches=tuple(int(i) for i in gc.get("stage0_branches", [0, 1, 2])),
        stage1_branches=tuple(int(i) for i in gc.get("stage1_branches", [0, 1, 2])),
        stage2_branches=tuple(int(i) for i in gc.get("stage2_branches", [0, 1, 2])),
        stage3_branches=tuple(int(i) for i in gc.get("stage3_branches", [0, 1, 2])),
        istft_n_fft=int(gc.get("istft_n_fft", 512)),
    )
    dec.load_state_dict(g_ck["model_state_dict"], strict=True)
    return dur, ac, dec, dc, ac_c, gc


def build_expanded(ids_1d: torch.Tensor, durations_1d: torch.Tensor) -> lat_mod.ExpandedFeatures:
    expanded_ids = torch.repeat_interleave(ids_1d, durations_1d)
    total_frames = int(expanded_ids.numel())
    frame_pos = torch.linspace(0.0, 1.0, total_frames, device=ids_1d.device)
    token_positions: list[float] = []
    duration_positions: list[float] = []
    n_tok = int(ids_1d.numel())
    for idx, dur_val in enumerate(durations_1d.tolist()):
        d_int = int(dur_val)
        tp = float(idx) / float(max(n_tok - 1, 1))
        token_positions.extend([tp] * d_int)
        if d_int == 1:
            duration_positions.append(0.0)
        else:
            duration_positions.extend([float(i) / float(d_int - 1) for i in range(d_int)])
    return lat_mod.ExpandedFeatures(
        ids=ids_1d,
        durations=durations_1d,
        expanded_ids=expanded_ids,
        frame_pos=frame_pos,
        token_pos=torch.as_tensor(token_positions, dtype=torch.float32),
        duration_pos=torch.as_tensor(duration_positions, dtype=torch.float32),
    )


def names_of(dur, ac, dec, mpd=None, msd=None):
    m = {}
    items = [("dur", dur), ("ac", ac), ("dec", dec)]
    if mpd is not None:
        items.append(("mpd", mpd))
    if msd is not None:
        items.append(("msd", msd))
    for prefix, mod in items:
        for n, sub in mod.named_modules():
            m[id(sub)] = f"{prefix}.{n}".strip(".")
    return m


# ---- 推論 ----
dur, ac, dec, dc, ac_c, gc = load_models()
dur.eval(); ac.eval(); dec.eval()

ids_2d = torch.tensor([ids_list], dtype=torch.long)
mask_2d = torch.ones_like(ids_2d, dtype=torch.bool)
ids_1d = ids_2d[0]

buf = bytearray()
vi = Values(T_X, buf)
ti = Tracer(names_of(dur, ac, dec), vi, REPO)

with torch.no_grad():
    torch.manual_seed(1234)
    sys.settrace(ti)
    log_dur = dur(ids_2d, mask_2d)
    durs = torch.clamp(torch.round(torch.expm1(log_dur[0])), min=1.0, max=float(dc["max_duration"])).long()
    feats = build_expanded(ids_1d, durs)
    z_tf = ac(feats)                                      # [T_y, 192]
    z_bct = z_tf.transpose(0, 1).unsqueeze(0)             # [1, 192, T_y]
    audio_i = dec(z_bct)                                  # [1, 1, 256*T_y]
    sys.settrace(None)

I_Y = int(durs.sum())
check_dims(T_X, I_Y)
vi.finish(I_Y)
dur_infer = durs.tolist()
pcm_f32 = audio_i[0, 0].numpy()

# ---- 学習（Duration + Latent + Decoder + MPD + MRSD の 1 step）----
dur, ac, dec, *_ = load_models()
torch.manual_seed(1234)
mpd = dec_mod.MultiPeriodDiscriminator(periods=(2, 3, 5, 7, 11), channels=(16, 32, 64, 128))
msd = dec_mod.MultiResolutionSpectralDiscriminator()
dur.train(); ac.train(); dec.train(); mpd.train(); msd.train()

T_Y = I_Y
y_teacher = audio_i.detach().clone()                      # [1, 1, 256*T_Y]
z_teacher = z_bct.detach().clone()                        # [1, 192, T_Y]
d_teacher = durs.clone()
feats_tr = build_expanded(ids_1d, d_teacher)

opt_g = torch.optim.AdamW(list(dur.parameters()) + list(ac.parameters()) + list(dec.parameters()), lr=1e-4)
opt_d = torch.optim.AdamW(list(mpd.parameters()) + list(msd.parameters()), lr=1e-4)

vt = Values(T_X, buf)
tr = Tracer(names_of(dur, ac, dec, mpd, msd), vt, REPO, again=("mpd", "msd"))

sys.settrace(tr)
log_dur_tr = dur(ids_2d, mask_2d)
loss_dur = F.smooth_l1_loss(log_dur_tr[0], torch.log1p(d_teacher.float()), beta=0.25)
z_pred_tf = ac(feats_tr)
z_pred = z_pred_tf.transpose(0, 1).unsqueeze(0)
loss_lat = F.l1_loss(z_pred, z_teacher)
y_hat = dec(z_pred)
loss_wav = F.l1_loss(y_hat, y_teacher)

# Discriminator forward (fake & real)
mpd_f, mpd_ff = mpd(y_hat)
msd_f, msd_ff = msd(y_hat)
with torch.no_grad():
    mpd_r, mpd_fr = mpd(y_teacher)
    msd_r, msd_fr = msd(y_teacher)

loss_adv = sum(torch.mean((1.0 - x) ** 2) for x in mpd_f + msd_f) / len(mpd_f + msd_f)
loss_fm = sum(F.l1_loss(f, r) for ff, fr in zip(mpd_ff + msd_ff, mpd_fr + msd_fr) for f, r in zip(ff, fr))
loss_g = loss_dur + loss_lat + 0.1 * loss_wav + 0.025 * loss_adv + 0.25 * loss_fm
opt_g.zero_grad()
loss_g.backward()
opt_g.step()

mpd_r2, _ = mpd(y_teacher)
mpd_f2, _ = mpd(y_hat.detach())
msd_r2, _ = msd(y_teacher)
msd_f2, _ = msd(y_hat.detach())
loss_d = (
    sum(torch.mean((1.0 - r) ** 2) + torch.mean(f ** 2) for r, f in zip(mpd_r2, mpd_f2))
    + sum(torch.mean((1.0 - r) ** 2) + torch.mean(f ** 2) for r, f in zip(msd_r2, msd_f2))
)
opt_d.zero_grad()
loss_d.backward()
opt_d.step()
sys.settrace(None)
vt.finish(T_Y)

off = len(vi.meta)
for fn in tr.data.values():
    for recs in fn.values():
        for rec in recs:
            for side in ("vi", "vo"):
                rec[side] = {k: [i + off for i in v] if isinstance(v, list) else v + off for k, v in rec[side].items()}

mods = (
    {"": {"cls": "sanoTTS (D+A+G)", "params": sum(p.numel() for m in (dur, ac, dec) for p in m.parameters())}}
    | describe(dur, "dur.")
    | describe(ac, "ac.")
    | describe(dec, "dec.")
    | describe(mpd, "mpd.")
    | describe(msd, "msd.")
)
OUT.with_name("sanotts_values.bin").write_bytes(buf)
pcm_i16 = (pcm_f32 * 32767.0).clip(-32768, 32767).astype("<i2").tobytes()

OUT.write_text(json.dumps({
    "n_vocab": int(ac_c["vocab_size"]),
    "torch": torch.__version__,
    "modules": mods,
    "dims": {"train": [T_X, T_Y], "infer": [T_X, I_Y]},
    "train": tr.data,
    "infer": ti.data,
    "utt": {
        "id": UTT,
        "text": TEXT,
        "ph": chars,
        "dur": {"train": dur_infer, "infer": dur_infer},
        "opts": {"max_duration": int(dc["max_duration"])},
        "sr": SR,
        "pcm": base64.b64encode(pcm_i16).decode(),
    },
    "values": vi.meta + vt.meta,
}, ensure_ascii=False, separators=(",", ":")))

print(f"wrote {OUT}: T_x={T_X} T_y={T_Y}/{I_Y}, values {len(vi.meta)} + {len(vt.meta)} ({len(buf) / 1e6:.2f} MB), "
      f"loss_g={float(loss_g):.3f}, loss_d={float(loss_d):.3f}")
