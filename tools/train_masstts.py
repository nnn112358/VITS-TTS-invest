"""MassTTS の FastPitch を短く学習する。MassTTS は学習済みの重みを公開していないので、図に値を入れるために自分で用意する。

使い方:  uv run --no-project --python 3.12 --with torch --with librosa --with soundfile --with soxr --with pyworld --with 'setuptools<81' --with numba --with scipy --with matplotlib --with einops \\
             --with omegaconf --with pypinyin --with transformers --with tqdm --with packaging python -W ignore tools/train_masstts.py [step 数]
- 出発点: NVIDIA の公開モデル tts_zh_fastpitch_sfspeech（weights/nemo_zh_sfspeech/fastpitch）。train_demo.ipynb に、コメントアウトされた形で書かれている +init_from_pretrained_model と同じもの。
  音素の表が違うので、音素の埋め込みは、声母・韻母・声調のベクトルを組み合わせて作り直す。MassTTS で増えた bert_layer は初期値から学習する。
- データ: AISHELL-3（Apache-2.0）の話者 SSB0380 の 100 文。4 文は学習に使わず、確認用にする。
- 出力: weights/masstts_aishell3/{model.pth, config.json, train.json, val.json, bert/, wav/}
"""
import json
import math
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

import masstts_env as env

STEPS = int(sys.argv[1]) if len(sys.argv) > 1 else 3000
OUT = env.WDIR / "masstts_aishell3"
for d in ("wav", "bert"):
    (OUT / d).mkdir(parents=True, exist_ok=True)
tmp = tempfile.TemporaryDirectory()
g = env.setup(Path(tmp.name))
torch.manual_seed(1234)
np.random.seed(1234)

# ---- 前処理: 音素と BERT の特徴（59 番のセルと同じ計算） ----
tok, bert = env.bert_model()
bert.cuda()
code = compile(env.cell(59), "cell59", "exec")
from pypinyin import Style, lazy_pinyin  # noqa: E402
rows = {"train": [], "val": []}
known = set(g.tok.SplitTokenizer().tokens)
for name, text in env.sentences().items():
    ns = dict(raw_text=text, torch=torch, np=np, tokenizer=tok, bert_model=bert, device="cuda", lazy_pinyin=lazy_pinyin, Style=Style)
    exec(code, ns)
    if lack := set(ns["phoneme"].split()) - known:  # MassTTS の音素の表にない音（軽声の u など）を含む文は使えない
        print("使わない文:", name, text, lack)
        continue
    np.save(OUT / "bert" / f"{name}.npy", ns["_vecs"])
    x = env.wave(name)
    sf.write(OUT / "wav" / f"{name}.wav", x, 22050)
    rows["val" if name in env.VAL else "train"].append({"audio_filepath": str(OUT / "wav" / f"{name}.wav"), "duration": len(x) / 22050, "text": text, "normalized_text": ns["phoneme"]})
for k, v in rows.items():
    (OUT / f"{k}.json").write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in v) + "\n")
print({k: (len(v), round(sum(r["duration"] for r in v), 1)) for k, v in rows.items()}, "秒")
del bert

# ---- 高さの平均とばらつき（45, 46 番のセルと同じ。まず仮の値で高さを取り出し、0 以外の値から計算する） ----
ds = env.fastpitch(g, env.config(OUT, pitch_mean=0., pitch_std=1.))
for p in (OUT / "sup/pitch").glob("*.pt"):
    p.unlink()
for d in (ds.ds_train, ds.ds_val):
    for i in range(len(d)):
        d[i]
f0 = np.concatenate([(v := torch.load(p).numpy())[v != 0] for p in sorted((OUT / "sup/pitch").glob("*.pt"))])
stat = {"pitch_mean": float(f0.mean()), "pitch_std": float(f0.std()), "pitch_fmin": float(f0.min()), "pitch_fmax": float(f0.max())}
print(stat)

net = env.fastpitch(g, env.config(OUT, **stat))
w = torch.load(env.WDIR / "nemo_zh_sfspeech/fastpitch/model_weights.ckpt", map_location="cpu", weights_only=True)
old = w.pop("fastpitch.encoder.word_emb.weight")
w = {k: v for k, v in w.items() if not k.startswith("preprocessor.") and "pitch_mean" not in k and "pitch_std" not in k}
r = net.load_state_dict(w, strict=False)
print("入っていない重み:", sorted({k.split(".weight")[0].split(".bias")[0] for k in r.missing_keys}), "余り:", r.unexpected_keys)

# ---- 音素の埋め込みを作り直す。NVIDIA のモデルの記号は「#声母 #韻母の部品 #声調」に分かれている ----
src = g.tok.ChinesePhonemesTokenizer(g2p=None, punct=True, apostrophe=True, pad_with_space=True)
assert len(src.tokens) == len(old), (len(src.tokens), len(old))
sid = {t: i for i, t in enumerate(src.tokens)}
from pypinyin.contrib.tone_convert import to_finals, to_initials  # noqa: E402
parts = {}  # 韻母・声母 → 部品の並び
for line in next((env.WDIR / "nemo_zh_sfspeech/fastpitch").glob("*pinyin_dict*")).read_text().splitlines():
    if "\t" in line:
        syl, ph = line.split("\t")
        ph = [p for p in ph.split() if p != "^"]
        ini, fin = to_initials(syl.lower(), strict=False), to_finals(syl.lower())
        if ini:
            parts.setdefault(ini, ph[:1])
        if fin and ph[1 if ini else 0:]:
            parts.setdefault(fin.replace("ü", "v"), ph[1 if ini else 0:])
emb, miss = net.fastpitch.encoder.word_emb.weight.data, []
for t, i in net.vocab._token2id.items():
    if t.startswith("@"):
        name, tone = t[1:].rstrip("12345"), t[-1] if t[-1].isdigit() else "5"
        if name in parts:
            emb[i] = old[[sid["#" + p] for p in parts[name]]].mean(0)
            if name not in "b p m f d t n l g k h j q x zh ch sh r z c s y w".split():
                emb[i] += old[sid["#" + tone]]
        else:
            miss.append(t)
    elif t in sid:
        emb[i] = old[sid[t]]
print("部品がわからず初期値のままの音素:", miss)

# ---- 学習 ----
net.cuda().train()
opt = torch.optim.AdamW(net.parameters(), 5e-4, betas=(.9, .999), weight_decay=1e-6)
loader = torch.utils.data.DataLoader(net.ds_train, batch_size=32, shuffle=True, collate_fn=net.ds_train._collate_fn, num_workers=8, persistent_workers=True)
lr = lambda s: 5e-4 * min((s + 1) / 100, .1 + .9 * (1 + math.cos(math.pi * s / STEPS)) / 2)
step, t0 = 0, time.time()
while step < STEPS:
    for batch in loader:
        batch = [b.cuda() if torch.is_tensor(b) else b for b in batch]
        for p in opt.param_groups:
            p["lr"] = lr(step)
        loss = net.training_step(batch, step)
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1000.)
        opt.step()
        step += 1
        if step % 200 == 0 or step == 1:
            print(step, net.current_epoch, {k: round(v, 4) for k, v in net.logged.items()}, f"{time.time() - t0:.0f}s", flush=True)
        if step >= STEPS:
            break
    net.current_epoch += 1

torch.save({"model": {k: v.cpu() for k, v in net.state_dict().items()}, "step": step, "epoch": net.current_epoch}, OUT / "model.pth")
(OUT / "config.json").write_text(json.dumps(stat | {"step": step, "epoch": net.current_epoch}, indent=1))

# ---- 音を確かめる ----
net.eval()
voc = env.vocoder(g).cuda()
(OUT / "samples").mkdir(exist_ok=True)
for split, d in (("val", net.ds_val), ("train", net.ds_train)):
    for i in range(4):
        row = rows[split][i]
        b = torch.from_numpy(np.load(OUT / "bert" / (Path(row["audio_filepath"]).stem + ".npy")).T[None]).cuda()
        with torch.no_grad():
            mel = net.generate_spectrogram(tokens=net.parse(str_input=row["normalized_text"], normalize=False), pace=1, bert_feats=b)
            a = voc.convert_spectrogram_to_audio(spec=mel)[0].cpu().numpy()
        sf.write(OUT / "samples" / f"{split}_{Path(row['audio_filepath']).stem}.wav", a, 22050)
        print(split, row["text"], round(len(a) / 22050, 2), "秒 録音は", round(row["duration"], 2))
