"""repos/ 以下の実装からコード抜粋を取り出し、tts_lineage_viz.html を生成する。

使い方:  uv run python tools/build_viz.py
- コードは各リポジトリのファイルから行番号付きでそのまま抜き出す（共通インデントのみ詰める）。
- 開始・終了は部分文字列で指定するので、リポジトリを更新しても行番号は自動で追従する。
"""
from __future__ import annotations

import html as html_mod
import json
import re
import subprocess
import textwrap
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DOCS = ROOT / "docs"
REPOS = ROOT / "repos"
TEMPLATE = Path(__file__).with_name("viz_template.html")
OUT = DOCS / "index.html"
PAPERS_TEMPLATE = Path(__file__).with_name("papers_template.html")
PAPERS_OUT = DOCS / "papers.html"

# モデル id → 構成ページ（tools/build_vits_viz.py が docs/arch/ に作る）
PAGES = {"vits": "arch/vits_architecture.html", "vits2": "arch/vits2_architecture.html", "bert": "arch/bert_vits2_architecture.html", "sbv2": "arch/style_bert_vits2_architecture.html",
         "mbistft": "arch/mb_istft_vits_architecture.html", "piper": "arch/piper_architecture.html", "piperplus": "arch/piper_plus_architecture.html",
         "masstts": "arch/masstts_architecture.html", "melo": "arch/melotts_architecture.html",
         "sanotts": "arch/sanotts_architecture.html", "sanotts_jp": "arch/sanotts_jp_architecture.html"}

# ローカルにコピーした関連論文（papers/ 以下）
PAPERS = {
    "vits": {
        "id": "vits", "name": "VITS", "venue": "ICML 2021", "role": "本流（原点）",
        "title": "Conditional Variational Autoencoder with Adversarial Learning for End-to-End Text-to-Speech",
        "jaTitle": "End-to-End Text-to-Speechのための敵対的学習を伴う条件付き変分オートエンコーダ (VITS)",
        "arxiv": "https://arxiv.org/abs/2106.06103",
        "html": "papers/vits_2106.06103/vits_2106.06103.ja.html",
        "models": ["vits", "vits2", "mbistft", "piper", "piperplus"],
    },
    "vits2": {
        "id": "vits2", "name": "VITS2", "venue": "INTERSPEECH 2023", "role": "本流（第2世代）",
        "title": "VITS2: Improving Quality and Efficiency of Single-Stage Text-to-Speech with Adversarial Learning and Architecture Design",
        "jaTitle": "VITS2: 敵対的学習とアーキテクチャ設計による単一段階Text-to-Speechの品質と効率の改善",
        "arxiv": "https://arxiv.org/abs/2307.16430",
        "html": "papers/vits2_2307.16430/vits2_2307.16430.ja.html",
        "models": ["vits2", "bert", "sbv2", "melo"],
    },
    "glow_tts": {
        "id": "glow_tts", "name": "Glow-TTS", "venue": "NeurIPS 2020", "role": "前駆（Flow + MAS 発祥）",
        "title": "Glow-TTS: A Generative Flow for Text-to-Speech via Monotonic Alignment Search",
        "jaTitle": "Glow-TTS: Monotonic Alignment Search を用いたテキスト音声合成のための生成フロー",
        "arxiv": "https://arxiv.org/abs/2005.11129",
        "html": "papers/glow_tts_2005.11129/glow_tts_2005.11129.ja.html",
        "models": ["vits"],
    },
    "hifigan": {
        "id": "hifigan", "name": "HiFi-GAN", "venue": "NeurIPS 2020", "role": "前駆（GAN ボコーダ / Decoder）",
        "title": "HiFi-GAN: Generative Adversarial Networks for Efficient and High Fidelity Speech Synthesis",
        "jaTitle": "HiFi-GAN: 効率的かつ高忠実度な音声合成のための敵対的生成ネットワーク",
        "arxiv": "https://arxiv.org/abs/2010.05646",
        "html": "papers/hifigan_2010.05646/hifigan_2010.05646.ja.html",
        "models": ["vits", "vits2", "masstts", "bert", "sbv2", "melo", "piper"],
    },
    "fish_speech": {
        "id": "fish_speech", "name": "Fish-Speech", "venue": "arXiv 2024", "role": "後継（Bert-VITS2 からの推奨移行先）",
        "title": "Fish-Speech: Leveraging Large Language Models for Advanced Multilingual Text-to-Speech Synthesis",
        "jaTitle": "Fish-Speech: 高度な多言語Text-to-Speech合成のための大規模言語モデルの活用",
        "arxiv": "https://arxiv.org/abs/2411.01156",
        "html": "papers/fish_speech_2411.01156/fish_speech_2411.01156.ja.html",
        "models": ["bert"],
    },
    "mb_istft_vits": {
        "id": "mb_istft_vits", "name": "MB-iSTFT-VITS", "venue": "ICASSP 2023", "role": "派生（軽量・高速化）",
        "title": "Lightweight and High-Fidelity End-to-End Text-to-Speech with Multi-Band Generation and Inverse Short-Time Fourier Transform",
        "jaTitle": "マルチバンド生成と逆短時間フーリエ変換による軽量かつ高忠実度エンドツーエンドテキスト音声合成",
        "arxiv": "https://arxiv.org/abs/2210.15975",
        "html": "papers/mb_istft_vits_2210.15975/mb_istft_vits_2210.15975.ja.html",
        "models": ["mbistft", "piperplus"],
    },
    "istftnet": {
        "id": "istftnet", "name": "iSTFTNet", "venue": "ICASSP 2022", "role": "前駆（iSTFT を使う Decoder）",
        "title": "iSTFTNet: Fast and Lightweight Mel-Spectrogram Vocoder Incorporating Inverse Short-Time Fourier Transform",
        "jaTitle": "iSTFTNet: 逆短時間フーリエ変換を組み込んだ高速・軽量メルスペクトログラムボコーダ",
        "arxiv": "https://arxiv.org/abs/2203.02395",
        "html": "papers/istftnet_2203.02395/istftnet_2203.02395.ja.html",
        "models": ["mbistft", "piperplus"],
    },
    "multiband_melgan": {
        "id": "multiband_melgan", "name": "Multi-band MelGAN", "venue": "arXiv 2020", "role": "前駆（帯域分割）",
        "title": "Multi-band MelGAN: Faster Waveform Generation for High-Quality Text-to-Speech",
        "jaTitle": "マルチバンド MelGAN: 高品質テキスト音声合成のための高速波形生成",
        "arxiv": "https://arxiv.org/abs/2005.05106",
        "html": "papers/multiband_melgan_2005.05106/multiband_melgan_2005.05106.ja.html",
        "models": ["mbistft", "piperplus"],
    },
    "fastpitch": {
        "id": "fastpitch", "name": "FastPitch", "venue": "ICASSP 2021", "role": "土台（MassTTS の音響モデル）",
        "title": "FastPitch: Parallel Text-to-speech with Pitch Prediction",
        "jaTitle": "FastPitch: ピッチ予測による並列テキスト音声合成",
        "arxiv": "https://arxiv.org/abs/2006.06873",
        "html": "papers/fastpitch_2006.06873/fastpitch_2006.06873.ja.html",
        "models": ["masstts"],
    },
    "one_tts_align": {
        "id": "one_tts_align", "name": "One TTS Alignment", "venue": "arXiv 2021", "role": "土台（音素とフレームの対応づけ）",
        "title": "One TTS Alignment To Rule Them All",
        "jaTitle": "全TTSモデルを統べる一つのアライメント",
        "arxiv": "https://arxiv.org/abs/2108.10447",
        "html": "papers/one_tts_align_2108.10447/one_tts_align_2108.10447.ja.html",
        "models": ["masstts"],
    },
    "openvoice": {
        "id": "openvoice", "name": "OpenVoice", "venue": "arXiv 2023", "role": "同じ作者の論文（声の複製）",
        "title": "OpenVoice: Versatile Instant Voice Cloning",
        "jaTitle": "OpenVoice：汎用的な即時音声クローニング",
        "arxiv": "https://arxiv.org/abs/2312.01479",
        "html": "papers/openvoice_2312.01479/openvoice_2312.01479.ja.html",
        "models": ["melo"],
    },
    "ecapa_tdnn": {
        "id": "ecapa_tdnn", "name": "ECAPA-TDNN", "venue": "INTERSPEECH 2020", "role": "部品（話者エンコーダ、旧版）",
        "title": "ECAPA-TDNN: Emphasized Channel Attention, Propagation and Aggregation in TDNN Based Speaker Verification",
        "jaTitle": "ECAPA-TDNN：話者照合におけるTDNNベースの強調チャネルアテンション・伝播・集約",
        "arxiv": "https://arxiv.org/abs/2005.07143",
        "html": "papers/ecapa_tdnn_2005.07143/ecapa_tdnn_2005.07143.ja.html",
        "models": ["piperplus"],
    },
    "fly_tts": {
        "id": "fly_tts", "name": "FLY-TTS", "venue": "INTERSPEECH 2024", "role": "比較（VITS と MB-iSTFT-VITS を測定）",
        "title": "FLY-TTS: Fast, Lightweight and High-Quality End-to-End Text-to-Speech Synthesis",
        "jaTitle": "FLY-TTS: 高速・軽量・高品質なエンドツーエンド音声合成",
        "arxiv": "https://arxiv.org/abs/2407.00753",
        "html": "papers/fly_tts_2407.00753/fly_tts_2407.00753.ja.html",
        "models": ["vits", "mbistft"],
    },
    "limmits24": {
        "id": "limmits24", "name": "LIMMITS'24 VITS2", "venue": "arXiv 2024", "role": "応用（VITS2 + BERT）",
        "title": "A multi-speaker multi-lingual voice cloning system based on VITS2 for LIMMITS 2024 challenge",
        "jaTitle": "LIMMITS 2024チャレンジのためのVITS2に基づくマルチスピーカー多言語音声クローニングシステム",
        "arxiv": "https://arxiv.org/abs/2406.17801",
        "html": "papers/limmits2024_vits2_2406.17801/limmits2024_vits2_2406.17801.ja.html",
        "models": ["vits2"],
    },
    "jchar_tts": {
        "id": "jchar_tts", "name": "VITS vs Style-Bert-VITS2", "venue": "IEEE UEMCON 2025", "role": "比較（日本語のキャラクター音声）",
        "title": "Comparative Evaluation of Expressive Japanese Character Text-to-Speech with VITS and Style-BERT-VITS2",
        "jaTitle": "VITS と Style-BERT-VITS2 による表現豊かな日本語キャラクター音声合成の比較評価",
        "arxiv": "https://arxiv.org/abs/2505.17320",
        "html": "papers/JCharTTS_2505.17320/JCharTTS_2505.17320.ja.html",
        "models": ["vits", "sbv2"],
    },
    "wenetspeech4tts": {
        "id": "wenetspeech4tts", "name": "WenetSpeech4TTS", "venue": "INTERSPEECH 2024", "role": "応用（ピンイン変換に使用）",
        "title": "WenetSpeech4TTS: A 12,800-hour Mandarin TTS Corpus for Large Speech Generation Model Benchmark",
        "jaTitle": "WenetSpeech4TTS: 大規模音声生成モデルベンチマーク用12,800時間の中国語TTSコーパス",
        "arxiv": "https://arxiv.org/abs/2406.05763",
        "html": "papers/wenetspeech4tts_2406.05763/wenetspeech4tts_2406.05763.ja.html",
        "models": ["bert"],
    },
    # arXiv の HTML から全訳した論文
    "audiobook": {
        "id": "audiobook", "name": "TACA-TTS（オーディオブック）", "venue": "INTERSPEECH 2024", "role": "応用（TTS 本体に使用）",
        "title": "Text-aware and Context-aware Expressive Audiobook Speech Synthesis",
        "jaTitle": "テキストと文脈を考慮した表現豊かなオーディオブック音声合成",
        "arxiv": "https://arxiv.org/abs/2406.05672",
        "html": "papers/taca_tts_2406.05672/taca_tts_2406.05672.ja.html",
        "models": ["bert"],
    },
    "melo_clone": {
        "id": "melo_clone", "name": "翻訳と声の複製システム", "venue": "Forum Acusticum 2025", "role": "応用（30 分の音声で追加学習）",
        "title": "Open-Source System for Multilingual Translation and Cloned Speech Synthesis",
        "jaTitle": "多言語翻訳と声の複製のためのオープンソースシステム",
        "arxiv": "https://arxiv.org/abs/2507.02530",
        "html": "papers/melo_clone_2507.02530/melo_clone_2507.02530.ja.html",
        "models": ["melo"],
    },
    "deepfake26": {
        "id": "deepfake26", "name": "合成音声の検出", "venue": "arXiv 2026", "role": "応用（検出対象として使用）",
        "title": "Audio Deepfake Detection in the Age of Advanced Text-to-Speech models",
        "jaTitle": "高度な音声合成モデルの時代における音声ディープフェイク検出",
        "arxiv": "https://arxiv.org/abs/2601.20510",
        "html": "papers/tts_deepfake_2601.20510/tts_deepfake_2601.20510.ja.html",
        "models": ["melo"],
    },
    "piper_fa": {
        "id": "piper_fa", "name": "ペルシャ語の読み改善", "venue": "arXiv 2025", "role": "応用（音素化を差し替え）",
        "title": "Beyond Unified Models: A Service-Oriented Approach to Low Latency, Context Aware Phonemization for Real Time TTS",
        "jaTitle": "統合モデルを超えて: リアルタイム音声合成のための、低遅延で文脈を考慮した音素化へのサービス指向アプローチ",
        "arxiv": "https://arxiv.org/abs/2512.08006",
        "html": "papers/piper_ezafe_2512.08006/piper_ezafe_2512.08006.ja.html",
        "models": ["piper"],
    },
    "blind_spots": {
        "id": "blind_spots", "name": "Hearing's Blind Spots", "venue": "arXiv 2026", "role": "応用（計算の削り方）",
        "title": "Hearing's Blind Spots: Toward Perceptual Compute Allocation in Neural Text-to-Speech",
        "jaTitle": "聴覚の盲点: ニューラル音声合成における、知覚に基づく計算配分に向けて",
        "arxiv": "https://arxiv.org/abs/2610.14056",
        "html": "papers/blind_spots_2610.14056/blind_spots_2610.14056.ja.html",
        "models": ["piper"],
    },
    "roberta_wwm": {
        "id": "roberta_wwm", "name": "中国語 RoBERTa-wwm", "venue": "IEEE/ACM TASLP 2021", "role": "部品（中国語 BERT）",
        "title": "Pre-Training with Whole Word Masking for Chinese BERT",
        "jaTitle": "中国語 BERT のための単語全体マスクによる事前学習",
        "arxiv": "https://arxiv.org/abs/1906.08101",
        "html": "papers/roberta_wwm_1906.08101/roberta_wwm_1906.08101.ja.html",
        "models": ["masstts", "bert", "melo"],
    },
    "wavlm": {
        "id": "wavlm", "name": "WavLM", "venue": "arXiv 2021", "role": "部品（識別器が使う音声モデル）",
        "title": "WavLM: Large-Scale Self-Supervised Pre-Training for Full Stack Speech Processing",
        "jaTitle": "WavLM: 音声処理全般のための大規模自己教師あり事前学習",
        "arxiv": "https://arxiv.org/abs/2110.13900",
        "html": "papers/wavlm_2110.13900/wavlm_2110.13900.ja.html",
        "models": ["bert", "sbv2", "piperplus"],
    },
    "campp": {
        "id": "campp", "name": "CAM++", "venue": "arXiv 2023", "role": "部品（話者エンコーダ）",
        "title": "CAM++: A Fast and Efficient Network for Speaker Verification Using Context-Aware Masking",
        "jaTitle": "CAM++: 文脈を考慮したマスクを用いる高速で効率的な話者照合ネットワーク",
        "arxiv": "https://arxiv.org/abs/2303.00332",
        "html": "papers/campplus_2303.00332/campplus_2303.00332.ja.html",
        "models": ["piperplus"],
    },
    "sanotts": {
        "id": "sanotts", "name": "sanoTTS", "venue": "arXiv 2026", "role": "派生（マイコン向け超軽量蒸留）",
        "title": "sanoTTS: The Smallest Real-Time Neural TTS on a General-Purpose Microcontroller",
        "jaTitle": "saanoTTS: 汎用マイコン上でリアルタイム動作する最小のニューラル音声合成",
        "arxiv": "https://arxiv.org/abs/2608.21378",
        "html": "papers/sanotts_2608.21378/sanotts_2608.21378.ja.html",
        "models": ["sanotts", "sanotts_jp", "piper"],
    },
}

# ディレクトリ → (GitHub, ライセンス)
REPO_META = {
    "vits": ("jaywalnut310/vits", "MIT"),
    "vits2_p0p4k": ("p0p4k/vits2_pytorch", "MIT"),
    "vits2_daniilrobnikov": ("daniilrobnikov/vits2", "MIT"),
    "MassTTS": ("anyvoiceai/MassTTS", "Apache-2.0"),
    "Bert-VITS2": ("fishaudio/Bert-VITS2", "AGPL-3.0"),
    "Style-Bert-VITS2": ("litagin02/Style-Bert-VITS2", "AGPL-3.0"),
    "MB-iSTFT-VITS": ("MasayaKawamura/MB-iSTFT-VITS", "Apache-2.0"),
    "MeloTTS": ("myshell-ai/MeloTTS", "MIT"),
    "piper_rhasspy": ("rhasspy/piper", "MIT"),
    "piper1-gpl": ("OHF-Voice/piper1-gpl", "GPL-3.0-or-later"),
    "piper-plus": ("ayutaz/piper-plus", "MIT"),
    "sanoTTS": ("Ampixa/sanoTTS", "GPL-3.0"),
    "sanoTTS-jp": ("ayutaz/sanoTTS-jp", "MIT"),
}


def git(d: str, *args: str) -> str:
    return subprocess.run(["git", "-C", str(REPOS / d), *args], capture_output=True, text=True, check=True).stdout.strip()


def repo_info(d: str) -> dict:
    gh, lic = REPO_META[d]
    return {
        "dir": d, "repo": gh, "license": lic,
        "sha": git(d, "rev-parse", "HEAD"),
        "date": git(d, "log", "-1", "--format=%cs"),
        "branch": git(d, "branch", "--show-current"),
    }


_cache: dict[tuple[str, str], list[str]] = {}


def read_lines(d: str, path: str) -> list[str]:
    key = (d, path)
    if key not in _cache:
        if "#cell" in path:  # Jupyter ノートブックの特定セル
            nb, cell = path.split("#cell")
            src = json.loads((REPOS / d / nb).read_text(encoding="utf-8"))["cells"][int(cell)]["source"]
            _cache[key] = "".join(src).splitlines()
        else:
            _cache[key] = (REPOS / d / path).read_text(encoding="utf-8").splitlines()
    return _cache[key]


def seg(d: str, path: str, start: str, end: str | None = None, n: int | None = None,
        after: str | None = None, hl: tuple[str, ...] = ()) -> dict:
    """start を含む行から end を含む行まで（または n 行）を抜き出す。after があればその行より後を探す。"""
    lines = read_lines(d, path)
    i0 = 0
    if after:
        i0 = next(i for i, l in enumerate(lines) if after in l) + 1
    try:
        s = next(i for i in range(i0, len(lines)) if start in lines[i])
    except StopIteration:
        raise SystemExit(f"start not found: {d}/{path}: {start!r}")
    if n is not None:
        e = s + n - 1
    else:
        try:
            e = next(i for i in range(s + 1, len(lines)) if end in lines[i])
        except StopIteration:
            raise SystemExit(f"end not found: {d}/{path}: {end!r}")
    body = lines[s:e + 1]
    ded = textwrap.dedent("\n".join(body)).split("\n")
    return {
        "dir": d, "path": path, "a": s + 1, "b": e + 1,
        "lines": ded,
        "hl": [i for i, l in enumerate(body) if any(h in l for h in hl)],
    }


def snip(title: str, *segs: dict) -> dict:
    return {"title": title, "segs": list(segs)}


# =====================================================================
#  モデル定義（本文は repos/ のコードと README を読んで確認した内容）
# =====================================================================
MODELS = [
    {
        "id": "vits", "name": "VITS", "task": "TTS", "fam": "attention", "grp": "vits", "row": 0.5, "col": 0,
        "paper": True, "paperTxt": "あり (ICML 2021)", "nodeSub": "ICML 2021",
        "paperId": "vits",
        "paperLink": ["Conditional Variational Autoencoder with Adversarial Learning for End-to-End Text-to-Speech", "https://arxiv.org/abs/2106.06103"],
        "relatedPapers": [["glow_tts", "前駆: Flow + MAS 発祥"], ["hifigan", "前駆: Decoder (GAN ボコーダ)"], ["fly_tts", "比較: MB-iSTFT-VITS と速度・品質"], ["jchar_tts", "比較: Style-Bert-VITS2 と日本語で"]],
        "repos": [["vits", "公式"]],
        "lineage": "VAE + Flow + GAN による End-to-End TTS の原点",
        "parents": [],
        "desc": "テキストから波形までを 1 つのモデルで学習する End-to-End TTS。音響モデルとボコーダの 2 段構成をやめ、<b>VAE の潜在変数 z</b> を介して両者をつないだ。Normalizing Flow で事前分布を柔軟にし、HiFi-GAN 型の Decoder を敵対的に学習する。",
        "comps": ["TextEncoder (相対位置 Transformer)", "PosteriorEncoder (WN)", "ResidualCouplingBlock ×4", "StochasticDurationPredictor", "MAS (Cython)", "Generator (HiFi-GAN V1)", "MultiPeriodDiscriminator"],
        "findings": [
            "<code>models.py</code> の <code>SynthesizerTrn</code> が <code>enc_p / enc_q / flow / dp / dec</code> の 5 部品を持つ。以降の派生はほぼこの名前のまま引き継いでいる。",
            "<code>use_sdp=True</code> で確率的な StochasticDurationPredictor、False で決定的な DurationPredictor（MSE）に切り替わる。",
            "アライメントは <code>monotonic_align.maximum_path</code>（Cython）。事前分布と z_p の対数尤度 <code>neg_cent</code> を最大化する単調パスを探す。",
            "Decoder には z を <code>segment_size</code> だけランダムに切り出して入力し、波形生成の学習メモリを抑えている（<code>rand_slice_segments</code>）。",
            "<code>voice_conversion()</code> も実装済み。話者埋め込みを差し替えて Flow を往復させるだけで声質変換ができる。",
        ],
        "cmp": ["PyTorch（train.py, DDP）", "音素埋め込み", "ResidualCoupling (WN) ×4", "SDP / DP + MAS", "HiFi-GAN", "PyTorch のみ"],
        "snippets": [
            snip("SynthesizerTrn の構成部品",
                 seg("vits", "models.py", "self.enc_p = TextEncoder(n_vocab,", "self.emb_g = nn.Embedding",
                     hl=("self.enc_p =", "self.dec =", "self.enc_q =", "self.flow =", "self.dp ="))),
            snip("forward（学習）",
                 seg("vits", "models.py", "def forward(self, x, x_lengths, y, y_lengths, sid=None):", "return o, l_length",
                     hl=("self.enc_p(", "self.enc_q(", "self.flow(", "maximum_path", "self.dp(x, x_mask, w", "self.dec("))),
            snip("infer（推論）",
                 seg("vits", "models.py", "def infer(self, x, x_lengths, sid=None", "return o, attn, y_mask",
                     hl=("reverse=True, noise_scale=noise_scale_w", "generate_path", "torch.randn_like", "self.flow(z_p", "self.dec("))),
            snip("voice_conversion",
                 seg("vits", "models.py", "def voice_conversion(", "return o_hat",
                     hl=("self.flow(z, y_mask, g=g_src)", "reverse=True"))),
        ],
    },
    {
        "id": "vits2", "name": "VITS2", "task": "TTS", "fam": "attention", "grp": "vits2", "row": 0, "col": 0,
        "paper": True, "paperTxt": "あり (INTERSPEECH 2023)", "nodeSub": "INTERSPEECH 2023",
        "paperId": "vits2",
        "paperLink": ["VITS2: Improving Quality and Efficiency of Single-Stage Text-to-Speech with Adversarial Learning and Architecture Design", "https://arxiv.org/abs/2307.16430"],
        "relatedPapers": [["vits", "ベースモデル"], ["hifigan", "Decoder (HiFi-GAN)"], ["limmits24", "応用: VITS2 + BERT + 言語 ID"]],
        "repos": [["vits2_p0p4k", "非公式"], ["vits2_daniilrobnikov", "非公式"]],
        "lineage": "Duration 予測の敵対的学習・Transformer Flow 導入",
        "parents": [["vits", "Duration GAN", "solid"]],
        "desc": "VITS の不自然なリズムと学習効率を改善した第 2 世代。Duration Predictor を<b>識別器と敵対的に学習</b>させ、Flow の結合層に <b>Transformer</b> を入れ、MAS に<b>減衰するノイズ</b>を加える。公式実装はなく、論文を元にした非公式実装が使われている。",
        "comps": ["DurationDiscriminatorV1/V2", "ResidualCouplingTransformersBlock", "Noise-scaled MAS", "話者条件付き TextEncoder", "Mel PosteriorEncoder"],
        "findings": [
            "p0p4k 版は論文の各要素を設定フラグで ON/OFF できる: <code>use_transformer_flows</code>, <code>transformer_flow_type</code>, <code>use_spk_conditioned_encoder</code>, <code>use_noise_scaled_mas</code>, <code>use_duration_discriminator</code>, <code>use_mel_posterior_encoder</code>。",
            "DurationDiscriminator は TextEncoder の隠れ状態 x（<code>detach</code>）と継続長（正解 <code>logw_</code> / 予測 <code>logw</code>）を受け取り、real / fake の確率を出す。",
            "Transformer Flow（<code>pre_conv</code> 型）は結合層の入力半分 x0 に 2 層 Transformer を通して残差加算し、その後 WN に入れる。",
            "MAS のノイズは <code>std(neg_cent) × randn × current_mas_noise_scale</code>。初期値 0.01 から 1 step ごとに 2e-6 ずつ下げ、0 で止まる（train.py）。",
            "daniilrobnikov 版は <code>model/</code> 以下に encoders / normalizing_flows / duration_predictors / decoder と分割し、<code>speaker_cond_layer</code> や <code>mas_noise_scale_decay</code> を引数で持つ。README で WIP と明記。",
            "どちらも LICENSE は VITS のもの（MIT, Copyright Jaehyeon Kim）を引き継いでいる。",
        ],
        "cmp": ["PyTorch（train.py, AMP）", "音素埋め込み（+話者条件）", "Transformer Coupling", "DP + Duration Discriminator + ノイズ付き MAS", "HiFi-GAN", "PyTorch / ONNX（export_onnx.py）"],
        "snippets": [
            snip("DurationDiscriminatorV1",
                 seg("vits2_p0p4k", "models.py", "def forward_probability(self, x, x_mask, dur, g=None):", "return output_probs",
                     hl=("self.dur_proj(dur)", "torch.cat([x, dur]", "self.output_layer(x)", "for dur in [dur_r, dur_hat]"))),
            snip("Transformer Flow 層",
                 seg("vits2_p0p4k", "models.py", "self.pre_transformer = attentions.Encoder(", n=9,
                     after="class ResidualCouplingTransformersLayer(nn.Module)", hl=("pre_transformer",)),
                 seg("vits2_p0p4k", "models.py", "def forward(self, x, x_mask, g=None, reverse=False):", "return x",
                     after="class ResidualCouplingTransformersLayer(nn.Module)",
                     hl=("self.pre_transformer(", "x0_ = x0_ + x0", "self.pre(x0_)"))),
            snip("ノイズ付き MAS",
                 seg("vits2_p0p4k", "models.py", "if self.use_noise_scaled_mas:", ".detach()",
                     hl=("epsilon", "torch.randn_like(neg_cent)", "maximum_path")),
                 seg("vits2_p0p4k", "train.py", "current_mas_noise_scale = (", "net_g.module.current_mas_noise_scale = max",
                     hl=("noise_scale_delta * global_step",))),
            snip("Duration 識別器の学習（train.py）",
                 seg("vits2_p0p4k", "train.py", "# Duration Discriminator", "scaler.unscale_(optim_dur_disc)",
                     hl=("net_dur_disc(", "logw_.detach(), logw.detach()", "discriminator_loss(y_dur_hat_r"))),
            snip("daniilrobnikov 版の構成",
                 seg("vits2_daniilrobnikov", "model/models.py", "self.enc_p = TextEncoder(", "self.dp = DurationPredictor(",
                     hl=("speaker_cond_layer", "use_transformer_flow", "n_layers_q"))),
        ],
    },
    {
        "id": "masstts", "name": "MassTTS", "task": "TTS", "fam": "structure", "grp": "vits2", "row": 1, "col": 0,
        "paper": False, "paperTxt": "なし", "nodeSub": "FastPitch + BERT",
        "relatedPapers": [["hifigan", "ボコーダ (HiFi-GAN)"], ["fastpitch", "土台: 音響モデル"], ["one_tts_align", "土台: 対応づけの学習"], ["roberta_wwm", "部品: 中国語 BERT"]],
        "repos": [["MassTTS", "公式"]],
        "lineage": "Bert-VITS2 の核心アイデアの由来となった TTS プロジェクト",
        "parents": [],
        "desc": "VITS 系ではなく、<b>NVIDIA NeMo の FastPitch + HiFi-GAN</b> に<b>中国語 BERT の特徴量</b>を足した TTS デモ。NeMo を clone して <code>replace_files/</code> のファイルで上書きする構成になっている。BERT のベクトルを音素の数だけ複製して音素埋め込みに加算する方式が、そのまま Bert-VITS2 に受け継がれた。",
        "comps": ["NeMo FastPitch", "HiFi-GAN", "chinese-roberta-wwm-ext-large", "bert_layer (Conv1d ×3)", "pypinyin で音素長に展開"],
        "findings": [
            "モデル本体のコードはなく、<code>replace_files/</code>（fs_model.py, bert_tsfm.py, dataset.py など）で NeMo の FastPitch を書き換える。手順は <code>train_demo.ipynb</code>。",
            "BERT は <code>hfl/chinese-roberta-wwm-ext-large</code> の <code>hidden_states[-3]</code>（GPT-2 中国語版にも切替可）。",
            "1 文字のベクトルを pinyin の声母・韻母の数だけ複製して音素長に揃える。Bert-VITS2 の <code>word2ph</code> と同じ考え方。",
            "FFTransformerEncoder に <code>bert_layer</code>（Conv1d 1024→512→512→d_model）を追加し、音素埋め込みに加算する。",
            "Bert-VITS2 の README（コメントアウト部分）によると、MassTTS を試したところ FastSpeech 系は VITS より音質が劣り学習手順も複雑だったため、同じ考え方で BERT を VITS に入れた。",
        ],
        "cmp": ["NVIDIA NeMo（Lightning）", "音素 + BERT（Conv 射影して加算）", "なし（FastPitch）", "FastPitch の継続長・ピッチ予測", "HiFi-GAN（別学習）", "NeMo"],
        "snippets": [
            snip("BERT 特徴の注入（bert_tsfm.py）",
                 seg("MassTTS", "replace_files/bert_tsfm.py", "self.bert_layer = None", n=7, hl=("nn.Conv1d(bert_feats, 512",)),
                 seg("MassTTS", "replace_files/bert_tsfm.py", "def forward(self, input, bert_feats=None, conditioning=0):", "return self._forward(",
                     hl=("self.bert_layer(bert_feats)", "x = x + bert_feats"))),
            snip("BERT 特徴の抽出と音素長への複製（notebook）",
                 seg("MassTTS", "train_demo.ipynb#cell34", "with torch.no_grad():", "_vecs = np.stack(",
                     hl=("output_hidden_states=True", "[-3:-2]", "lazy_pinyin(", "_vecs.extend([_vec]*2)", "_vecs.append(_vec)"))),
        ],
    },
    {
        "id": "bert", "name": "Bert-VITS2", "task": "TTS", "fam": "ff", "grp": "vits2", "row": 0.5, "col": 1,
        "paper": False, "paperTxt": "なし (VITS2 + MassTTS 由来)", "nodeSub": "論文なし · 派生",
        "relatedPapers": [["vits2", "バックボーン"], ["hifigan", "Decoder (HiFi-GAN)"], ["fish_speech", "README で推奨の後継"], ["roberta_wwm", "部品: 中国語 BERT"], ["wavlm", "部品: 識別器"], ["audiobook", "応用: オーディオブック"], ["wenetspeech4tts", "応用: ピンイン変換に使用"]],
        "repos": [["Bert-VITS2", ""]],
        "lineage": "VITS2 に多言語 BERT 特徴量を統合し抑揚を向上",
        "parents": [["vits2", "+ 多言語 BERT", "solid"], ["masstts", "核心アイデア", "idea"]],
        "desc": "VITS2 のバックボーンに、<b>中国語・日本語・英語の BERT 特徴量</b>をテキストエンコーダへ加算する構成を足したモデル。音素・声調・言語 ID の埋め込みと BERT 特徴を足し合わせるので、文脈に応じた抑揚が付く。",
        "comps": ["VITS2 バックボーン", "bert_proj / ja_bert_proj / en_bert_proj", "tone_emb / language_emb", "SDP + DP（sdp_ratio で混合）", "DurationDiscriminator", "WavLMDiscriminator", "ReferenceEncoder"],
        "findings": [
            "README に「本プロジェクトの核心的な考え方は anyvoiceai/MassTTS に由来」とあり、参考として vits・vits2_pytorch などを挙げている。冒頭では保守終了を告げ、Fish-Speech を推奨している。",
            "TextEncoder は <code>emb + tone_emb + language_emb + bert_emb + ja_bert_emb + en_bert_emb</code>。BERT はそれぞれ 1024 次元を <code>Conv1d</code> で hidden に射影。",
            "BERT は <code>chinese-roberta-wwm-ext-large</code> / <code>deberta-v2-large-japanese-char-wwm</code> / <code>deberta-v3-large</code>。<code>hidden_states[-3]</code> を使う点は MassTTS と同じ。",
            "<code>style_text</code> を渡すと、別の文の BERT 特徴の平均を <code>style_weight</code> で混ぜられる。",
            "SDP と DP の両方を持ち、推論時は <code>sdp_ratio</code> で 2 つの予測を線形に混ぜる。",
            "<code>use_transformer_flow</code> で TransformerCouplingBlock / ResidualCouplingBlock を切替。話者 ID がなければ ReferenceEncoder で参照音声から話者条件を作る。",
        ],
        "cmp": ["PyTorch（train_ms.py, DDP）", "音素 + 声調 + 言語 + BERT×3", "Transformer Coupling", "SDP + DP（sdp_ratio）+ Duration Disc", "HiFi-GAN（+ WavLM Disc）", "PyTorch / ONNX（export_onnx.py）/ WebUI"],
        "snippets": [
            snip("TextEncoder（BERT の加算）",
                 seg("Bert-VITS2", "models.py", "self.tone_emb = nn.Embedding(num_tones", "self.en_bert_proj = nn.Conv1d",
                     hl=("bert_proj = nn.Conv1d(1024",)),
                 seg("Bert-VITS2", "models.py", "def forward(self, x, x_lengths, tone, language, bert, ja_bert, en_bert, g=None):", "return x, m, logs, x_mask",
                     hl=("_bert_proj(", "+ bert_emb", "+ ja_bert_emb", "+ en_bert_emb", "self.tone_emb(tone)", "self.language_emb(language)"))),
            snip("BERT 特徴 → 音素長（text/chinese_bert.py）",
                 seg("Bert-VITS2", "text/chinese_bert.py", "with torch.no_grad():", "return phone_level_feature.T",
                     hl=('hidden_states"][-3:-2]', "repeat(word2phone[i], 1)", "style_weight"))),
            snip("Flow の切替と sdp_ratio",
                 seg("Bert-VITS2", "models.py", "if use_transformer_flow:", "self.ref_enc = ReferenceEncoder",
                     hl=("TransformerCouplingBlock(", "ResidualCouplingBlock(", "ReferenceEncoder(")),
                 seg("Bert-VITS2", "models.py", "logw = self.sdp(x, x_mask, g=g, reverse=True", "+ self.dp(x, x_mask, g=g) * (1 - sdp_ratio)",
                     after="def infer(", hl=("sdp_ratio",))),
        ],
    },
    {
        "id": "sbv2", "name": "Style-Bert-VITS2", "task": "TTS", "fam": "ff", "grp": "vits2", "row": 0, "col": 2,
        "paper": False, "paperTxt": "なし (Bert-VITS2 派生)", "nodeSub": "論文なし · 派生",
        "relatedPapers": [["vits2", "バックボーン"], ["hifigan", "Decoder (HiFi-GAN)"], ["jchar_tts", "比較: VITS と日本語で"], ["wavlm", "部品: 識別器 (JP-Extra)"]],
        "repos": [["Style-Bert-VITS2", ""]],
        "lineage": "日本語特化・スタイルベクトルによる感情制御・WebUI / ONNX 対応",
        "parents": [["bert", "スタイル + 日本語", "solid"]],
        "desc": "Bert-VITS2 を日本語向けに調整し、<b>スタイルベクトル</b>で感情や話し方を制御できるようにした派生。スタイルベクトルの実体は<b>話者認識モデルの 256 次元埋め込み</b>で、音声ごとに抽出してスタイル単位で平均する。推論時は「全体平均からの差分 × 強さ」で感情の度合いを調整する。",
        "comps": ["Bert-VITS2 JP-Extra", "style_proj (Linear 256→hidden)", "pyannote wespeaker-resnet34", "deberta-v2-large-japanese-char-wwm", "ONNX 変換", "FastAPI / エディタ"],
        "findings": [
            "README: 構造は Bert-VITS2 を少し改造しただけで、事前学習モデルは Bert-VITS2 v2.1 と JP-Extra（Fish Audio 作）の重みから不要部分を削ったもの。",
            "JP-Extra 版（<code>models_jp_extra.py</code>）の TextEncoder は日本語 BERT 1 本と <code>style_emb</code> だけを加算する。zh / en の BERT 射影は持たない。",
            "スタイルベクトルは <code>pyannote/wespeaker-voxceleb-resnet34-LM</code> の埋め込み（<code>style_gen.py</code>）。全音声の平均が Neutral（<code>default_style.py</code>）。",
            "推論時は <code>mean + (style_vec - mean) * weight</code>（<code>tts_model.py</code>）。weight を上げると感情が強く出る。",
            "<code>style_bert_vits2/</code> としてライブラリ化され、<code>convert_onnx.py</code> / <code>convert_bert_onnx.py</code> で ONNX 化、FastAPI サーバやエディタも同梱。",
        ],
        "cmp": ["PyTorch（train_ms_jp_extra.py）", "音素 + 声調 + 言語 + JP BERT + style(256)", "Transformer Coupling", "SDP + DP（JP-Extra は Duration Disc なし）", "HiFi-GAN（+ WavLM Disc）", "PyTorch / ONNX / FastAPI / pip"],
        "snippets": [
            snip("TextEncoder（style_proj）",
                 seg("Style-Bert-VITS2", "style_bert_vits2/models/models_jp_extra.py", "self.style_proj = nn.Linear(256, hidden_channels)", n=1, hl=("style_proj",)),
                 seg("Style-Bert-VITS2", "style_bert_vits2/models/models_jp_extra.py", "bert_emb = self.bert_proj(bert).transpose(1, 2)", "return x, m, logs, x_mask",
                     after="class TextEncoder", hl=("style_emb",))),
            snip("スタイルベクトルの抽出（style_gen.py）",
                 seg("Style-Bert-VITS2", "style_gen.py", "model = Model.from_pretrained", "return inference(wav_path)",
                     hl=("wespeaker-voxceleb-resnet34-LM", "Inference(model")),
                 seg("Style-Bert-VITS2", "default_style.py", "x = np.concatenate(embs, axis=0)", "np.save(output_dir", hl=("np.mean",))),
            snip("推論時のスタイル強度（tts_model.py）",
                 seg("Style-Bert-VITS2", "style_bert_vits2/tts_model.py", "def get_style_vector(self, style_id: int, weight: float = 1.0)", "return style_vec",
                     hl=("mean + (style_vec - mean) * weight",))),
        ],
    },
    {
        "id": "melo", "name": "MeloTTS", "task": "TTS", "fam": "ff", "grp": "vits2", "row": 1, "col": 2,
        "paper": False, "paperTxt": "なし (Bert-VITS2 ベース)", "nodeSub": "論文なし · 派生",
        "relatedPapers": [["vits2", "バックボーン"], ["hifigan", "Decoder (HiFi-GAN)"], ["openvoice", "同じ作者: 声の複製"], ["roberta_wwm", "部品: 中国語 BERT"], ["melo_clone", "応用: 追加学習"], ["deepfake26", "応用: 合成音声の検出"]],
        "repos": [["MeloTTS", "公式"]],
        "lineage": "Bert-VITS2 を 6 言語 + 英語アクセント別モデルにした多言語ライブラリ",
        "parents": [["bert", "多言語ライブラリ化", "solid"]],
        "desc": "MIT と MyShell.ai による多言語 TTS ライブラリ。モデルは Bert-VITS2 とほぼ同じ形で、BERT の入口を <b>1024 次元（中国語）と 768 次元（その他の言語）の 2 本</b>に整理し、英・中・日・韓・西・仏の<b>言語ごとに学習した重み</b>を配っている。CPU でも実時間で動くことを売りにしている。",
        "comps": ["Bert-VITS2 バックボーン", "bert_proj (1024) / ja_bert_proj (768)", "tone_emb / language_emb", "TransformerCouplingBlock", "SDP + DP（sdp_ratio 0.2）", "DurationDiscriminator（Conv）", "256 話者の埋め込み"],
        "findings": [
            "README の謝辞は coqui-ai/TTS、VITS、VITS2（daniilrobnikov 版）、Bert-VITS2 の 4 つ。",
            "TextEncoder は <code>emb + tone_emb + language_emb + bert_emb + ja_bert_emb</code>。Bert-VITS2 にあった英語用の <code>en_bert_proj</code> はない。",
            "中国語以外の BERT はすべて 768 次元で、名前は <code>ja_bert</code> のまま同じ入口に入れる（英語は <code>bert-base-uncased</code>、日本語は <code>tohoku-nlp/bert-base-japanese-v3</code> など）。使わない側にはゼロを入れる。<code>hidden_states[-3]</code> を使う点は Bert-VITS2 と同じ。",
            "公開されている日本語とスペイン語のモデルは、設定が <code>disable_bert: true</code>。BERT の入力は 2 本ともゼロになり、<b>BERT を使わずに</b>読む。英語・中国語・韓国語・フランス語のモデルは使う。",
            "中国語のモデルは中英混在に対応し、多言語 BERT（<code>bert-base-multilingual-uncased</code>、768 次元）を使う（<code>chinese_mix.py</code>）。",
            "継続長の識別器は、Bert-VITS2 の LSTM ではなく Conv1d 2 層。WavLM の識別器は使わない。",
            "<code>voice_conversion()</code> と、正規化付きの <code>ReferenceEncoder</code>（<code>norm_refenc</code>）、Flow とテキスト側に話者を入れない <code>use_vc</code> が加わっている。",
        ],
        "cmp": ["PyTorch（train.py, DDP）", "音素 + 声調 + 言語 + BERT（1024 / 768）", "Transformer Coupling ×4（3 層）", "SDP + DP（sdp_ratio）+ Duration Disc", "HiFi-GAN（44.1 kHz）", "PyTorch / pip / CLI / WebUI"],
        "snippets": [
            snip("TextEncoder（2 本の BERT）",
                 seg("MeloTTS", "melo/models.py", "self.bert_proj = nn.Conv1d(1024", n=2, hl=("ja_bert_proj",)),
                 seg("MeloTTS", "melo/models.py", "def forward(self, x, x_lengths, tone, language, bert, ja_bert, g=None):", "return x, m, logs, x_mask",
                     hl=("_proj(bert)", "_proj(ja_bert)", "+ bert_emb", "+ ja_bert_emb", "self.tone_emb(tone)", "self.language_emb(language)"))),
            snip("言語ごとの BERT の振り分け（utils.py）",
                 seg("MeloTTS", "melo/utils.py", 'if language_str == "ZH":', "raise NotImplementedError()",
                     hl=("torch.zeros", "ja_bert = bert"))),
            snip("DurationDiscriminator（Conv 版）",
                 seg("MeloTTS", "melo/models.py", "def forward_probability(self, x, x_mask, dur, g=None):", "return output_prob",
                     hl=("self.dur_proj(dur)", "self.pre_out_conv_1(", "torch.cat([x, dur]", "self.output_layer(x)"))),
            snip("推論 API（api.py）",
                 seg("MeloTTS", "melo/api.py", "def tts_to_file(", n=1, hl=("sdp_ratio",)),
                 seg("MeloTTS", "melo/api.py", "bert, ja_bert, phones, tones, lang_ids = utils.get_text_for_tts_infer(", ")[0][0, 0]",
                     hl=("get_text_for_tts_infer", "self.model.infer(", "sdp_ratio=", "length_scale="))),
        ],
    },
    {
        "id": "mbistft", "name": "MB-iSTFT-VITS", "task": "TTS", "fam": "conv", "grp": "vits", "row": 1, "col": 1,
        "paper": True, "paperTxt": "あり (ICASSP 2023)", "nodeSub": "ICASSP 2023",
        "paperId": "mb_istft_vits",
        "paperLink": ["Lightweight and High-Fidelity End-to-End Text-to-Speech with Multi-Band Generation and Inverse Short-Time Fourier Transform", "https://arxiv.org/abs/2210.15975"],
        "relatedPapers": [["vits", "ベースモデル"], ["istftnet", "前駆: iSTFT の Decoder"], ["multiband_melgan", "前駆: 帯域分割"], ["fly_tts", "比較: VITS との速度・品質"]],
        "repos": [["MB-iSTFT-VITS", "公式"]],
        "lineage": "VITS の Decoder を Multi-Band iSTFT に置換し軽量・高速化",
        "parents": [["vits", "Decoder → MB-iSTFT", "solid"]],
        "desc": "VITS の計算の大半を占める Decoder（HiFi-GAN）を軽くしたモデル。後段のアップサンプリングを、<b>4 つの周波数帯域それぞれの振幅・位相 → 逆 STFT → PQMF 合成</b>に置き換えた。論文では、VITS と同等の自然さで、Core i7 の CPU で実時間の 0.066 倍（VITS の 4.1 倍の速さ）と報告している。",
        "comps": ["VITS バックボーン", "Multiband_iSTFT_Generator", "TorchSTFT.inverse", "PQMF (4 バンド)", "subband_stft_loss", "DurationPredictor（SDP なし）"],
        "findings": [
            "SynthesizerTrn は設定フラグで Decoder を 3 種から選ぶ: Multi-band（MB）/ Multi-stream（MS）/ 帯域に分けない iSTFT。従来の HiFi-GAN は選べない。",
            "<code>ljs_mb_istft_vits.json</code>: <code>upsample_rates [4,4]</code>, <code>subbands 4</code>, <code>gen_istft_n_fft 16</code>, <code>hop 4</code>。4×4×4（hop）×4（サブバンド）= 256 倍で、VITS の <code>[8,8,2,2]</code> = 256 と同じ。",
            "学習では、正解の波形も PQMF で 4 帯域に分け、帯域ごとに 3 通りの STFT で比べる損失 <code>loss_subband</code> を足す（MB 版だけ）。",
            "継続長は <code>use_sdp: false</code> で、VITS の確率的な予測（SDP）ではなく決定的な DurationPredictor を使う。",
            "MS 版は PQMF の代わりに、学習できる合成フィルタ（<code>Multistream_iSTFT_Generator</code> の Conv1d）で 4 本を 1 本にまとめる。",
            "README から学習済みの重み 5 種（iSTFT / MB / MS と、小型の Mini 2 種）を入手できる。",
        ],
        "cmp": ["PyTorch（train_latest.py, DDP）", "音素埋め込み", "ResidualCoupling (WN) ×4", "DP + MAS（SDP なし）", "MB-iSTFT + PQMF", "PyTorch のみ"],
        "snippets": [
            snip("Multiband_iSTFT_Generator.forward",
                 seg("MB-iSTFT-VITS", "models.py", "stft = TorchSTFT(", "return y_g_hat, y_mb_hat",
                     after="class Multiband_iSTFT_Generator",
                     hl=("self.subband_conv_post(x)", "spec = torch.exp", "phase = math.pi", "stft.inverse(", "pqmf.synthesis("))),
            snip("Decoder の切替",
                 seg("MB-iSTFT-VITS", "models.py", "if mb_istft_vits == True:", "print('Decoder Error in json file')",
                     hl=("Multiband_iSTFT_Generator(", "Multistream_iSTFT_Generator(", "self.dec = iSTFT_Generator("))),
            snip("帯域ごとの STFT 損失（train_latest.py）",
                 seg("MB-iSTFT-VITS", "train_latest.py", "if hps.model.mb_istft_vits == True:", "loss_gen_all =",
                     hl=("pqmf.analysis(y)", "subband_stft_loss("))),
            snip("設定（configs/ljs_mb_istft_vits.json）",
                 seg("MB-iSTFT-VITS", "configs/ljs_mb_istft_vits.json", '"model": {', '"use_sdp"',
                     hl=('"mb_istft_vits": true', '"subbands"', '"gen_istft', '"upsample_rates"', '"use_sdp"'))),
        ],
    },
    {
        "id": "piper", "name": "Piper", "task": "TTS", "fam": "conv", "grp": "vits", "row": 0, "col": 1,
        "paper": False, "paperTxt": "なし (VITS ベース)", "nodeSub": "論文なし · VITS ベース",
        "relatedPapers": [["vits", "ベースモデル"], ["hifigan", "Decoder (HiFi-GAN)"], ["piper_fa", "応用: ペルシャ語の読み改善"], ["blind_spots", "応用: 計算の削り方"]],
        "repos": [["piper_rhasspy", "アーカイブ済"], ["piper1-gpl", "後継"]],
        "lineage": "PyTorch Lightning 学習 + ONNX 超高速ローカル推論",
        "parents": [["vits", "Lightning + ONNX", "solid"]],
        "desc": "VITS を <b>PyTorch Lightning</b> で学習し、Generator だけを <b>ONNX</b> に書き出して onnxruntime（C++ / Python）で動かすローカル TTS。音素化は <b>espeak-ng</b>。開発は rhasspy/piper から OHF-Voice/piper1-gpl に移り、後継は espeak-ng を組み込んだため GPL になった。",
        "comps": ["VITS (piper_train/vits)", "VitsModel (LightningModule)", "piper_phonemize / espeak-ng", "ONNX opset 15", "onnxruntime"],
        "findings": [
            "rhasspy/piper の README は 1 行目で「Development has moved: OHF-Voice/piper1-gpl」。LICENSE は MIT。",
            "学習は <code>piper_train/vits/lightning.py</code> の <code>VitsModel</code>。旧版は <code>optimizer_idx</code> で Generator / Discriminator を交互に更新（Lightning 1.x の自動最適化）。",
            "ONNX 書き出しは <code>model_g.forward</code> を <code>infer_forward</code> に差し替え、入力を <code>input, input_lengths, scales=[noise, length, noise_w], sid</code> にまとめる（opset 15）。",
            "piper1-gpl は GPL-3.0-or-later。espeak-ng を C 拡張（<code>espeakbridge.c</code>）として組み込み、学習は manual optimization（<code>automatic_optimization=False</code>）に変わった。",
            "piper1-gpl の日本語は espeak-ng ではなく OpenJTalk のフルコンテキストラベル → IPA + アクセント記号（↑ ↓ #）に変換する（<code>phonemize_japanese.py</code>）。中国語（g2pW）、ヘブライ語、タイ語なども個別の音素化器を持つ。",
        ],
        "cmp": ["PyTorch Lightning", "espeak-ng 音素（日本語は OpenJTalk: piper1-gpl）", "ResidualCoupling", "SDP / DP + MAS", "HiFi-GAN", "ONNX + onnxruntime（C++ / Python）"],
        "snippets": [
            snip("Lightning の学習ステップ（旧 rhasspy/piper）",
                 seg("piper_rhasspy", "src/python/piper_train/vits/lightning.py", "def training_step(self, batch: Batch, batch_idx: int, optimizer_idx: int):", "return self.training_step_d(batch)",
                     hl=("optimizer_idx == 0", "optimizer_idx == 1"))),
            snip("ONNX 書き出し（export_onnx.py）",
                 seg("piper_rhasspy", "src/python/piper_train/export_onnx.py", "def infer_forward(text, text_lengths, scales, sid=None):", "model_g.forward = infer_forward",
                     hl=("scales[0]", "scales[1]", "scales[2]", "model_g.forward = infer_forward")),
                 seg("piper_rhasspy", "src/python/piper_train/export_onnx.py", "scales = torch.FloatTensor([0.667, 1.0, 0.8])", 'output_names=["output"]',
                     hl=("torch.onnx.export(", "input_names"))),
            snip("後継 piper1-gpl: manual optimization",
                 seg("piper1-gpl", "src/piper_tts/train/vits/lightning.py", "def training_step(self, batch: Batch, batch_idx: int):", "opt_d.step()",
                     hl=("self.optimizers()", "manual_backward(loss_g)", "manual_backward(loss_d)"))),
            snip("後継 piper1-gpl: 日本語音素化の方針",
                 seg("piper1-gpl", "src/piper_tts/phonemize_japanese.py", '"""Japanese phonemization', "``?``  end of an interrogative sentence",
                     hl=("OpenJTalk", "↑", "↓", "``#``"))),
        ],
    },
    {
        "id": "piperplus", "name": "PiperPlus", "task": "TTS", "fam": "conv", "grp": "vits", "row": 1, "col": 2,
        "paper": False, "paperTxt": "なし (Piper 派生)", "nodeSub": "論文なし · Piper 派生",
        "relatedPapers": [["vits", "ベースモデル"], ["mb_istft_vits", "Decoder (MB-iSTFT)"], ["campp", "部品: 話者エンコーダ"], ["ecapa_tdnn", "部品: 話者エンコーダ (旧版)"], ["wavlm", "部品: 識別器"]],
        "repos": [["piper-plus", ""]],
        "lineage": "MIT 互換フォーク。MB-iSTFT 統合・独自 G2P で日本語 / 多言語強化",
        "parents": [["piper", "MIT 互換フォーク", "solid"], ["mbistft", "MB-iSTFT 統合", "idea"]],
        "desc": "rhasspy/piper を MIT ライセンスのままフォークし、大きく拡張したプロジェクト。Decoder を <b>MB-iSTFT + PQMF</b> に統一し、iSTFT を <code>conv_transpose1d</code> で書き直して ONNX に載せた。<b>OpenJTalk のアクセント情報（A1/A2/A3）</b>を継続長予測に入れ、<b>CAM++ 話者埋め込み</b>と言語埋め込みで多話者・多言語に対応する。",
        "comps": ["MBiSTFTGenerator (FiLM 条件付け)", "OnnxISTFT (conv_transpose1d)", "prosody_proj (A1/A2/A3)", "CAM++ 192 次元 → spk_proj", "emb_lang", "WavLM Discriminator", "EMA / bf16"],
        "findings": [
            "LICENSE は MIT（Copyright 2022 Michael Hansen / 2025 ayutaz）。README は「唯一の MIT ライセンス Piper フォーク」と説明。",
            "<code>SynthesizerTrn</code> の Decoder は <code>MBiSTFTGenerator</code> 固定。話者条件は入力段と各アップサンプル段に FiLM（scale + shift）で入れる。",
            "iSTFT は <code>OnnxISTFT</code>: 振幅・位相を実部・虚部にして、逆 DFT 基底を重みにした <code>conv_transpose1d</code> 1 回で波形に戻す。ONNX にない STFT 演算を避けるための実装。",
            "韻律: OpenJTalk の A1/A2/A3 を <code>prosody_proj</code>（Linear 3→16）で射影し、Duration Predictor の入力に連結。既定では日本語（lid=0）だけ有効。",
            "話者は CAM++ の 192 次元埋め込みを <code>spk_proj</code> で射影（<code>sid</code> は ONNX 互換のため受け取るだけ）。言語埋め込み <code>emb_lang</code> を加算する。",
            "README: 8 言語の G2P、WavLM Discriminator、EMA、bf16 学習、Python / Rust / C# / Go / WASM / C++ の 6 ランタイム。",
        ],
        "cmp": ["PyTorch Lightning（bf16, EMA, DDP）", "独自 G2P（OpenJTalk ほか 8 言語）+ 韻律 A1-A3 + 言語", "ResidualCoupling", "SDP / DP + 韻律特徴", "MB-iSTFT（FiLM）+ OnnxISTFT", "ONNX、6 ランタイム、WASM"],
        "snippets": [
            snip("Decoder と韻律射影（models.py）",
                 seg("piper-plus", "src/python/piper_train/vits/models.py", "self.dec = MBiSTFTGenerator(", "self.dp = DurationPredictor(",
                     after="class SynthesizerTrn", hl=("MBiSTFTGenerator(", "self.prosody_proj = nn.Linear(3, prosody_dim)", "dp_in_channels = hidden_channels + prosody_dim"))),
            snip("MBiSTFTGenerator.forward（mb_istft.py）",
                 seg("piper-plus", "src/python/piper_train/vits/mb_istft.py", "x = self.conv_pre(x)", ")  # [B, subbands, T_sub_raw]",
                     after="class MBiSTFTGenerator", hl=("_apply_film", "mag = torch.exp", "phase = torch.sin", "self.istft(mag, phase)"))),
            snip("OnnxISTFT（stft_onnx.py）",
                 seg("piper-plus", "src/python/piper_train/vits/stft_onnx.py", "real = magnitude * torch.cos(phase)", "return waveform",
                     hl=("torch.cat([real, imag]", "F.conv_transpose1d("))),
            snip("話者・言語の条件付け",
                 seg("piper-plus", "src/python/piper_train/vits/models.py", "g = self._get_speaker_condition(speaker_embeddings)", "return g",
                     hl=("_get_speaker_condition", "self.emb_lang(", "g + lang_emb"))),
        ],
    },
    {
        "id": "sanotts", "name": "sanoTTS", "task": "TTS", "fam": "conv", "grp": "vits", "row": 0, "col": 2,
        "paper": True, "paperTxt": "arXiv 2026 (2608.21378)", "nodeSub": "arXiv 2026 · 蒸留 294K–1.8M",
        "paperId": "sanotts",
        "relatedPapers": [["sanotts", "原論文 (arXiv:2608.21378)"], ["vits", "教師の原点 (VITS)"], ["hifigan", "Decoder 基盤 (Piper-Lite)"], ["istftnet", "FSD-iSTFT 系統"]],
        "repos": [["sanoTTS", ""]],
        "lineage": "Piper/VITS 教師から 3 つの超軽量決定論的生徒へ蒸留。ESP32-S3 でリアルタイム動作",
        "parents": [["piper", "VAE → 3 生徒蒸留", "solid"]],
        "desc": "<b>Piper/VITS 教師</b>の条件付き VAE から、<b>Duration / Acoustic (Latent) / Decoder</b> の 3 つの決定論的 Conv 生徒へ蒸留する超軽量 TTS ファミリ（294K〜2.27M パラメータ）。組込み向け 567K 版（40ch 潜在 c-line + FSD-iSTFT）は NPU なしの ESP32-S3 上で RTF 0.22〜0.38 でリアルタイム動作し、品質向け 1.45M 版（<code>amy-en-1p46m</code>, 192ch z-line + Piper-Lite）は SCOREQ 4.13 / UTMOS 4.10 を達成する。",
        "comps": ["DurationStudent (k=5 Conv)", "ContextualLatentStudent (Token+Frame Conv)", "DecoderStudent (Piper-Lite / FSD-iSTFT)", "FsdConvNeXtBlock + rank-12 FiLM", "FactorizedSpectralHead", "MPD + MRSD", "C99 / Xtensa SIMD / WASM"],
        "findings": [
            "ライセンスは <b>GPL-3.0</b>（論文 arXiv:2608.21378 は CC BY 4.0）。",
            "教師の Flow・確率的継続長・巨大 HiFi-GAN をすべて捨て、<b>明示的な潜在インターフェース</b>（192ch z-line または 40ch c-line）を境に Duration / Acoustic / Decoder の 3 生徒へ段階的に蒸留したのち結合微調整する。",
            "品質向け <code>amy-en-1p46m</code>（1,454,284 params）は Duration 136K + Acoustic 318K + Piper-Lite Decoder 1.00M（8×8×4 の 3 段アップサンプル + 3 枝 <code>PiperResidualBank</code>）。",
            "マイコン向け 567K 版はフレームレートの <code>FsdConvNeXtBlock</code>（depthwise k=7 + rank-12 FiLM）+ <code>FactorizedSpectralHead</code> + iSTFT で、転置畳み込みを完全に排除。",
            "論文では統制容量実験により「出力表現ではなくデコーダ容量が音質階層の主因」と特定し、さらに狭い評価セットによる過大評価や、集約指標が歯擦音破綻を見逃す問題も報告している。",
        ],
        "cmp": ["PyTorch (4 段階蒸留 + 結合微調整)", "espeak-ng IPA 音素（WASM / ローカル）", "なし（決定論的 Conv 生徒）", "DurationStudent (Huber + 総長保存)", "Piper-Lite (HiFi-GAN 軽量版) / FSD-iSTFT", "ESP32-S3 (int8), WASM, Pure NumPy, Android"],
        "snippets": [
            snip("DurationStudent.forward（train_roota_piper_duration_student.py）",
                 seg("sanoTTS", "tools/train_roota_piper_duration_student.py", "def forward(self, ids: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:", "return log_duration * mask.to(dtype=log_duration.dtype)",
                     hl=("self.embedding(ids)", "self.input_proj(", "for block in self.blocks:", "self.output(x)"))),
            snip("ContextualLatentStudent.forward（train_roota_piper_latent_student.py）",
                 seg("sanoTTS", "tools/train_roota_piper_latent_student.py", "token_x = self.embedding(ids).transpose(0, 1).unsqueeze(0)", "return self.output(x).squeeze(0).transpose(0, 1)",
                     hl=("self.token_blocks", "torch.repeat_interleave(", "self.frame_blocks", "self.output(x)"))),
            snip("FsdConvNeXtBlock + FiLM（src/saanotts/models/fsd.py）",
                 seg("sanoTTS", "src/saanotts/models/fsd.py", "def forward(self, x: torch.Tensor, conditioning: torch.Tensor | None = None) -> torch.Tensor:", "return x + self.scale * residual",
                     hl=("self.depthwise(x)", "self.film_out(self.film_reduce(conditioning))", "F.gelu(residual)", "self.scale * residual"))),
            snip("PiperResidualBank（train_roota_piper_decoder_student.py）",
                 seg("sanoTTS", "tools/train_roota_piper_decoder_student.py", "def forward(self, x: torch.Tensor) -> torch.Tensor:", "return branch_sum / float(self.scale_divisor)",
                     after="class PiperResidualBank", hl=("for block in self.blocks:", "branch_sum / float(self.scale_divisor)"))),
        ],
    },
    {
        "id": "sanotts_jp", "name": "sanoTTS-jp", "task": "TTS", "fam": "conv", "grp": "vits", "row": 0.5, "col": 3,
        "paper": False, "paperTxt": "なし (sanoTTS 論文の日本語再実装)", "nodeSub": "論文なし · 559K 日本語再実装",
        "relatedPapers": [["sanotts", "蒸留レシピの原論文 (arXiv:2608.21378)"], ["mb_istft_vits", "教師 PiperPlus の Decoder"], ["vits", "VITS 系統の原点"]],
        "repos": [["sanoTTS-jp", ""]],
        "lineage": "MIT クリーンルーム再実装。PiperPlus を教師に 559K パラメータで漢字かな混じり文を ESP32-S3 上で合成",
        "parents": [["sanotts", "日本語 MIT 再実装", "solid"], ["piperplus", "教師モデルとして蒸留", "idea"]],
        "desc": "<code>arXiv:2608.21378</code> の蒸留レシピを GPL コードを参照せず <b>MIT で独立再実装</b>し、<b>PiperPlus（MB-iSTFT-VITS2）</b>を教師として日本語 57 音素（アクセント記号・無声化含む）に適用したプロジェクト。<b>559,008 パラメータ</b>（Duration 33K / Acoustic 195K / FSD-iSTFT Decoder 331K, int8 654 KB）+ 端末内 <b>13.7 MB 漢字辞書</b>（または 877 B かなテーブル）と依存ゼロ C99 コアで、M5Stack CoreS3（ESP32-S3）上で漢字かな交じり文から 22.05 kHz 音声をリアルタイム合成する（定常 xRT 0.473）。",
        "comps": ["Erho (学習専用 192→64→40)", "Duration Dα (33K)", "Acoustic Aβ (195K, c-line 40ch)", "Decoder Gγ (331K, ConvNeXt1d + rank-12 FiLM + iSTFT)", "FirstDifferenceDiscriminator (3 スケール一次差分)", "端末内漢字辞書 13.7 MB / 877 B かな G2P", "依存ゼロ C99 + Xtensa PIE SIMD / WASM"],
        "findings": [
            "コードは <b>MIT ライセンス</b>（公式 <code>Ampixa/sanoTTS</code> の GPL コードを参照しないクリーンルーム再実装）。配布モデル重みは独自ライセンス（<code>LicenseRef-sanoTTS-jp-Model-1.0</code>）。",
            "論文 Table I（英語 V=157 で 567,008 params）の層構成を完全再現し、日本語音素閉包 V=57 に絞ってちょうど <b>559,008 params</b>（delta 0）とした。",
            "学習は Stage 1 (Duration) → Stage 2 (Acoustic + Eρ) → Stage 3 (Decoder + Eρ + FirstDifferenceDiscriminator) → Stage 4 (Predicted-code mixing 結合蒸留) の 4 段階。",
            "識別器には波形の一次差分 <code>Δy[t] = y[t] - y[t-1]</code> を 3 スケールで見る <code>FirstDifferenceDiscriminator</code> を採用し、高周波・摩擦音の品質を保つ。",
            "日本語固有の G2P 課題に対し、かな中間表現（<code>[</code> 上昇 / <code>]</code> 下降核 / <code>#</code> 句境界 / <code>°</code> 無声化）を共通形式とし、877 B テーブル（かな経路）と 438,750 語・13.7 MB mmap 辞書（漢字経路）の両方で PCM bit 一致を達成。",
        ],
        "cmp": ["PyTorch (4 段階蒸留 + Stage 4 結合 GAN)", "日本語 57 音素 + アクセント ([ ] # °) / 端末内辞書", "なし（決定論的 Conv 生徒 + 40ch c-line）", "Duration Dα (Huber + 自己整合総長保存)", "FSD ConvNeXt1d (rank-12 FiLM) + 低ランクヘッド + iSTFT", "依存ゼロ C99 (ESP32-S3 PIE, Arduino, WASM)"],
        "snippets": [
            snip("Duration / Acoustic / Erho（_param_reference.py）",
                 seg("sanoTTS-jp", "src/saanotts_jp/_param_reference.py", "class Erho(nn.Module):", "return s.out(h)",
                     hl=("class Erho", "class Duration", "class Acoustic", "torch.repeat_interleave("))),
            snip("FSD Decoder + iSTFT（_param_reference.py）",
                 seg("sanoTTS-jp", "src/saanotts_jp/_param_reference.py", "class Decoder(nn.Module):", "center=True, length=T * 256)",
                     hl=("s.cup[i](s.cdown[i](c))", "s.hout(F.gelu(s.hdown(h)))", "torch.istft("))),
            snip("FirstDifferenceDiscriminator（discriminator.py）",
                 seg("sanoTTS-jp", "src/saanotts_jp/discriminator.py", "class FirstDifferenceDiscriminator(nn.Module):", "return outs, feats",
                     hl=("torch.diff(wav, dim=-1)", "self.pool(h)", "self.forward_scales(wav)"))),
            snip("Stage 4 結合蒸留 & Predicted-code mixing（train_student.py）",
                 seg("sanoTTS-jp", "scripts/train_student.py", "def _gan_step(ctx, gen_params, disc, opt_g, opt_d, y_hat, y, c_pair=None):", "return loss, log, loss_d",
                     hl=("joint_loss(", "discriminator_loss(", "clip_grad_norm_("))),
        ],
    },
]


def _paper_category(role: str) -> str:
    if role.startswith(("本流", "派生")):
        return "core"
    if role.startswith(("前駆", "土台")):
        return "prev"
    if role.startswith("部品"):
        return "comp"
    if role.startswith(("比較", "応用")):
        return "apply"
    return "other"


def _strip_tags(s: str) -> str:
    return " ".join(html_mod.unescape(re.sub(r"<[^>]+>", " ", s)).split())


def _extract_paper_meta(rel_html: str) -> tuple[str, str]:
    """和訳 HTML から著者文字列と日本語概要（abstract）を抜き出す。"""
    p = DOCS / rel_html
    if not p.exists():
        return "", ""
    txt = p.read_text(encoding="utf-8")
    auth = ""
    m = re.search(r'(?s)<(?:p|div)\b[^>]*class="authors"[^>]*>(.*?)</(?:p|div)>', txt)
    if m:
        auth = _strip_tags(m.group(1))
    else:
        hm = re.search(r'(?s)<header\b[^>]*class="paper-header"[^>]*>(.*?)</header>', txt)
        if hm:
            for pm in re.finditer(r'(?s)<p\b([^>]*)>(.*?)</p>', hm.group(1)):
                if "paper-en-title" not in pm.group(1):
                    cand = _strip_tags(pm.group(2))
                    if cand:
                        auth = cand
                        break
    abstract = ""
    am = re.search(r'(?s)<(?:div|section)\b[^>]*class="abstract-box"[^>]*>(.*?)</(?:div|section)>', txt)
    if am:
        body = re.sub(r"(?s)<h2[^>]*>.*?</h2>", "", am.group(1))
        abstract = _strip_tags(body)
    return auth, abstract


# CC ライセンスで和訳再配布が可能な論文（その他は arXiv 原文リンクのみ）
PAPER_LICENSES = {
    "fish_speech": ("CC BY 4.0", "https://creativecommons.org/licenses/by/4.0/"),
    "limmits24": ("CC BY 4.0", "https://creativecommons.org/licenses/by/4.0/"),
    "deepfake26": ("CC BY 4.0", "https://creativecommons.org/licenses/by/4.0/"),
    "sanotts": ("CC BY 4.0", "https://creativecommons.org/licenses/by/4.0/"),
    "openvoice": ("CC BY-NC-SA 4.0", "https://creativecommons.org/licenses/by-nc-sa/4.0/"),
    "jchar_tts": ("CC BY-NC-SA 4.0", "https://creativecommons.org/licenses/by-nc-sa/4.0/"),
    "melo_clone": ("CC BY-NC-SA 4.0", "https://creativecommons.org/licenses/by-nc-sa/4.0/"),
}


PRIVATE_PAPERS_BASE = "https://github.com/nnn112358/VITS-TTS-papers/blob/main"


def _private_md_url(rel_html: str | None) -> str | None:
    if not rel_html:
        return None
    return f"{PRIVATE_PAPERS_BASE}/{rel_html[:-5]}.md"


def build_papers_page(papers: dict[str, dict]) -> None:
    if not PAPERS_TEMPLATE.exists():
        return
    items = []
    for idx, p in enumerate(papers.values()):
        has_html = bool(p.get("html"))
        auth, abstract = _extract_paper_meta(p["html"]) if has_html else ("", "")
        ym = re.search(r"(20\d\d)", p.get("venue", ""))
        am = re.search(r"(\d{4}\.\d+)", p.get("arxiv", ""))
        lic_name, lic_url = PAPER_LICENSES.get(p["id"], ("arXiv", "https://arxiv.org/licenses/nonexclusive-distrib/1.0/"))
        items.append({
            **p,
            "idx": idx,
            "cat": _paper_category(p.get("role", "")),
            "year": int(ym.group(1)) if ym else 0,
            "arxivId": am.group(1) if am else "",
            "authors": auth,
            "abstract": abstract,
            "license": lic_name,
            "licenseUrl": lic_url,
        })
    models_brief = [{"id": m["id"], "name": m["name"], "fam": m["fam"]} for m in MODELS]
    payload = json.dumps({"papers": items, "models": models_brief}, ensure_ascii=False).replace("</", "<\\/")
    tpl = PAPERS_TEMPLATE.read_text(encoding="utf-8")
    PAPERS_OUT.write_text(tpl.replace("/*__DATA__*/null", payload), encoding="utf-8")
    n_ja = sum(1 for x in items if x.get("html"))
    print(f"wrote {PAPERS_OUT}  ({len(items)} papers, {n_ja} with local ja HTML)")


def main() -> None:
    DOCS.mkdir(exist_ok=True)
    used = sorted({r[0] for m in MODELS for r in m["repos"]} | {s["dir"] for m in MODELS for sn in m["snippets"] for s in sn["segs"]})
    papers = {}
    for k, v in PAPERS.items():
        item = dict(v)
        orig_html = item.get("html")
        item["privateMd"] = _private_md_url(orig_html)
        if orig_html and not (DOCS / orig_html).exists():
            item["html"] = None
        lic_name, lic_url = PAPER_LICENSES.get(k, ("arXiv", "https://arxiv.org/licenses/nonexclusive-distrib/1.0/"))
        item["license"] = lic_name
        item["licenseUrl"] = lic_url
        papers[k] = item
    data = {"repos": {d: repo_info(d) for d in used}, "models": MODELS, "papers": papers}
    for m in MODELS:
        m["page"] = p if (p := PAGES.get(m["id"])) and (DOCS / p).exists() else None
    html = TEMPLATE.read_text(encoding="utf-8")
    payload = json.dumps(data, ensure_ascii=False).replace("</", "<\\/")
    OUT.write_text(html.replace("/*__DATA__*/null", payload), encoding="utf-8")
    n = sum(len(m["snippets"]) for m in MODELS)
    lines = sum(len(s["lines"]) for m in MODELS for sn in m["snippets"] for s in sn["segs"])
    print(f"wrote {OUT}  ({len(MODELS)} models, {n} snippets, {lines} code lines)")
    build_papers_page(papers)


if __name__ == "__main__":
    main()
