"""tts_investigate の和訳論文を papers/ にコピーし、共通デザイン（paper.css / paper.js）に合わせる。

使い方: uv run --no-project python tools/import_papers.py
元のファイルは変更しない。図は本文の図番号の位置に入れる。
"""
import html
import re
import shutil
from pathlib import Path

SRC = Path("/home/nnn/Desktop/tts_investigate/papers")
OUT = Path(__file__).resolve().parents[1] / "docs" / "papers"
# id: (フォルダ名, 原題, 図の画像（図 1 から順に）)
PAPERS = {
    "mb_istft_vits": ("mb_istft_vits_2210.15975", "Lightweight and High-Fidelity End-to-End Text-to-Speech with Multi-Band Generation and Inverse Short-Time Fourier Transform", ["2_Figure_0"]),
    "istftnet": ("istftnet_2203.02395", "iSTFTNet: Fast and Lightweight Mel-Spectrogram Vocoder Incorporating Inverse Short-Time Fourier Transform", ["0_Figure_10", "1_Figure_8", "2_Figure_0", "5_Figure_3"]),
    "multiband_melgan": ("multiband_melgan_2005.05106", "Multi-band MelGAN: Faster Waveform Generation for High-Quality Text-to-Speech", ["1_Figure_3"]),
    "fastpitch": ("fastpitch_2006.06873", "FastPitch: Parallel Text-to-speech with Pitch Prediction", ["0_Figure_14", "1_Figure_8", "1_Figure_12", "3_Figure_0", "3_Figure_9"]),
    "one_tts_align": ("one_tts_align_2108.10447", "One TTS Alignment To Rule Them All", ["1_Figure_0", "2_Figure_11", "3_Figure_0", "3_Figure_3", "3_Figure_13"]),
    "openvoice": ("openvoice_2312.01479", "OpenVoice: Versatile Instant Voice Cloning", ["1_Figure_0"]),
    "ecapa_tdnn": ("ecapa_tdnn_2005.07143", "ECAPA-TDNN: Emphasized Channel Attention, Propagation and Aggregation in TDNN Based Speaker Verification", ["2_Figure_0", "2_Figure_8"]),
    "fly_tts": ("fly_tts_2407.00753", "FLY-TTS: Fast, Lightweight and High-Quality End-to-End Text-to-Speech Synthesis", ["2_Figure_0"]),
    "limmits24": ("limmits2024_vits2_2406.17801", "A multi-speaker multi-lingual voice cloning system based on VITS2 for LIMMITS 2024 challenge", ["1_Figure_0"]),
    "jchar_tts": ("JCharTTS_2505.17320", "Comparative Evaluation of Expressive Japanese Character Text-to-Speech with VITS and Style-BERT-VITS2", ["2_Figure_0"]),
    "wenetspeech4tts": ("wenetspeech4tts_2406.05763", "WenetSpeech4TTS: A 12,800-hour Mandarin TTS Corpus for Large Speech Generation Model Benchmark", ["1_Figure_6", "1_Figure_13", "1_Figure_17", "2_Figure_7", "2_Figure_14"]),
}
HEAD = re.search(r"(?s)^.*?(?=<title>)", (OUT / "vits2_2307.16430/vits2_2307.16430.ja.html").read_text("utf-8"))[0]
MATHJAX = re.search(r"(?s)<script>\s*window\.MathJax.*?</head>", (OUT / "vits2_2307.16430/vits2_2307.16430.ja.html").read_text("utf-8"))[0]
strip = lambda s: " ".join(html.unescape(re.sub(r"<[^>]+>", " ", s)).split())


def tex(body: str) -> str:
    """$ の付いていない TeX に、MathJax が読む記号を付ける。すでに HTML やふつうの文字で書かれた式はそのまま"""
    def rep(m):
        tag, cls, t = m[1], m[2], m[3].strip()
        if "$" in t or "<" in t or not re.search(r"\\[a-zA-Z|,;{}]|[_^]|^[A-Za-z]$", t):
            return m[0]
        d = cls != "math"
        return f'<{tag} class="{cls}">{"$$" if d else "$"}{t}{"$$" if d else "$"}</{tag}>'
    return re.sub(r'(?s)<(span|div|p)\b[^>]*class="(math|math-block)"[^>]*>(.*?)</\1>', rep, body)


def convert(pid: str, name: str, en: str, figs: list[str]) -> None:
    md = next(p for p in (SRC / "md" / name, SRC / "edge/md" / name) if p.is_dir())
    dst = OUT / name
    dst.mkdir(exist_ok=True)
    for f in [*md.glob("*.jpeg"), md / f"{name}.md", md / f"{name}_meta.json"]:
        shutil.copy2(f, dst / f.name)
    body = re.search(r"(?s)<body[^>]*>(.*)</body>", (SRC / "ja_full_html" / f"{name}.html").read_text("utf-8"))[1]
    body = re.sub(r'(?s)<div class="figfix-gallery">.*?</div>', "", body)  # 末尾にまとめてあった図は、本文の位置へ移す
    body = re.sub(r'<img class="paper-figure"[^>]*>', "", body)
    body = re.sub(r'(?s)<div class="fig-placeholder">.*?</div>', "", body)
    body = re.sub(r"<p>\s*[\[［](?:図|Figure|Fig\.)\s*\d[^<]*[\]］]\s*</p>", "", body)
    if '<div class="container">' in body:
        body = body.replace('<div class="container">', "", 1)
        body = re.sub(r"(?s)</div>\s*$", "", body.rstrip())
    h1 = re.search(r"(?s)<h1[^>]*>(.*?)</h1>", body)
    ja = strip(re.sub(r"(?s)<(span|small)\b.*?</\1>", "", h1[1]))
    body = body[:h1.start()] + "@@HEAD@@" + body[h1.end():]
    body = re.sub(r'(?s)(@@HEAD@@)\s*<p style="[^"]*">\([^<]*\)</p>', r"\1", body)
    # 著者と所属は、最初の見出し・概要の手前まで
    i = body.index("@@HEAD@@") + 8
    j = re.compile(r'<h2|<div class="abstract').search(body, i).start()
    who, rest = body[i:j], body[j:]
    who = re.sub(r'class="(affiliations?|email)"', 'class="affil"', who)
    who = who.replace('class="author"', 'class="authors"')
    rest = re.sub(r'(?s)<h2>(概要[^<]*)</h2>\s*<div class="abstract(?:-box)?">', r'<div class="abstract-box"><h2>\1</h2>', rest)
    rest = re.sub(r'class="abstract(?:-block)?"', 'class="abstract-box"', rest)
    rest = re.sub(r'(?s)<(h[34])[^>]*>(概要[^<]*)</\1>|<div class="abstract-title">(概要[^<]*)</div>', lambda m: f"<h2>{m[2] or m[3]}</h2>", rest, count=1)
    # 図: 図番号の付いた説明文を見つけ、画像と 1 つの figure にまとめる
    for n, img in enumerate(figs, 1):
        pic = f'<img src="_page_{img}.jpeg" alt="図 {n}">'
        pat = re.compile(rf'(?s)<(p|figcaption)(?: class="(?:fig|figure)-caption")?>\s*((?:<[a-z]+>)*\s*(?:図|Figure|Fig\.)\s*{n}(?!\d).*?)</\1>')
        hits = [m for m in pat.finditer(rest) if m[1] == "figcaption" or "-caption" in m[0][:40]]
        if hits:
            m = hits[0]
            rest = rest[:m.start()] + (pic + m[0] if m[1] == "figcaption" else f"<figure>{pic}<figcaption>{m[2].strip()}</figcaption></figure>") + rest[m.end():]
        elif pid == "one_tts_align" and n == 1:  # 和訳に図 1 の説明がない
            k = [m.start() for m in re.finditer("<h2", rest)][2]
            rest = rest[:k] + f"<figure>{pic}<figcaption>図1: アライメント学習フレームワークの概要（説明文は和訳に含まれていなかったため補った）</figcaption></figure>\n\n" + rest[k:]
        else:
            raise SystemExit(f"{name}: 図 {n} の位置が見つからない")
    rest = re.sub(r'(?s)<div class="(?:figure|fig-block)">(.*?)</div>', r"\1", rest)
    head = f'<header class="paper-header">\n<h1>{html.escape(ja)}</h1>\n<p class="paper-en-title">{html.escape(en)}</p>\n{who.strip()}\n</header>\n\n<details class="toc-mobile"></details>\n\n'
    page = (f"{HEAD}<title>{html.escape(ja)}</title>\n{MATHJAX}\n<body data-paper=\"{pid}\">\n<div class=\"layout\">\n"
            f'  <aside class="toc-aside" aria-label="目次"></aside>\n  <article class="paper-article">\n{head}{tex(rest).strip()}\n  </article>\n</div>\n</body>\n</html>\n')
    assert page.count("<div") == page.count("</div>"), (name, page.count("<div"), page.count("</div>"))
    assert page.count("<img ") == len(figs), (name, "画像の数")
    (dst / f"{name}.ja.html").write_text(page, "utf-8")
    print(name, "図", len(figs), "|", ja)


if __name__ == "__main__":
    for pid, (name, en, figs) in PAPERS.items():
        convert(pid, name, en, figs)
