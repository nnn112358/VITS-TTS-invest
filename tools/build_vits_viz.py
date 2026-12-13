"""VITS / VITS2 / Bert-VITS2 / Style-Bert-VITS2 の実ソースと tools/<モデル>_trace.json から <モデル>_architecture.html を生成する。

使い方:  uv run --no-project python tools/build_vits_viz.py [vits|vits2|bert_vits2|style_bert_vits2|melotts|mb_istft_vits|mb_istft_vits2|piper|piper_plus|masstts]
- 図のノードは「呼び出し元の関数の中の文」を部分文字列で指す。行番号は ast で求めるので手書きしない。
- 形（shape）・パラメータ数・推論時の値は tools/trace_vits.py と tools/trace_bert.py が実モデルを動かして記録したもの。
"""
from __future__ import annotations

import ast
import base64
import json
import re
import subprocess
import sys
import zlib
from pathlib import Path

import vits_explain as ex

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
MODEL = sys.argv[1] if len(sys.argv) > 1 else "vits"
SB = MODEL == "style_bert_vits2"
ML = MODEL == "melotts"
BV = SB or ML or MODEL == "bert_vits2"  # Bert-VITS2 の系統。コードの大部分が共通
MB = MODEL == "mb_istft_vits2"
V2 = MB or MODEL == "vits2"
MI = MODEL == "mb_istft_vits"
IS = MB or MI  # 4 帯域の iSTFT で波形を作るモデル
DD = V2 or MI  # 継続長を、乱数を使わない DurationPredictor で決めるモデル
MT = MODEL == "masstts"  # VITS の仲間ではないので、箱の定義は masstts_tree.py に分けてある
SN = MODEL == "sanotts"  # sanoTTS (Piper-Lite / z-line)
SJ = MODEL == "sanotts_jp"  # sanoTTS-jp (FSD-iSTFT / c-line)
PP = MODEL == "piper_plus"
PI = PP or MODEL == "piper"  # Piper の系統。識別器より先に Generator を更新する
GC = BV or PP  # 話者ベクトル g を受け取るモデル
DU = V2 or ML  # 継続長の識別器が畳み込みで、1 種類の予測だけを採点するモデル
NM = V2 or BV  # Noise Scaled MAS を使うモデル
REPO = ROOT / "repos" / {"vits": "vits", "vits2": "vits2_p0p4k", "bert_vits2": "Bert-VITS2", "style_bert_vits2": "Style-Bert-VITS2", "mb_istft_vits": "MB-iSTFT-VITS", "mb_istft_vits2": "MB-iSTFT-VITS2", "piper": "piper1-gpl", "piper_plus": "piper-plus", "melotts": "MeloTTS", "masstts": "MassTTS", "sanotts": "sanoTTS", "sanotts_jp": "sanoTTS-jp"}[MODEL]
OUT = ROOT / "docs" / "arch" / f"{MODEL}_architecture.html"
TRACE = json.loads((HERE / f"{MODEL}_trace.json").read_text(encoding="utf-8"))

MODELS, MODULES, ATT, COMMONS = "models.py", "modules.py", "attentions.py", "commons.py"
TRANS, LOSSES, TRAIN, MEL = "transforms.py", "losses.py", "train.py", "mel_processing.py"
MA, PYX = "monotonic_align/__init__.py", "monotonic_align/core.pyx"
MAX_PATH = "monotonic_align.maximum_path("
if BV:
    TRAIN, PYX = "train_ms.py", "monotonic_align/core.py"
if SB:
    MODELS, MODULES, ATT, COMMONS, TRANS = (f"style_bert_vits2/models/{f}.py" for f in ("models_jp_extra", "modules", "attentions", "commons", "transforms"))
    TRAIN, MA, MAX_PATH = "train_ms_jp_extra.py", "style_bert_vits2/models/monotonic_alignment.py", "monotonic_alignment.maximum_path("
    PYX = MA
if ML:
    MODELS, MODULES, ATT, COMMONS, TRANS, LOSSES, MEL, MA, PYX = ("melo/" + f for f in (MODELS, MODULES, ATT, COMMONS, TRANS, LOSSES, MEL, MA, PYX))
    TRAIN = "melo/train.py"
G_CH = 256 if ML else 512  # 話者ベクトルの次元
ANCHOR = {}  # VITS の書き方で指した行が、そのリポジトリでは別の書き方になっているときの読み替え
if PI:
    D = "src/python/piper_train/vits/" if PP else "src/piper_tts/train/vits/"
    MODELS, MODULES, ATT, COMMONS, TRANS, LOSSES, MEL = (D + f for f in (MODELS, MODULES, ATT, COMMONS, TRANS, LOSSES, MEL))
    TRAIN, MA, PYX, GEN = D + "lightning.py", D + MA, D + PYX, D + ("mb_istft.py" if PP else "models.py")
    ANCHOR = {
        "x = F.leaky_relu(x, modules.LRELU_SLOPE)": "x = F.leaky_relu(x, LRELU_SLOPE)" if PP else "x = F.leaky_relu(x, self.LRELU_SLOPE)",
        (ATT, "for i in range(self.n_layers):"): "for attn_layer, norm_layer_1, ffn_layer, norm_layer_2 in zip(",
        "y = self.attn_layers[i](": "y = attn_layer(x, x, attn_mask)", "self.norm_layers_1[i]": "x = norm_layer_1(x + y)",
        "y = self.ffn_layers[i](": "y = ffn_layer(x, x_mask)", "self.norm_layers_2[i]": "x = norm_layer_2(x + y)",
        "x = self.ups[i](x)": "x = up(x)", "l = kl / torch.sum(z_mask)": "l_kl = kl / torch.sum(z_mask)",
        "l = torch.mean((1-dg)**2)": "l_dg = torch.mean((1 - dg) ** 2)",
        "y_mel = commons.slice_segments(": "y_mel = slice_segments(", "y = commons.slice_segments(y, ids_slice": "y = slice_segments(y, ids_slice",
        "loss_gen, losses_gen = generator_loss(": "loss_gen, _losses_gen = generator_loss(",
    }
LN_ATT = ATT if BV else MODULES  # attentions.py が自分の LayerNorm を持つか
SEG, SPECN, MELN, HOP, NFFT = (16384, 1025, 128, 512, 2048) if BV else (8192, 513, 80, 256, 1024)
UPS, UP_K = ([8, 8, 2, 2, 2], [16, 16, 8, 2, 2]) if BV else ([8, 8, 2, 2], [16, 16, 4, 4])
if MI:
    TRAIN = "train_latest.py"
if IS:
    UPS, UP_K = [4, 4], [16, 16]
    ex.use_new(MODEL, TRACE["utt"])
elif PI:
    UPS, UP_K = ([4, 4], [16, 16]) if PP else ([8, 8, 4], [16, 16, 8])
    ex.use_new(MODEL, TRACE["utt"])
elif V2:
    ex.use_vits2()
if MT:
    ex.use_masstts(TRACE["utt"])
elif SN or SJ:
    ex.use_sanotts(TRACE["utt"], jp=SJ)
elif ML:
    ex.use_melo(TRACE["utt"])
elif BV:
    ex.use_bert(SB, TRACE["utt"])
NUP = len(UPS)
DP_CH = 208 if PP else 192  # 継続長予測器のチャネル数

SRC: dict[str, list[str]] = {}
TREE: dict[str, ast.Module] = {}
STMT: dict[str, list[tuple[int, int]]] = {}


def read(file: str) -> str:
    """nemo/ で始まるファイルは NeMo、#cell が付くものは Jupyter ノートブックの 1 つのセル"""
    if "#cell" in file:
        nb, i = file.split("#cell")
        return "".join(json.loads((REPO / nb).read_text(encoding="utf-8"))["cells"][int(i)]["source"]).rstrip()
    return ((ROOT / "repos/NeMo" if file.startswith("nemo/") else REPO) / file).read_text(encoding="utf-8")


def src(file: str) -> list[str]:
    if file not in SRC:
        text = read(file)
        SRC[file] = text.splitlines()
        if file.endswith(".py") or "#cell" in file:
            TREE[file] = ast.parse(text)
            STMT[file] = [(n.lineno, n.end_lineno) for n in ast.walk(TREE[file])
                          if isinstance(n, (ast.Assign, ast.AugAssign, ast.Return, ast.Expr, ast.Assert))]
    return SRC[file]


def func_range(file: str, qual: str) -> tuple[int, int]:
    lines = src(file)
    if "#cell" in file:
        return 1, len(lines)
    if not file.endswith(".py"):  # Cython は def 行から次のデコレータまで
        a = next(i for i, l in enumerate(lines, 1) if f" {qual}(" in l and l.startswith("c"))
        b = next((i for i in range(a, len(lines)) if lines[i].startswith("@")), len(lines))
        while not lines[b - 1].strip():
            b -= 1
        return a, b
    body = TREE[file].body
    node = None
    for part in qual.split("."):
        node = next(n for n in body if isinstance(n, (ast.ClassDef, ast.FunctionDef)) and n.name == part)
        body = node.body
    return node.lineno, node.end_lineno


def find(file: str, rng: tuple[int, int], text: str, nth: int = 0) -> tuple[int, int]:
    """rng の中で text を含む nth 番目の行を探し、その行を含む文全体の行範囲を返す"""
    lines, text = src(file), ANCHOR.get((file, text)) or ANCHOR.get(text, text)
    flat = lambda s: re.sub(r"\s", "", s)  # 空白と改行の入れ方はリポジトリごとに違うので無視する
    starts = lambda i: 0 <= flat("".join(lines[i - 1:i + 4])).find(flat(text)) < len(flat(lines[i - 1]))
    hits = [i for i in range(rng[0], rng[1] + 1) if starts(i)
            and (rng[0] == rng[1] or not lines[i - 1].lstrip().startswith(("def ", "cdef void", "cpdef void", "#")))]  # 定義行とコメントは除く
    if len(hits) <= nth:
        raise SystemExit(f"見つからない: {file}:{rng} {text!r} (nth={nth})")
    ln = hits[nth]
    cover = [(b - a, a, b) for a, b in STMT.get(file, []) if a <= ln <= b]
    return min(cover)[1:] if cover else (ln, ln)


def n(id, label, at=None, *, to=None, nth=0, fam="structure", fn=None, m=None, init=None, op=None, desc="",
      sub="", badge="", kids=None, skips=(), occ=None, cfg="", loop=None, stage=None, call=None, alt=None, altq="", main=None, new="", ret=None, only=None):
    """loop=(回数, モジュール番号の増分, 文の実行回数の増分[, 先頭のずれ]): 繰り返しの k 回目を選べるようにする。
    stage=(i, n): 同じ文を n 段で共有しているうちの i 段目
    call: fn の何回目の呼び出しか。alt=[名前, …]: 同じ fn を続けて呼ぶ 2 回のうち、どちらの中身を見るかを選べるようにする。
    altq: alt の選択肢に付ける見出し
    main: 複数の変数を作る箱で、図に出す代表の変数
    ret: 1 つの文の中で複数の部品を呼ぶとき、文の結果ではなく、その部品の戻り値を出力として見せる。1=関数の戻り値, "名前"=フックの記録
    only: 繰り返しのうち、この回だけ実行される（0 から数える）"""
    return dict(id=id, label=label, at=at, to=to, nth=nth, fam=fam, fn=fn, m=m, init=init, op=op, desc=desc, sub=sub,
                badge=badge, kids=kids or [], skips=list(skips), occ=occ, cfg=cfg, loop=loop, stage=stage, call=call, alt=alt, altq=altq, main=main, new=new, ret=ret, only=only)


T = "torch."
F = "torch.nn.functional."


# =====================================================================
#  部品（何度も出てくるもの）
# =====================================================================
def layer_norm(id, label, at, m, desc="", file=None, **k):
    return n(id, label, at, fam="norm", fn=(file or MODULES, "LayerNorm.forward"), m=m,
             desc=desc or "チャネル方向の LayerNorm。VITS は [b, 192, t] の並びで扱うので、転置して最後の軸にしてから <code>F.layer_norm</code> を呼ぶ。", kids=[
        [n("t1", "transpose", "x = x.transpose(1, -1)", op=T + "transpose", desc="チャネルを最後の軸へ移す。<code>F.layer_norm</code> は最後の軸を正規化するため。")],
        [n("ln", "F.layer_norm", "F.layer_norm(", fam="norm", op=F + "layer_norm", init=["self.gamma =", "self.beta ="],
           desc="各時刻のベクトルを平均 0・分散 1 にし、学習する <code>gamma</code>（倍率）と <code>beta</code>（ずらし）を掛ける。")],
        [n("t2", "transpose", "return x.transpose(1, -1)", op=T + "transpose", desc="元の [b, 192, t] に戻す。")],
    ], **k)


def cond(id, what, out=192, det=True):
    """話者ベクトル g を足す箱（Bert-VITS2 系だけ）"""
    at = "x = x + self.cond(g)"
    k = dict(fam="embedding", m=".cond", sub=f"Conv1d {G_CH}→{out}", new="" if SB else NEW_G)
    add = f"1×1 の Conv1d で {G_CH} 次元の話者ベクトルを {out}ch に変換し、全部の時刻に同じ値を足す。"
    if not det:
        return n(id, "x + cond(g)", at, desc=what + add, **k)
    return n(id, "話者 g を足す", "g = torch.detach(g)", to=at, desc=what, **k, kids=[
        [n("det", "torch.detach", "g = torch.detach(g)", op=T + "detach", desc="話者ベクトルの側にも勾配を流さない。")],
        [n("add", "x + cond(g)", at, fam="conv", m=".cond", desc=add)]])


NEW_G = "話者ベクトル g を受け取る。VITS2 のページのモデルは話者が 1 人なので、この処理は通らなかった。"


def seq_mask(id, at, sub="", desc=""):
    return n(id, "sequence_mask", at, fam="structure", fn=(COMMONS, "sequence_mask"), sub=sub,
             desc=desc or "系列長から 0/1 のマスクを作る。バッチ内で長さが違うとき、パディング部分を計算から外すために使う。", kids=[
        [n("ar", "torch.arange", "torch.arange(", op=T + "arange", desc="0, 1, 2, … と位置番号を並べる。")],
        [n("lt", "位置 < 長さ", "x.unsqueeze(0) < length", op=T + "lt", desc="位置番号が長さより小さいところが True になる。")],
    ])


def flip(id, at, m, **k):
    return n(id, "Flip", at, fam="structure", fn=(MODULES, "Flip.forward"), m=m,
             desc="チャネルの順番を逆にする。Coupling 層は片方の半分しか変えないので、層ごとに入れ替えて両方が変わるようにする。", kids=[
        [n("flip", "torch.flip", "torch.flip(x, [1])", op=T + "flip", desc="軸 1（チャネル）を反転する。体積は変わらないので logdet は 0。")],
    ], **k)


def gated(id, at):
    return n(id, "tanh × sigmoid", at, fam="ff", fn=(COMMONS, "fused_add_tanh_sigmoid_multiply"), sub="ゲート付き活性化",
             desc="WaveNet のゲート付き活性化。384ch を半分に分け、片方を tanh（信号）、もう片方を sigmoid（どれだけ通すか）にして掛ける。", kids=[
        [n("add", "x_in + g_l", "in_act = input_a + input_b", op=T + "add", desc="話者条件 <code>g_l</code> を足す。" + ("この層のために作った 384ch 分の値で、全部の時刻に同じ値が足される。" if GC else "話者が 1 人のモデルなので 0。" if PI else "話者が 1 人の韓国語モデルでは 0。" if MB else "単一話者の LJSpeech 設定では 0。"))],
        [n("tanh", "torch.tanh", "torch.tanh(", fam="ff", op=T + "tanh", desc="前半 192ch。−1〜1 の信号。"),
         n("sig", "torch.sigmoid", "torch.sigmoid(", fam="ff", op=T + "sigmoid", desc="後半 192ch。0〜1 のゲート。")],
        [n("mul", "t_act * s_act", "acts = t_act * s_act", op=T + "mul", desc="要素ごとの積。")],
    ])


def wn(id, at, m, layers, desc, dil=1):
    return n(id, "WN (WaveNet)", at, fam="ff", fn=(MODULES, "WN.forward"), m=m, badge=f"{layers} 層", desc=desc,
             cfg=f"hidden_channels=192, kernel_size=5, dilation_rate={dil}, n_layers={layers}", kids=[
        [n("zero", "zeros_like", "output = torch.zeros_like(x)", op=T + "zeros_like", desc="skip 接続の合計を入れる箱。")],
        *([[n("g", f"Conv1d {G_CH}→{384 * layers}", "g = self.cond_layer(g)", fam="embedding", m=".cond_layer", sub="話者 g → 全層分", new="" if SB else NEW_G,
              desc=f"話者ベクトルから、{layers} 層分の条件（384ch × {layers}）を 1 回でまとめて作る 1×1 畳み込み。")]] if GC else []),
        [n("layer", "WaveNet 層", "for i in range(self.n_layers):", to=("output = output + res_skip_acts", 1), fam="ff", badge=f"×{layers}", loop=(layers, 1, 1),
           desc=f"同じ形の層を {layers} 回繰り返す。残差（res）は次の層へ、skip は出力の合計へ回る。" + (("" if PI else "VITS の") + "設定は <code>dilation_rate=1</code> なので、膨張率はすべて 1。" if dil == 1 else "<code>dilation_rate=2</code> なので、膨張率は層ごとに 1, 2, 4, 8 と倍になる。"),
           skips=[("in", "res")], kids=[
            [n("in", "Conv1d 192→384", "x_in = self.in_layers[i](x)", fam="conv", m=".in_layers.0", desc="tanh 用と sigmoid 用に 2 倍のチャネルを出す畳み込み（重み正規化つき）。"),
             *([n("gl", "この層の g を切り出す", "cond_offset = i * 2", to="g_l = g[", fam="embedding", desc="全層分をまとめた g から、<code>i × 384</code> の位置の 384ch を取り出す。")] if GC else [])],
            [gated("gate", "fused_add_tanh_sigmoid_multiply(")],
            [n("rs", "Conv1d 192→384", "res_skip_acts = self.res_skip_layers[i](acts)", fam="conv", m=".res_skip_layers.0", sub="1×1",
               desc="残差用と skip 用をまとめて出す 1×1 畳み込み。最後の層だけは skip 用の 192ch のみ。")],
            [n("skip", "output + skip", "output = output + res_skip_acts[:", to=("output = output + res_skip_acts", 1), op=T + "add", desc="skip 側を出力に足し込む。最後の層は <code>else</code> 側を通り、192ch を全部足す。"),
             n("res", "x + res", "x = (x + res_acts) * x_mask", op=T + "add", desc="残差を足して次の層の入力にする。")],
        ])],
        [n("ret", "output × mask", "return output * x_mask", op=T + "mul", desc="全層の skip の合計が WN の出力。")],
    ])


def dds(id, at, m, has_g, desc=""):
    kids = []
    if has_g:
        kids.append([n("g", "x + g", "x = x + g", op=T + "add", desc="条件（テキスト側の特徴など）を足す。")])
    return n(id, "DDSConv", at, fam="conv", fn=(MODULES, "DDSConv.forward"), m=m, badge="3 層",
             desc=desc or "Dilated Depth-Separable Conv。チャネルごとの畳み込みと 1×1 畳み込みに分けて軽くし、膨張率を 1→3→9 と広げて遠くまで見る。", kids=kids + [
        [n("layer", "DDS 層", "for i in range(self.n_layers):", to="x = x + y", fam="conv", badge="×3", loop=(3, 1, 1), desc="膨張率は層ごとに <code>3**i</code> = 1, 3, 9。", skips=[("in", "add")], kids=[
            [n("sep", "Conv1d (depthwise)", "self.convs_sep[i]", fam="conv", m=".convs_sep.0", sub=f"groups={DP_CH}", desc="<code>groups=channels</code> なので、チャネルごとに独立に時間方向だけを畳み込む。")],
            [layer_norm("n1", "LayerNorm", "self.norms_1[i]", ".norms_1.0")],
            [n("ge1", "F.gelu", "y = F.gelu(y)", op=F + "gelu", fam="ff", desc="滑らかな活性化関数。")],
            [n("pw", "Conv1d 1×1", "self.convs_1x1[i]", fam="conv", m=".convs_1x1.0", desc="チャネル間を混ぜる 1×1 畳み込み。")],
            [layer_norm("n2", "LayerNorm", "self.norms_2[i]", ".norms_2.0")],
            [n("ge2", "F.gelu", "y = F.gelu(y)", nth=1, op=F + "gelu", fam="ff", desc="2 回目の GELU。")],
            [n("dr", "Dropout", "y = self.drop(y)", m=".drop", desc="学習時だけ一部を 0 にする。")],
            [n("add", "x + y", "x = x + y", op=T + "add", desc="残差接続。")],
        ])],
        [n("mask", "x × mask", "return x * x_mask", op=T + "mul", desc="パディング部分を 0 にする。")],
    ])


def spline(at, rev):
    last = [
        [n("abc", "a, b, c", "a = (inputs - input_cumheights)" if BV or PI else "a = (((inputs", to="c = -input_delta", fam="router", desc="逆変換は θ についての 2 次方程式 aθ² + bθ + c = 0 を解く問題になる。その係数。")],
        [n("disc", "判別式", "discriminant = ", op=T + "pow", fam="router", desc="b² − 4ac。単調なスプラインなので必ず 0 以上になる。")],
        [n("root", "root = 2c / (−b − √D)", "root = (2 * c)", op=T + "sqrt", fam="router", desc="桁落ちしにくい形の解の公式で θ を求める。")],
        [n("out", "x = θ·w + x_k", "outputs = root *", op=T + "mul", fam="router", desc="区間内の位置 θ を元の座標に戻す。")],
        [n("ld", "log|det|", "logabsdet = torch.log(derivative_numerator)", nth=0, op=T + "log", desc="微分の対数。逆変換なので符号を反転して返す。")],
    ] if rev else [
        [n("th", "θ = (x − x_k) / w", "theta = (inputs", op=T + "div", fam="router", desc="入力が区間の中のどこにあるか（0〜1）。")],
        [n("out", "有理 2 次関数", "numerator = input_heights", to="outputs = input_cumheights", fam="router", desc="分子・分母がともに 2 次の式で y を求める。区間の両端で傾きが指定した値に一致し、全体が単調増加になる。")],
        [n("ld", "log|det|", "logabsdet = torch.log(derivative_numerator)", nth=1, op=T + "log", desc="変換の微分の対数。尤度の計算に使う。")],
    ]
    rq = n("rq", "rational_quadratic_spline", "rational_quadratic_spline(", fam="router", fn=(TRANS, "rational_quadratic_spline"), nth=0,
           desc="単調な有理 2 次スプライン（Neural Spline Flows）。10 区間の幅・高さ・傾きから、逆変換できる曲線を作る。", kids=[
        [n("w", "区間の幅", "widths = F.softmax(", to="widths = cumwidths[", fam="router", op=F + "softmax", desc="softmax で合計 1 にし、最小幅 0.001 を確保してから cumsum で区切り位置にする。"),
         n("h", "区間の高さ", "heights = F.softmax(", to="heights = cumheights[", fam="router", op=F + "softmax", desc="高さも同じ手順。"),
         n("d", "傾き", "derivatives = min_derivative", fam="router", op=F + "softplus", desc="softplus で必ず正にする。だから単調増加になり、逆変換できる。")],
        [n("ss", "searchsorted", "bin_idx = searchsorted(cumheights" if rev else "bin_idx = searchsorted(cumwidths", fam="router", fn=(TRANS, "searchsorted"),
           desc="入力がどの区間に入るかを探す。" + ("逆変換なので高さ側で探す。" if rev else ""), kids=[
            [n("cnt", "(x >= 区切り).sum − 1", "return torch.sum(", op=T + "sum", desc="入力以下の区切りを数えるだけの実装。")]])],
        [n("ga", "gather", "input_cumwidths = ", to="input_heights = ", op=T + "gather", desc="その区間の左端・幅・高さ・両端の傾きを取り出す。")],
        *last,
    ])
    return n("spl", "piecewise_rational_quadratic", at, fam="router", fn=(TRANS, "piecewise_rational_quadratic_transform"), sub="inverse=True" if rev else "",
             desc="スプライン変換の入口。<code>tails='linear'</code> なので、範囲外を恒等変換にする版を呼ぶ。", kids=[
        [n("un", "unconstrained_…_spline", "outputs, logabsdet = spline_fn(", fam="router", fn=(TRANS, "unconstrained_rational_quadratic_spline"),
           desc="[−5, 5] の内側だけをスプラインで変換し、外側はそのまま通す。", kids=[
            [n("ins", "内側か？", "inside_interval_mask = ", op=T + "logical_and", desc="入力が ±<code>tail_bound</code>（5.0）の内側かどうか。")],
            [n("pad", "F.pad（傾き）", "F.pad(unnormalized_derivatives", op=F + "pad", desc="両端の傾きを 1 に固定するため、9 個の傾きに 2 個足して 11 個にする。")],
            *([[rq], [n("idn", "外側は恒等", "outputs = torch.where(inside_interval_mask", op=T + "where", desc="全部の値をスプラインに通しておき、最後に <code>torch.where</code> で、範囲外の値だけを入力そのものに戻す。")]] if PP else
              [[n("idn", "外側は恒等", "outputs[outside_interval_mask] = ", desc="範囲外の値はそのまま出力に写す。")], [rq]]),
        ])],
    ])


def conv_flow(id, at, m, rev, badge="", occ=None):
    return n(id, "ConvFlow", at, fam="router", fn=(MODULES, "ConvFlow.forward"), m=m, badge=badge, occ=occ,
             desc="Neural Spline Flow の Coupling 層。片方のチャネル x0 からスプラインの形を決め、もう片方 x1 をそのスプラインで変換する。", cfg="num_bins=10, tail_bound=5.0, n_layers=3",
             skips=[("split", "cat")], kids=[
        [n("split", "torch.split", "x0, x1 = torch.split(", op=T + "split", desc="2ch を 1ch ずつに分ける。x0 は変えずに出力へ回る。")],
        [n("pre", f"Conv1d 1→{DP_CH}", "h = self.pre(x0)", fam="conv", m=".pre", desc=f"1ch を {DP_CH}ch に広げる。")],
        [dds("convs", "h = self.convs(h, x_mask, g=g)", ".convs", True, "条件 g（テキスト特徴）を足しながら、スプラインのパラメータを計算する本体。")],
        [n("proj", f"Conv1d {DP_CH}→29", "h = self.proj(h) * x_mask", fam="conv", m=".proj", desc="幅 10 + 高さ 10 + 傾き 9 = 29 個のパラメータを時刻ごとに出す。重みは 0 で初期化。")],
        [n("rs", "reshape + permute", "h = h.reshape(", op=T + "permute", desc="パラメータを最後の軸に移す。")],
        [n("uw", "幅 (10)", "unnormalized_widths = ", desc=f"√{DP_CH} で割って初期の変化を抑える。"),
         n("uh", "高さ (10)", "unnormalized_heights = ", desc=f"同じく √{DP_CH} で割る。"),
         n("ud", "傾き (9)", "unnormalized_derivatives = ", desc="区間の境目 9 か所の傾き。両端は後で 1 に固定する。")],
        [spline("x1, logabsdet = piecewise_rational_quadratic_transform(", rev)],
        [n("cat", "torch.cat", "x = torch.cat([x0, x1], 1)", op=T + "cat", desc="変えていない x0 と変換後の x1 をつなぐ。")],
    ])


def affine(id, at, m, rev, occ=None):
    body = [[n("inv", "(x − m) · e^−logs", "x = (x - self.m)", op=T + "exp", init=["self.m =", "self.logs ="], desc="平行移動と拡大の逆変換。")]] if rev else [
        [n("fwd", "m + e^logs · x", "y = self.m + torch.exp(self.logs) * x", op=T + "exp", init=["self.m =", "self.logs ="], desc="チャネルごとの平行移動と拡大。学習パラメータは 2ch × 2 = 4 個だけ。")],
        [n("ld", "Σ logs", "logdet = torch.sum(self.logs", op=T + "sum", desc="拡大率の対数の和が logdet。")]]
    return n(id, "ElementwiseAffine", at, fam="norm", fn=(MODULES, "ElementwiseAffine.forward"), m=m, occ=occ, desc="チャネルごとに平行移動と拡大をするだけの Flow。", kids=body)


# =====================================================================
#  大きなブロック
# =====================================================================
def encoder(id, label, at, m, layers, hid, filt, rel, unit, desc, ker=3, pd=0.1, **k):
    """attentions.Encoder。hid=チャネル数, filt=FFN の中のチャネル数, rel=相対位置を使うか, unit=横軸が表すもの, ker=FFN の kernel_size"""
    half = hid // 2
    attention = n("attention", "attention()", "x, self.attn = self.attention(", fam="attention", fn=(ATT, "MultiHeadAttention.attention"),
                  desc=("相対位置つき " if rel else "") + "Scaled Dot-Product Attention。<code>F.scaled_dot_product_attention</code> は使わず、行列積から書いている。", kids=[
        [n("vq", "view (query)", "query = query.view(", op=T + "Tensor.view", desc=f"{hid}ch を 2 ヘッド × {half} に分ける。"),
         n("vk", "view (key)", "key = key.view(", op=T + "Tensor.view", desc="query と同じ。"),
         n("vv", "view (value)", "value = value.view(", op=T + "Tensor.view", desc="query と同じ。value はスコアの計算には使わず、後の <code>p_attn @ value</code> で使う。")],
        [n("sc", f"q·kᵀ / √{half}", "scores = torch.matmul(query", fam="attention", op=T + "matmul", desc=f"{unit}どうしの関連度。√{half} で割って大きくなりすぎないようにする。")],
        *([[n("rk", "相対位置（key 側）", "key_relative_embeddings = ", to="scores = scores + scores_local", fam="attention",
           desc=f"「何{unit}離れているか」で決まる学習ベクトルを関連度に足す。前後 4 {unit}まで区別し、それより遠い組には足さない。", kids=[
            [n("emb", "_get_relative_embeddings", "key_relative_embeddings = ", fam="embedding", fn=(ATT, "MultiHeadAttention._get_relative_embeddings"),
               init=["self.emb_rel_k ="], desc="距離 −4〜+4 の 9 本のベクトルを、系列長に合わせて 2T_x−1 本に広げる。", kids=[
                [n("pad", "F.pad", "padded_relative_embeddings = F.pad(", op=F + "pad", desc="±4 より遠い距離は 0 ベクトルで埋める。")],
                [n("sl", "slice", "used_relative_embeddings = ", desc="短い系列のときは必要な範囲だけ切り出す。")]])],
            [n("mm", "_matmul_with_relative_keys", "rel_logits = ", fam="attention", fn=(ATT, "MultiHeadAttention._matmul_with_relative_keys"), desc="query と相対位置ベクトルの内積。", kids=[
                [n("m", "torch.matmul", "ret = torch.matmul(", op=T + "matmul", fam="attention", desc="結果は「相対距離」で並んだスコアになる。")]])],
            [n("abs", "_relative_position_to_absolute", "scores_local = ", fn=(ATT, "MultiHeadAttention._relative_position_to_absolute_position"),
               desc="相対距離の並び（2T_x−1 列）を、ふつうの [行, 列] の並びに直す。パディングと view だけでずらす技法。", kids=[
                [n("p1", "F.pad（右に 1 列）", "x = F.pad(x,", op=F + "pad", desc="1 列足しておくと、1 次元に並べ直したとき行ごとに 1 つずつずれる。")],
                [n("fl", "view → 1 次元", "x_flat = x.view(", op=T + "Tensor.view", desc="行をつないで平らにする。")],
                [n("p2", "F.pad", "x_flat = F.pad(", op=F + "pad", desc="次の view の要素数に合わせる。")],
                [n("re", "view → slice", "x_final = ", op=T + "Tensor.view", desc="幅 2T_x−1 で折り返し、右側の T_x 列を取り出す。")]])],
            [n("add", "scores + local", "scores = scores + scores_local", op=T + "add", desc="関連度に相対位置の分を足す。")]])]] if rel else []),
        [n("mask", "masked_fill", "scores = scores.masked_fill(mask == 0", op=T + "Tensor.masked_fill", desc="パディング位置を −10000 にして、softmax 後にほぼ 0 にする。")],
        [n("sm", "F.softmax", "p_attn = F.softmax(", fam="attention", op=F + "softmax", desc="関連度を合計 1 の重みにする。")],
        [n("dr", "Dropout", "p_attn = self.drop(", m=".drop", desc="注意の重みに対する Dropout。")],
        [n("out", "p_attn @ value", "output = torch.matmul(p_attn, value)", fam="attention", op=T + "matmul", desc="重みで value を混ぜる。")],
        *([[n("rv", "相対位置（value 側）", "relative_weights = ", to="output = output + self._matmul", fam="attention", desc="混ぜる側にも相対位置ベクトルを足す（Shaw et al. の方式）。", kids=[
            [n("rel", "_absolute_to_relative", "relative_weights = ", fn=(ATT, "MultiHeadAttention._absolute_position_to_relative_position"), desc="先ほどの逆。[行, 列] の重みを相対距離の並びに直す。", kids=[
                [n("p1", "F.pad", "x = F.pad(x,", op=F + "pad", desc="列方向に T_x−1 足す。")],
                [n("fl", "view → 1 次元", "x_flat = x.view(", op=T + "Tensor.view", desc="平らにする。")],
                [n("p2", "F.pad（先頭に T_x）", "x_flat = F.pad(", op=F + "pad", desc="先頭をずらす。")],
                [n("re", "view → slice", "x_final = ", op=T + "Tensor.view", desc="1 列目を捨てて 2T_x−1 列にする。")]])],
            [n("emb", "_get_relative_embeddings", "value_relative_embeddings = ", fam="embedding", init=["self.emb_rel_v ="], desc="value 用の相対位置ベクトル。処理は key 側と同じ関数。")],
            [n("add", "output + rel", "output = output + self._matmul", op=T + "matmul", fam="attention", desc="相対位置の分を足す。")]])]] if rel else []),
        [n("cat", "ヘッドを結合", "output.transpose(2, 3)", op=T + "Tensor.view", desc=f"2 × {half} を {hid}ch に戻す。")],
    ])
    mha = n("attn", "MultiHeadAttention", "y = self.attn_layers[i](", fam="attention", fn=(ATT, "MultiHeadAttention.forward"), m=".attn_layers.0", sub="2 ヘッド" + (" · 相対位置" if rel else ""),
            desc=f"{unit}どうしがお互いを参照する Self-Attention。x と c に同じ入力を渡すので自己注意になる。", cfg=f"n_heads=2, window_size={4 if rel else None}, p_dropout={pd}", kids=[
        [n("q", "conv_q", "q = self.conv_q(x)", fam="conv", m=".conv_q", desc="Query を作る 1×1 畳み込み（Linear と同じ働き）。"),
         n("k", "conv_k", "k = self.conv_k(c)", fam="conv", m=".conv_k", desc="Key を作る。"),
         n("v", "conv_v", "v = self.conv_v(c)", fam="conv", m=".conv_v", desc="Value を作る。")],
        [attention],
        [n("o", "conv_o", "x = self.conv_o(x)", fam="conv", m=".conv_o", desc="2 ヘッドの結果を混ぜる。")],
    ])
    pad_kids = [[n("pad", "F.pad", "x = F.pad(x,", op=F + "pad", desc=f"kernel={ker} なので前後に {ker // 2} ずつ。長さを変えないための詰め物。")]]
    ffn = n("ffn", "FFN", "y = self.ffn_layers[i](", fam="ff", fn=(ATT, "FFN.forward"), m=".ffn_layers.0", sub=f"Conv1d {hid}→{filt}→{hid}",
            desc=f"{unit}ごとの変換。ふつうの Transformer では Linear だが、VITS は kernel={ker} の Conv1d で前後の{unit}も見る。", cfg=f"filter_channels={filt}, kernel_size={ker}", kids=[
        [n("c1", "conv_1(padding(x))", *(["padding1 = self._same_padding("] if PI else ["x = self.conv_1("]), to="x = self.conv_1(" if PI else None, fam="conv", m=".conv_1", fn=(ATT, "FFN._same_padding"), desc="パディングしてから 4 倍の 768ch に広げる。" if filt > hid else f"パディングしてから畳み込む。チャネル数は {filt} のまま。", kids=pad_kids)],
        [n("relu", "torch.relu", "x = torch.relu(x)", fam="ff", op=T + "relu", desc="負の値を 0 にする。")],
        [n("dr", "Dropout", "x = self.drop(x)", m=".drop", desc="過学習を抑える。")],
        [n("c2", "conv_2(padding(x))", *(["padding2 = self._same_padding("] if PI else ["x = self.conv_2("]), to="x = self.conv_2(" if PI else None, fam="conv", m=".conv_2", desc=f"{hid}ch に戻す。" if filt > hid else "2 回目の畳み込み。")],
    ])
    o2 = dict(only=2)
    spk = n("spk", "話者 g を足す", "g = self.spk_emb_linear(", to="x = x * x_mask", fam="embedding", badge="3 層目だけ", sub=f"Linear {G_CH}→192", **o2, main="x", new="" if SB else "3 層目の手前で、話者ベクトルを足す。VITS2 の論文にある「話者条件つき TextEncoder」と同じ位置。" if unit == "音素" else NEW_G,
            desc="<code>cond_layer_idx=2</code>（0 から数えて 2）なので、3 層目の始めに 1 回だけ実行される。", kids=[
        [n("lin", f"Linear {G_CH}→192", "g = self.spk_emb_linear(", fam="ff", m=".spk_emb_linear", desc="話者ベクトルを、音素の特徴と同じ 192 次元にする。", **o2)],
        [n("tr", "transpose", "g = g.transpose(1, 2)", op=T + "transpose", desc="[b, 1, 192] → [b, 192, 1]。", **o2)],
        [n("add", "x + g", "x = x + g", op=T + "add", desc=f"全部の{unit}に同じ値を足す（ブロードキャスト）。", **o2)],
        [n("mask", "x × mask", "x = x * x_mask", nth=1, op=T + "mul", desc="パディング部分を 0 に戻す。", **o2)]]) if BV else None
    return n(id, label, at, fam="attention", fn=(ATT, "Encoder.forward"), m=m, badge=f"{layers} 層",
             desc=desc, cfg=f"n_layers={layers}, n_heads=2, filter_channels={filt}" + (f", kernel_size={ker}, cond_layer_idx=2" if BV else ""), **k, kids=[
        [n("am", "attn_mask", "attn_mask = x_mask.unsqueeze(2)", op=T + "Tensor.unsqueeze", desc=f"「行も列も有効な{unit}」だけが 1 の行列。")],
        [n("layer", "Transformer 層", "for i in range(self.n_layers):", to="self.norm_layers_2[i]", fam="attention", badge=f"×{layers}", loop=(layers, 1, 1), desc=f"Attention と FFN を 1 組として {layers} 回繰り返す。形は全層で同じ。",
           skips=[("spk" if BV else "in", "n1"), ("n1", "n2")], kids=[
            *([[spk]] if BV else []), [mha],
            [n("d1", "Dropout", "y = self.drop(y)", m=".drop", desc="Attention の出力に対する Dropout。")],
            [layer_norm("n1", "LayerNorm(x + y)", "self.norm_layers_1[i]", ".norm_layers_1.0", "残差を足してから正規化する（Post-LN）。", LN_ATT)],
            [ffn],
            [n("d2", "Dropout", "y = self.drop(y)", nth=1, m=".drop", desc="FFN の出力に対する Dropout。")],
            [layer_norm("n2", "LayerNorm(x + y)", "self.norm_layers_2[i]", ".norm_layers_2.0", "2 回目の残差 + 正規化。", LN_ATT)],
        ])],
        [n("mask", "x × mask", "x = x * x_mask", nth=2 if NM else 1, op=T + "mul", desc="パディング部分を 0 にして返す。")],
    ])


def enc_p():
    enc = encoder("encoder", "attentions.Encoder", "x = self.encoder(", ".encoder", 6, 192, 768, True, "音素", "Transformer Encoder。正規化を残差の後に置く Post-LN 型。" +
                  ("3 層目の始めで話者ベクトルも足す。" if BV else "話者が複数のモデルでは、3 層目の前で話者の特徴も足す（<code>cond_layer_idx=2</code>）。今回は話者が 1 人なので、その処理は通らない。" if V2 else ""))
    proj = lambda i, lab, at, m, new, desc: n(i, lab, at, fam="conv", m=m, sub="Conv1d 768→192" if m == ".ja_bert_proj" and ML else "Conv1d 1024→192", new=new, desc=desc)
    leaf = lambda i, lab, m, desc, new="": n(i, lab, f"self.{m}(", fam="embedding", m=f".{m}", ret=f"enc_p.{m}", desc=desc, new=new)
    head = [
        [proj("bert", "BERT の特徴", "bert_emb = self.bert_proj(", ".bert_proj", "日本語の BERT だけになった。Bert-VITS2 にあった中国語用と英語用の入力は、なくなった。", "日本語 DeBERTa の特徴（1024 次元）を 192 次元にする 1×1 畳み込み。直後に <code>transpose(1, 2)</code> で [b, t, 192] に直す。"),
         n("style", "スタイル", "style_emb = self.style_proj(", fam="ff", m=".style_proj", sub="Linear 256→192", new="Style-Bert-VITS2 で追加。話し方を表す 256 次元のベクトルを、音素の特徴に足す。",
           desc="[b, 256] のスタイルベクトルを [b, 1, 192] にする。時間の長さが 1 なので、足すときに全部の音素へ広がる。")] if SB else
        [proj("zh", "中国語 BERT の入口", "bert_emb = self.bert_proj(", ".bert_proj", "", "中国語 BERT（1024 次元）用の入力。中国語以外の文では、<code>utils.py</code> の <code>get_text_for_tts_infer</code> がゼロを渡す。"),
         proj("ja", "英語 BERT", "ja_bert_emb = self.ja_bert_proj(", ".ja_bert_proj", "", "英語 BERT の特徴（768 次元）を 192 次元にする 1×1 畳み込み。変数名は <code>ja_bert</code> だが、中国語以外の全部の言語がここを通る。日本語とスペイン語の公開モデルは設定が <code>disable_bert: true</code> で、こちらにもゼロを入れる（BERT を使わない）。")] if ML else
        [proj("zh", "中国語 BERT", "bert_emb = self.bert_proj(", ".bert_proj", "Bert-VITS2 で追加。", "中国語用の入力。今回は日本語の文なので、<code>infer.py</code> と <code>data_utils.py</code> の書き方どおり、乱数（<code>torch.randn</code>）を渡している。"),
         proj("ja", "日本語 BERT", "ja_bert_emb = self.ja_bert_proj(", ".ja_bert_proj", "Bert-VITS2 で追加。", "日本語 DeBERTa の特徴（1024 次元）を 192 次元にする 1×1 畳み込み。"),
         proj("en", "英語 BERT", "en_bert_emb = self.en_bert_proj(", ".en_bert_proj", "Bert-VITS2 で追加。", "英語用の入力。これも今回は乱数。")],
        [leaf("sym", "音素の埋め込み", "emb", "音素 ID を 192 次元ベクトルにする。<code>add_blank=true</code> なので、音素の間に空白記号が挟まった列が入ってくる。"),
         leaf("tone", "声調の埋め込み", "tone_emb", "英語では、強勢の 4 段階に 7〜10 を使う。0〜5 は中国語、6 は日本語の番号。空白記号は 0。" if ML else "日本語では 6 が低、7 が高。0〜5 は中国語の声調に使う。空白記号は 0。", "" if SB else "Bert-VITS2 で追加。"),
         leaf("lang", "言語の埋め込み", "language_emb", "0 が中国語、1 が日本語、2 が英語" + ("、3 が中英混在、4 が韓国語、5 がスペイン語、6 がフランス語" if ML else "") + "。空白記号は、どの言語でも 0 になる。", "" if SB else "Bert-VITS2 で追加。")],
        [n("sum", f"{5 if SB or ML else 6} 個の和 × √192", "x = (self.emb(x)", fam="embedding", op=T + "add", desc="どれも [b, t, 192] なので、そのまま足せる。", new="" if SB else "VITS2 では音素の埋め込みだけだった。")],
    ] if BV else [
        [n("emb", "nn.Embedding × √192", "x = self.emb(x)", fam="embedding", m=".emb", desc="音素 ID を 192 次元ベクトルにし、√192 倍する。" + ("公開モデルの設定は <code>add_blank=false</code> なので、音素の間に空白記号は挟まない。" if V2 and not MB else "<code>add_blank=true</code> なので、音素の間に空白記号が挟まった列が入ってくる。"))],
    ]
    new = "BERT の入力が日本語だけになり、代わりにスタイルベクトルが加わった。" if SB else "音素だけでなく、BERT の特徴、声調、言語、話者を受け取る。" if BV else ""
    return n("enc_p", "TextEncoder", "self.enc_p(x, x_lengths", fam="attention", fn=(MODELS, "TextEncoder.forward"), m="enc_p", sub="enc_p · 音素 → 事前分布", new=new,
             desc="音素列を読み、各音素について<b>事前分布の平均 m_p と対数標準偏差 logs_p</b> を出す。学習でも推論でも同じように使う。", cfg="hidden_channels=192, inter_channels=192", kids=[
        *head,
        [n("tr", "torch.transpose", "x = torch.transpose(x, 1, -1)", op=T + "transpose", desc="[b, t, 192] → [b, 192, t]。以降は Conv1d 用の並びで扱う。")],
        [seq_mask("mask", "x_mask = ")],
        [enc],
        *([[n("g", "g を足す", "x = (x + self.cond_layer(g)) * x_mask", fam="embedding", m=".cond_layer", sub="Conv1d 512→192", desc="512 次元の条件ベクトル g を 192ch に変換し、全部の音素に同じ値を足す。")]] if PP else []),
        [n("proj", "Conv1d 192→384", "stats = self.proj(x)", fam="conv", m=".proj", desc="平均と対数標準偏差をまとめて出す 1×1 畳み込み。")],
        [n("split", "torch.split", "m, logs = torch.split(", op=T + "split", desc="384ch を平均 m_p と対数標準偏差 logs_p に分ける。")],
    ])


def enc_q():
    return n("enc_q", "PosteriorEncoder", "self.enc_q(y, y_lengths", fam="embedding", fn=(MODELS, "PosteriorEncoder.forward"), m="enc_q", sub="enc_q · 学習時だけ使う",
             new="VITS2 のページのモデルはメルスペクトログラムを受け取っていたが、ここは VITS と同じ線形スペクトログラムに戻っている（設定は <code>use_mel_posterior_encoder: false</code>）。" if BV and not SB else "入力が、513 ビンの線形スペクトログラムから 80 帯域のメルスペクトログラムに変わった（設定は <code>use_mel_posterior_encoder</code>）。再構成損失で比べるメルと同じものを使う。" if V2 else "",
             desc=("正解音声のメルスペクトログラム（80 帯域）" if V2 else f"正解音声の線形スペクトログラム（{SPECN} ビン）") + "から<b>潜在変数 z</b> を作る。VAE のエンコーダにあたり、推論では使わない。層数 16 はコードに直接書かれていて、config の <code>n_layers_q: 3</code> は使われない。", cfg=f"in_channels={80 if V2 else SPECN}, kernel_size=5, dilation_rate=1, n_layers=16", kids=[
        [seq_mask("mask", "x_mask = ")],
        [n("pre", "Conv1d 80→192" if V2 else f"Conv1d {SPECN}→192", "x = self.pre(x)", fam="conv", m=".pre", desc="80 のメル帯域を 192ch に広げる。" if V2 else f"周波数 {SPECN} ビンを 192ch にまとめる。")],
        [wn("enc", "x = self.enc(x, x_mask, g=g)", ".enc", 16, "ゲート付き畳み込みを 16 層重ねた WaveNet 型ネットワーク。")],
        [n("proj", "Conv1d 192→384", "stats = self.proj(x)", fam="conv", m=".proj", desc="事後分布の平均と対数標準偏差をまとめて出す。")],
        [n("split", "torch.split", "m, logs = torch.split(", op=T + "split", desc="m_q と logs_q に分ける。")],
        [n("z", "z = m + ε · e^logs", "z = (m + torch.randn_like(m)", fam="embedding", op=T + "randn_like", desc="再パラメータ化。乱数 ε を外に出すことで、サンプリングを挟んでも m と logs に勾配が流れる。")],
    ])


def flow(rev):
    i = 6 if rev else 0
    pt = encoder("pt", "pre_transformer", "x0_ = self.pre_transformer(", ".pre_transformer", 2, 96, 96, False, "フレーム",
                 "小さな Transformer Encoder（2 層, 96ch）。相対位置は使わない（<code>window_size=None</code>）。",
                 new="VITS2 で追加。畳み込みだけでは見えない、離れたフレームとの関係を取り込む。") if V2 and not MB else None
    if MB:
        pt = encoder("pt", "pre_transformer", "h = h + self.pre_transformer(", ".pre_transformer", 1, 192, 192, True, "フレーム", "Transformer Encoder を 1 層だけ使う。TextEncoder と同じ相対位置つき（<code>window_size</code> の既定値 4）。", ker=5, pd=0, ret=1)
    NL = sum(re.fullmatch(r"flow\.flows\.0\.enc\.attn_layers\.\d+", k) is not None for k in TRACE["modules"])
    LAYER = "TransformerCouplingLayer" if BV else "ResidualCouplingTransformersLayer2" if MB else "ResidualCouplingTransformersLayer" if V2 else "ResidualCouplingLayer"
    BLOCK = "TransformerCouplingBlock" if BV else "ResidualCouplingTransformersBlock" if V2 else "ResidualCouplingBlock"
    core = encoder("enc", "attentions.Encoder", "h = self.enc(h, x_mask, g=g)", ".enc", NL, 192, 768, True, "フレーム", "ずらす量 m を計算する本体。TextEncoder と同じ Transformer で、FFN の kernel だけが 5 と大きい。", ker=5,
                   new="層の数が、4 から 6 に増えた（<code>n_layers_trans_flow</code> の既定値）。" if SB else "VITS2 では WaveNet の前に小さな Transformer を置いていた。ここでは WaveNet をなくし、Transformer だけで計算する。") if BV else \
        wn("enc", "h = self.enc(h, x_mask, g=g)", ".enc", 4, "ずらす量 m を計算する本体。事後エンコーダと同じ WN クラスで、こちらは 4 層。", 2 if PP else 1)
    cpl = n("cpl", LAYER, "x = flow(" if rev else "x, _ = flow(", fam="ff", fn=(MODELS if V2 else MODULES, LAYER + ".forward"), m=f".flows.{i}", occ=1 if rev else 0,
            sub="x1 − m(x0)" if rev else "x1 + m(x0)", cfg=f"channels=192, n_layers={NL or 4}, mean_only=True", skips=[("pre", "ptadd"), ("split", "cat")] if MB else [("split", "ptadd"), ("split", "cat")] if V2 else [("split", "cat")],
            new="Coupling 層の中に Transformer（pre_transformer）が入った。" if V2 else "ずらす量を計算する部分が、WaveNet から Transformer に替わった。" if BV and not SB else "",
            desc="半分の x0 から平均 m を計算し、もう半分の x1 を" + ("その分だけ引き戻す。" if rev else "その分だけずらす。") + "x0 は変えないので同じ m を計算し直せて、正確に逆変換できる。" + ("<code>post_transformer</code> という部品も重みとして存在するが、forward では該当行がコメントアウトされていて使われない。" if V2 and not MB else ""), kids=[
        [n("split", "torch.split", "x0, x1 = torch.split(", op=T + "split", desc="192ch を 96ch ずつに分ける。")],
        *([[pt], [n("ptadd", "x0_ + x0", "x0_ = x0_ + x0", op=T + "add", new="VITS2 で追加。", desc="Transformer の出力に元の x0 を足す残差接続。x0 そのものは書き換えないので、逆変換できる性質は保たれる。")]] if V2 and not MB else []),
        [n("pre", "Conv1d 96→192", "h = self.pre(x0", fam="conv", m=".pre", desc=("x0_" if V2 and not MB else "x0") + " を 192ch に広げる。")],
        *([[pt], [n("ptadd", "h + Transformer(h)", "h = h + self.pre_transformer(", op=T + "add", desc="Transformer の出力に、入力の h を足す残差接続。x0 そのものは書き換えないので、逆変換できる性質は保たれる。")]] if MB else []),
        [core],
        [n("post", "Conv1d 192→96", "stats = self.post(h)", fam="conv", m=".post", desc="m を出す。重みを 0 で初期化するので、学習の始めは恒等変換になる。")],
        [n("ml", "m = stats, logs = 0", "m = stats", to="logs = torch.zeros_like(m)", op=T + "zeros_like", desc="<code>mean_only=True</code> なので拡大はせず、平行移動だけ。logdet は常に 0。")],
        [n("aff", "(x1 − m) · e^−logs", "x1 = (x1 - m)", fam="ff", op=T + "exp", desc="逆変換。logs=0 なので、実質は引き算だけ。") if rev else
         n("aff", "m + x1 · e^logs", "x1 = m + x1", fam="ff", op=T + "exp", desc="順変換。logs=0 なので、実質は足し算だけ。")],
        [n("cat", "torch.cat", "x = torch.cat([x0, x1], 1)", nth=1 if rev else 0, op=T + "cat", desc="変えていない x0 とつなぎ直す。")],
    ])
    fl = flip("flip", "x = flow(" if rev else "x, _ = flow(", f".flows.{i + 1}", occ=0 if rev else 1)
    return n("flow", "Flow⁻¹（逆方向）" if rev else BLOCK, "self.flow(", fam="ff", new="各 Coupling 層に Transformer が入った。" if V2 else f"Transformer の層の数が増えた（4 層 → {NL} 層）。" if SB else "Coupling 層の中身が、WaveNet から Transformer に替わった。" if BV else "", fn=(MODELS, BLOCK + ".forward"), m="flow",
             sub="z_p → z" if rev else "flow · z → z_p", desc="Normalizing Flow。学習時は音声側の z をテキスト側の分布に合わせた <b>z_p</b> に写し、推論時はその逆をたどる。" +
             ("逆方向なので、層を後ろから順に適用する。" if rev else "この変換があるおかげで、単純なガウス分布の事前分布でも複雑な z を表せる。"), cfg="n_flows=4, transformer_flow_type=pre_conv2" if MB else "n_flows=4, transformer_flow_type=pre_conv" if V2 else f"n_flows=4, n_layers_trans_flow={NL}, use_transformer_flow=True" if BV else "n_flows=4", kids=[
        [n("blk", "逆 Coupling + Flip" if rev else "Coupling + Flip", "for flow in reversed(self.flows):" if rev else "for flow in self.flows:", to="x = flow(" if rev else "x, _ = flow(",
           fam="ff", badge="×4", loop=(4, -2 if rev else 2, 2), desc="4 組を繰り返す。" + ("<code>reversed</code> で逆順に回るので、Flip が先に来る。" if rev else ""), kids=[[fl], [cpl]] if rev else [[cpl], [fl]])],
    ])


def sdp(rev, id="dp", where=None, **k):
    """id, where を省くと VITS の呼び方。Bert-VITS2 系では DurationPredictor と並べて使うので、sdp という名前になる"""
    head = [
        [n("det", "torch.detach", "x = torch.detach(x)", op=T + "detach", desc="勾配を切る。継続長の損失が TextEncoder に影響しないようにするため。")],
        [n("pre", f"Conv1d {DP_CH}→{DP_CH}", "x = self.pre(x)", fam="conv", m=".pre", desc="テキスト特徴の入口。")],
        *([[cond("g", "話者ごとに違う話す速さや癖を、長さの予測に反映する。", DP_CH)]] if GC else []),
        [dds("convs", "x = self.convs(x, x_mask)", ".convs", False)],
        [n("proj", f"Conv1d {DP_CH}→{DP_CH}", "x = self.proj(x)", fam="conv", m=".proj", desc="これが以降の Flow すべての条件 g になる。")],
    ]
    if rev:
        at = "z = flow(z, x_mask, g=x"
        body = [
            [n("order", "flows を逆順に", "flows = list(reversed(self.flows))", to="flows = flows[:-2]", op=None, desc="逆順にしたうえで、結果に影響しない ConvFlow（<code>self.flows[1]</code>）を 1 つ飛ばす。コメントの「useless vflow」がこれ。")],
            [n("z", "randn × noise_scale_w", "z = (torch.randn(" if BV else "z = torch.randn(", fam="embedding", op=T + "randn", desc="乱数から始める。<code>noise_scale</code> を 0 にすると、毎回同じ話し方になる。")],
            [n("flows", "Flow⁻¹", "for flow in flows:", nth=1, to=at, fam="router", desc="Flip + ConvFlow を 3 組、その後に Flip と Affine を通す。", kids=[
                [n("rep", "Flip + ConvFlow", at, fam="router", badge="×3", loop=(3, -2, 2), desc="この組を 3 回繰り返す。", kids=[
                    [flip("flip", at, ".flows.8", occ=0)], [conv_flow("cf", at, ".flows.7", True, occ=1)]])],
                [flip("fl", at, ".flows.2", occ=6)],
                [affine("aff", at, ".flows.0", True, occ=7)],
            ])],
            [n("sp", "torch.split → logw", "z0, z1 = torch.split(", to="logw = z0", op=T + "split", desc="2ch のうち 1 つ目を対数継続長 logw として返す。もう 1 つは学習を助けるための追加変数で、捨てる。")],
        ]
    else:
        aq, ap = "z_q, logdet_q = flow(", "z, logdet = flow("
        body = [
            [n("post", "事後側（w → u, z1）", "logdet_tot_q = 0", to="logq = ", fam="embedding",
               desc="MAS が求めた継続長 w は整数なので、そのままでは連続値の Flow で扱えない。0〜1 の端数 <b>u</b> を引いて連続値にし（variational dequantization）、さらに追加変数 <b>z1</b> を足して 2 次元にする（data augmentation）。", kids=[
                [n("hpre", f"Conv1d 1→{DP_CH}", "h_w = self.post_pre(w)", fam="conv", m=".post_pre", desc="正解の継続長 w を特徴にする。")],
                [dds("hconv", "h_w = self.post_convs(", ".post_convs", False)],
                [n("hproj", f"Conv1d {DP_CH}→{DP_CH}", "h_w = self.post_proj(", fam="conv", m=".post_proj", desc="継続長側の条件 h_w。")],
                [n("eq", "torch.randn", "e_q = ", fam="embedding", op=T + "randn", desc="2ch の乱数 e_q。")],
                [n("flows", "post_flows", "for flow in self.post_flows:", to="logdet_tot_q += logdet_q", fam="router", desc="乱数 e_q を、継続長とテキストを条件にして z_q に変換する。", kids=[
                    [affine("aff", aq, ".post_flows.0", False, occ=0)],
                    [n("rep", "ConvFlow + Flip", aq, fam="router", badge="×4", loop=(4, 2, 2, 1), desc="この組を 4 回繰り返す。", kids=[
                        [conv_flow("cf", aq, ".post_flows.1", False, occ=1)], [flip("flip", aq, ".post_flows.2", occ=2)]])]])],
                [n("u", "u = sigmoid(z_u)", "z_u, z1 = torch.split(", to="u = torch.sigmoid(z_u)", fam="embedding", op=T + "sigmoid", desc="0〜1 に収めた端数 u を作る。")],
                [n("z0", "z0 = w − u", "z0 = (w - u)", op=T + "sub", desc="整数 w から端数を引いて連続値にする。")],
                [n("logq", "log q", "logdet_tot_q += torch.sum(", to="logq = ", op=F + "logsigmoid", desc="この事後分布の対数尤度。sigmoid の logdet も足し込む。")],
            ])],
            [n("prior", "事前側（→ ガウス）", "logdet_tot = 0", to="nll = ", fam="router", desc="[log z0, z1] を標準正規分布に写す Flow。推論ではこの Flow を逆にたどる。", kids=[
                [n("log", "Log", "z0, logdet = self.log_flow(", fam="router", fn=(MODULES, "Log.forward"), m=".log_flow", desc="継続長を対数にする Flow。", kids=[
                    [n("l", "log(clamp_min(x))", "y = torch.log(", op=T + "log", desc="0 に近い値は 1e-5 で止める。")],
                    [n("ld", "Σ(−y)", "logdet = torch.sum(-y", op=T + "sum", desc="log の微分は 1/x なので、logdet は −log x の和。")]])],
                [n("cat", "torch.cat", "z = torch.cat([z0, z1], 1)", op=T + "cat", desc="2ch にまとめる。")],
                [n("flows", "flows", "for flow in flows:", to="logdet_tot = logdet_tot + logdet", fam="router", desc="テキスト特徴 x だけを条件にする。推論時に使うのはこちら。", kids=[
                    [affine("aff", ap, ".flows.0", False, occ=0)],
                    [n("rep", "ConvFlow + Flip", ap, fam="router", badge="×4", loop=(4, 2, 2, 1), desc="この組を 4 回繰り返す。", kids=[
                        [conv_flow("cf", ap, ".flows.1", False, occ=1)], [flip("flip", ap, ".flows.2", occ=2)]])]])],
                [n("nll", "負の対数尤度", "nll = ", op=T + "sum", desc="標準正規分布での負の対数尤度から logdet を引く。")],
            ])],
            [n("ret", "nll + logq", "return nll + logq", op=T + "add", desc="継続長の対数尤度の下界（の符号を反転したもの）。これがそのまま損失 l_length になる。")],
        ]
    return n(id, "StochasticDurationPredictor", where or ("logw = self.dp(x_dp, x_mask, g=g, reverse=True" if rev and PP else "logw = self.dp(x, x_mask, g=g, reverse=True" if rev else "l_length = self.dp("), fam="router", fn=(MODELS, "StochasticDurationPredictor.forward"), m="sdp" if BV else "dp", **k,
             sub="reverse=True" if rev else "", desc="音素ごとの長さを<b>確率的に</b>予測する Flow。1 つの値に決め打ちしないので、同じ文でもリズムに揺らぎが出る。" +
             ("推論時は乱数を逆 Flow に通して長さを作る。" if rev else "学習時は、MAS が求めた長さ w の尤度を上げる。"), cfg="n_flows=4, kernel_size=3, p_dropout=0.5", kids=head + body)


def mas():
    each = n("each", "maximum_path_each", "maximum_path_each(", fam="router", fn=(PYX, "maximum_path_each"), desc="1 文ぶんの動的計画法。Cython で書かれていて GIL の外で動く。", kids=[
        [n("dp", "前向き：最大スコア", "for y in range(t_y):", to="value[y, x] += max(v_prev, v_cur)", fam="router", badge="T_y × T_x",
           desc="各フレーム y・音素 x までの最大スコアを求める。「同じ音素にとどまる」か「次の音素に進む」かの 2 択なので、直前の 2 マスの大きい方を足せばよい。到達できないマスは調べないので、図の左下と右上の三角は元の値のまま残る。")],
        [n("bt", "後ろ向き：経路をたどる", "for y in range(t_y - 1, -1, -1):", to="index = index - 1", fam="router", desc="最後の音素から逆にたどり、通ったマスに 1 を立てる。")],
    ])
    jit = ("__" if SB else "") + "maximum_path_jit"
    core = n("c", jit, f"{jit}(path", fam="router", fn=(PYX, jit), sub="numba", new="" if SB else "Cython（core.pyx）から、numba で高速化した Python に書き直された。計算の中身は同じ。",
             desc="動的計画法の本体。<code>numba.jit</code> が機械語に直すので、Python の for 文のままでも速い。バッチの文は順番に処理する。", kids=each["kids"]) if BV else \
        n("c", "maximum_path_c", "maximum_path_c(path", fam="router", fn=(PYX, "maximum_path_c"), sub="Cython", desc="バッチの各文を <code>prange</code> で並列に処理する。", kids=[[each]])
    steps = [
        [n("np", "→ numpy", "neg_cent_np = neg_cent.data.cpu()" if PP else "neg_cent = neg_cent.data.cpu()", op=T + "Tensor.numpy", desc="CPU に移して float32 にする。")],
        [n("len", "系列長", "t_t_max = ", to="t_s_max = ", op=T + "Tensor.sum", desc="マスクの合計から、各文のフレーム数と音素数を求める。")],
        [core],
        [n("back", "→ torch", "from_numpy(path)", op=T + "from_numpy", desc="0/1 の経路をテンソルに戻す。")],
    ]
    path = n("path", "maximum_path", MAX_PATH, fam="router", fn=(MA, "maximum_path"), desc=f"GPU のテンソルを numpy に移して {'numba' if BV else 'Cython'} 版を呼び、結果をテンソルに戻す。", kids=steps)
    if PP:
        path["desc"] = "GPU 用の Super-MAS が使えるときはそれを、使えないときは Cython 版を呼ぶ。今回は CPU で動かしたので Cython 版を通る。"
        path["kids"] = [
            [n("gpu", "Super-MAS を使うか", "if _use_super_mas(neg_cent):", desc="<code>super_monotonic_align</code> が入っていて、テンソルが GPU にあるときだけ <code>True</code>。その場合も、最初の 3 回は Cython 版の答えと照らし合わせ、食い違えば以後は使わない。")],
            [n("cy", "_maximum_path_cython", "return _maximum_path_cython(", fam="router", fn=(MA, "_maximum_path_cython"), sub="Cython 版", desc="大きなバッチを 10 文ずつに分けて処理する。今回は 1 文なので、そのまま次へ渡す。", kids=[
                [n("co", "_maximum_path_core", "return _maximum_path_core(neg_cent, mask, device, dtype)", fam="router", fn=(MA, "_maximum_path_core"), desc="テンソルを numpy に移して Cython 版を呼び、結果をテンソルに戻す。", kids=steps)]])]]
    if MB:
        SMA = "S_monotonic_align.py"
        path = n("path", "maximum_path1 (SMA)", "attn = sma.maximum_path1(", fam="router", fn=(SMA, "maximum_path1"), sub="TorchScript · Cython なし",
                 desc="Super-Monotonic-Align の v1。設定の <code>monotonic_align: sma_v1</code> で選ばれる。行列の向きが [b, T_x, T_y] なので、渡す前と受け取った後に <code>transpose(-1, -2)</code> で入れ替える。", kids=[
            [n("len", "系列長", "x_len = ", to="y_len = ", op=T + "Tensor.sum", desc="マスクの 1 列目と 1 行目の合計から、音素数とフレーム数を求める。")],
            [n("end", "終点に 1 を立てる", "path[b, x_len[b] - 1", desc="最後の音素と最後のフレームのマスは、必ず通るので先に 1 にする。")],
            [n("init", "最初の列を塞ぐ", "logp[:, 1:, 0] = max_neg_val", desc="最初のフレームは最初の音素と決まっているので、それ以外を −10³² にする。この図では、−10³² のマスを残りの最小値の色で表示している。")],
            [n("dp", "前向き：最大スコア", "for ty in range(1, Ty):", to="logp[:, :, ty] += logp_prev_frame_max", fam="router", op=T + "where", badge="T_y 回",
               desc="「同じ音素にとどまる」列と、<code>torch.roll</code> で 1 つずらした「次の音素に進む」列を比べ、大きいほうを足す。音素の方向はまとめて計算するので、繰り返しはフレームの方向だけで済む。")],
            [n("bt", "後ろ向き：経路をたどる", "for ty in range(Ty - 1, 0, -1):", to="path[ty - 1, arange, ids] = 1", fam="router", op=T + "gather", badge="T_y 回", desc="最後の音素から逆にたどる。各フレームで「とどまる（0）」か「1 つ戻る（−1）」かを求め、通ったマスに 1 を立てる。")],
            [n("mask", "マスクして向きを戻す", "path *= attn_mask", to="path = path.permute(1, 2, 0)", op=T + "permute", desc="パディング部分を 0 にして、[b, T_x, T_y] に戻す。")]])
    return n("mas", "Monotonic Alignment Search", "s_p_sq_r = torch.exp(", to="attn = sma.maximum_path1(" if MB else MAX_PATH, fam="router", sub="音素とフレームの対応を探す", new="道筋を探す前に、表に小さなノイズを足すようになった。" if V2 else "",
             desc="どの音声フレームがどの音素にあたるかを、<b>教師データなしで</b>探す。z_p が各音素の事前分布のもとで最も起こりやすくなる、飛ばしも後戻りもない経路を選ぶ。<code>torch.no_grad()</code> の中なので勾配は流れない。", kids=[
        [n("s2", "1/σ² = e^(−2·logs_p)", "s_p_sq_r = ", op=T + "exp", desc="精度（分散の逆数）。")],
        [n("c1", "−½log2π − logs_p", "neg_cent1 = ", op=T + "sum", desc="対数尤度を展開した 1 項目。フレームによらない項。"),
         n("c2", "−½ z_p² / σ²", "neg_cent2 = ", fam="attention", op=T + "matmul", desc="2 項目。行列積 1 回で全ペア（T_y × T_x）を計算する。"),
         n("c3", "z_p · m_p / σ²", "neg_cent3 = ", fam="attention", op=T + "matmul", desc="3 項目。z_p と m_p の積の項。"),
         n("c4", "−½ m_p² / σ²", "neg_cent4 = ", op=T + "sum", desc="4 項目。これもフレームによらない。")],
        [n("sum", "4 項の和 = log N(z_p; m_p, σ)", "neg_cent = neg_cent1", fam="router", op=T + "add", desc="(z−m)² を展開して行列積にまとめたもの。変数名は neg_cent（負の交差エントロピー）で、大きいほど対応が良い。")],
        *([[n("eps", "ノイズ ε", "epsilon = ", op=T + "randn_like", new="VITS2 で追加（Noise Scaled MAS）。" if V2 else "", desc="表の標準偏差 × 乱数 × <code>current_mas_noise_scale</code>。係数は 0.01 から始まり、1 step ごとに 2e-6 ずつ減って 5,000 step で 0 になる。この図は <code>global_step=0</code> の値。")],
           [n("noisy", "neg_cent + ε", "neg_cent = neg_cent + epsilon", fam="router", op=T + "add", new="VITS2 で追加。" if V2 else "", desc="ノイズを足した表で道筋を探す。")]] if NM else []),
        [n("am", "attn_mask", "attn_mask = ", op=T + "unsqueeze", desc="音素とフレームの両方が有効なマスだけを 1 にする。")],
        [path],
    ])


def expand():
    return n("expand", "事前分布をフレーム長に展開", "m_p = torch.matmul(", to="logs_p = torch.matmul(", fam="router", sub="m_p, logs_p : T_x → T_y",
             desc="対応行列 attn を掛けて、音素ごとの平均と標準偏差をフレームの数だけコピーする。", kids=[
        [n("m", "attn @ m_p", "m_p = torch.matmul(", fam="router", op=T + "matmul", desc="attn の各行は 1 か所だけ 1 なので、行列積が「担当する音素の値をコピーする」操作になる。"),
         n("s", "attn @ logs_p", "logs_p = torch.matmul(", fam="router", op=T + "matmul", desc="logs_p も同じように展開する。")]])


def dec(at, train):
    if PI:
        return dec_piper(at, train)
    ch = [512 >> i for i in range(NUP + 1)]
    rates, ks = UPS, [3, 7, 11]
    stages = []
    for i in range(NUP):
        blocks = []
        for j, k in enumerate(ks):
            blocks.append(n(f"rb{j}", f"ResBlock1 k={k}", "xs = self.resblocks[" if j == 0 else "xs += self.resblocks[", occ=i if j == 0 else 2 * i + j - 1,
                            fam="conv", fn=(MODULES, "ResBlock1.forward"), m=f".resblocks.{3 * i + j}", sub="d = 1, 3, 5",
                            desc=f"kernel={k} の残差ブロック。膨張率 1, 3, 5 の畳み込みを順に通す。kernel の違う 3 つを並べて、短い周期と長い周期を同時に見る。", kids=[
                [n("lp", "膨張 Conv の組", "for c1, c2 in zip(", to="x = xt + x", fam="conv", badge="×3", loop=(3, 1, 1), desc="膨張率を 1 → 3 → 5 と変えて 3 回繰り返す。", occ=0, skips=[("in", "add")], kids=[
                    [n("a1", "F.leaky_relu", "xt = F.leaky_relu(x,", fam="ff", op=F + "leaky_relu", desc="負の側は 0.1 倍にする。")],
                    [n("c1", "Conv1d（膨張）", "xt = c1(xt)", fam="conv", m=".convs1.0", desc="膨張率つきの畳み込み。")],
                    [n("a2", "F.leaky_relu", "xt = F.leaky_relu(xt,", fam="ff", op=F + "leaky_relu", desc="2 回目の活性化。")],
                    [n("c2", "Conv1d（d=1）", "xt = c2(xt)", fam="conv", m=".convs2.0", desc="膨張率 1 の畳み込み。")],
                    [n("add", "xt + x", "x = xt + x", op=T + "add", desc="残差接続。")],
                ])]]))
        stages.append([n(f"s{i}", f"Upsample {i + 1}", "x = F.leaky_relu(x, modules.LRELU_SLOPE)", to="x = xs / self.num_kernels", fam="conv", badge=f"×{rates[i]}", occ=i, stage=(i, NUP), sub=f"{ch[i]} → {ch[i + 1]}ch",
                         desc=f"時間を {rates[i]} 倍に伸ばし、チャネルを {ch[i]} → {ch[i + 1]} に減らす。{NUP} 段の合計は {'×'.join(map(str, rates))} = {HOP} 倍で、<code>hop_length</code> と一致する。", kids=[
            [n("act", "F.leaky_relu", "x = F.leaky_relu(x, modules.LRELU_SLOPE)", fam="ff", op=F + "leaky_relu", desc="負の側は 0.1 倍。")],
            [n("up", "ConvTranspose1d", "x = self.ups[i](x)", fam="conv", m=f".ups.{i}", sub=f"stride={rates[i]}", desc=f"転置畳み込みで時間を {rates[i]} 倍に伸ばす。")],
            blocks,
            [n("mean", "3 つの平均", "x = xs / self.num_kernels", op=T + "div", desc="Multi-Receptive Field Fusion。3 つの ResBlock の和を 3 で割る。")],
        ])])
    if IS:
        for (st,) in stages:
            st["desc"] = st["desc"].split(f"{NUP} 段の合計")[0] + "2 段の合計は 4×4 = 16 倍。残りの 16 倍は、学習する重みのない iSTFT（4 倍）と PQMF（4 倍）が受け持つ。"
        return n("dec", "Multiband_iSTFT_Generator", at, fam="conv", fn=(MODELS, "Multiband_iSTFT_Generator.forward"), m="dec", main="o", sub="dec · z → 4 帯域 → 波形",
                 desc="潜在変数 z から音声波形を作るデコーダ。HiFi-GAN の後半 2 段を、iSTFT と PQMF に置き換えて軽くしてある。" + (f"学習時は 32 フレーム（{SEG} サンプル）だけを生成する。" if train else "推論時は全フレームを一度に生成する。"),
                 cfg="upsample_rates=[4,4], subbands=4, gen_istft_n_fft=16, gen_istft_hop_size=4", kids=[
            [n("pre", "Conv1d 192→512", "x = self.conv_pre(x)", fam="conv", m=".conv_pre", desc="z を 512ch に広げる入口。kernel=7、重み正規化つき。")], *stages, *dec_istft(at, train)])
    return n("dec", "Generator (HiFi-GAN)", at, fam="conv", fn=(MODELS, "Generator.forward"), m="dec", sub="dec · z → 波形",
             desc="潜在変数 z から音声波形を作るデコーダ。HiFi-GAN V1 の Generator と同じ構成。" + ("44.1 kHz の音声に合わせて、時間を伸ばす段が 1 つ増えている。" if BV else "") + (f"学習時は 32 フレーム（{SEG} サンプル）だけを生成する。" if train else "推論時は全フレームを一度に生成する。"),
             cfg=f"upsample_rates={UPS}, upsample_kernel_sizes={UP_K}, resblock_kernel_sizes=[3, 7, 11]".replace(", ", ",").replace(",u", ", u").replace(",r", ", r"),
             new="サンプリング周波数が 22.05 kHz から 44.1 kHz に上がり、伸ばす段が 4 段から 5 段に増えた。" if BV and not SB else "", kids=[
        [n("pre", "Conv1d 192→512", "x = self.conv_pre(x)", fam="conv", m=".conv_pre", desc="z を 512ch に広げる入口。kernel=7。")],
        *([[cond("g", "", 512, False)]] if BV else []),
        *stages,
        [n("act", "F.leaky_relu", "x = F.leaky_relu(x)", fam="ff", op=F + "leaky_relu", desc="ここだけ傾きを指定していないので、既定値の 0.01 になる。")],
        [n("post", f"Conv1d {ch[-1]}→1", "x = self.conv_post(x)", fam="conv", m=".conv_post", desc="1ch の波形にする。バイアスなし。")],
        [n("tanh", "torch.tanh", "x = torch.tanh(x)", fam="output", op=T + "tanh", desc="−1〜1 に収める。これが音声波形。")],
    ])


def film(id, at, m, call, ch):
    """FiLM: 話者ベクトル g から倍率とずらしを作って掛ける（PiperPlus）"""
    return n(id, "FiLM（話者 g）", at, fam="embedding", fn=(GEN, "MBiSTFTGenerator._apply_film"), m=m, call=call, sub=f"Conv1d 512→{2 * ch}", kids=[
        [n("sp", "split", "scale_raw, shift = scale_shift.split(", op=T + "split", desc=f"{2 * ch}ch を、倍率のもと {ch}ch とずらし {ch}ch に分ける。")],
        [n("sc", "倍率 = sigmoid + 0.5", "scale = torch.sigmoid(scale_raw) + 0.5", op=T + "sigmoid", desc="倍率を 0.5〜1.5 に収める。0 にはならないので、チャネルが完全に消えることはない。")],
        [n("ap", "x · scale + shift", "return x * scale + shift", op=T + "mul", desc="チャネルごとに倍率を掛けて、ずらす。全部の時刻に同じ値が使われる。")]],
        desc=f"1×1 の Conv1d で g から倍率とずらしの 2 組（{ch}ch × 2）を作り、特徴に掛けて足す（Feature-wise Linear Modulation）。")


def dec_piper(at, train):
    """Piper / PiperPlus の Generator。どちらも ResBlock2 を使い、256ch から始まる"""
    ch, dil = [256 >> i for i in range(NUP + 1)], ((3, 1, 2), (5, 2, 6), (7, 3, 12))
    plus, stages = "xs = xs + resblock(x)" if PP else "xs += resblock(x)", []
    for i in range(NUP):
        blocks = [n(f"rb{j}", f"ResBlock2 k={k}", "xs = resblock(x)" if j == 0 else plus, occ=i if j == 0 else 2 * i + j - 1, fam="conv", fn=(MODULES, "ResBlock2.forward"), m=f".resblocks.{3 * i + j}", sub=f"d = {a}, {b}",
                    init=["self.resblocks.append("], desc=f"kernel={k} の残差ブロック。膨張率 {a} と {b} の畳み込みを 1 つずつ通すだけの軽い形。", kids=[
                    [n("lp", "膨張 Conv", "for c in self.convs:", to="x = xt + x", fam="conv", badge="×2", loop=(2, 1, 1), desc=f"膨張率を {a} → {b} と変えて 2 回繰り返す。", skips=[("in", "add")], kids=[
                        [n("a1", "F.leaky_relu", "xt = F.leaky_relu(x,", fam="ff", op=F + "leaky_relu", desc="負の側は 0.1 倍にする。")],
                        [n("c1", "Conv1d（膨張）", "xt = c(xt)", fam="conv", m=".convs.0", desc="膨張率つきの畳み込み。")],
                        [n("add", "xt + x", "x = xt + x", op=T + "add", desc="残差接続。")]])]]) for j, (k, a, b) in enumerate(dil)]
        stages.append([n(f"s{i}", f"Upsample {i + 1}", "x = F.leaky_relu(x, modules.LRELU_SLOPE)", to=f"x = self._apply_film(x, self.cond_layers[i](g))" if PP else "x = xs / self.num_kernels", fam="conv", badge=f"×{UPS[i]}", occ=i, stage=(i, NUP), sub=f"{ch[i]} → {ch[i + 1]}ch",
                         desc=f"時間を {UPS[i]} 倍に伸ばし、チャネルを {ch[i]} → {ch[i + 1]} に減らす。" + ("2 段の合計は 4×4 = 16 倍。残りの 16 倍は、学習する重みのない iSTFT（4 倍）と PQMF（4 倍）が受け持つ。" if PP else f"3 段の合計は 8×8×4 = {HOP} 倍で、<code>hop_length</code> と一致する。"), kids=[
            [n("act", "F.leaky_relu", "x = F.leaky_relu(x, modules.LRELU_SLOPE)", fam="ff", op=F + "leaky_relu", desc="負の側は 0.1 倍。")],
            [n("up", "ConvTranspose1d", "x = self.ups[i](x)", fam="conv", m=f".ups.{i}", sub=f"stride={UPS[i]}", desc=f"転置畳み込みで時間を {UPS[i]} 倍に伸ばす。")],
            blocks,
            [n("mean", "3 つの平均", "x = xs / self.num_kernels", op=T + "div", desc="Multi-Receptive Field Fusion。3 つの ResBlock の和を 3 で割る。")],
            *([[film("film", "x = self._apply_film(x, self.cond_layers[i](g))", f".cond_layers.{i}", i + 1, ch[i + 1])]] if PP else [])])])
    pre = [n("pre", "Conv1d 192→256", "x = self.conv_pre(x)", fam="conv", m=".conv_pre", desc="z を 256ch に広げる入口。kernel=7。")]
    size = f"学習時は 32 フレーム（{SEG} サンプル）だけを生成する。" if train else "推論時は全フレームを一度に生成する。"
    act = lambda nth, d: [n("act", "F.leaky_relu", "x = F.leaky_relu(x, modules.LRELU_SLOPE)" if PP else "x = F.leaky_relu(x)", nth=nth, fam="ff", op=F + "leaky_relu", desc=d)]
    if not PP:
        return n("dec", "Generator (HiFi-GAN)", at, fam="conv", fn=(GEN, "Generator.forward"), m="dec", sub="dec · z → 波形", desc="潜在変数 z から音声波形を作るデコーダ。HiFi-GAN V3 の Generator と同じ構成（ResBlock2、256ch、3 段）。" + size,
                 cfg=f"upsample_rates={UPS}, upsample_kernel_sizes={UP_K}, upsample_initial_channel=256, resblock=\"2\"", kids=[
            pre, *stages, act(0, "ここだけ傾きを指定していないので、既定値の 0.01 になる。"),
            [n("post", f"Conv1d {ch[-1]}→1", "x = self.conv_post(x)", fam="conv", m=".conv_post", desc="1ch の波形にする。バイアスなし。")],
            [n("tanh", "torch.tanh", "x = torch.tanh(x)", fam="output", op=T + "tanh", desc="−1〜1 に収める。これが音声波形。")]])
    SO = D + "stft_onnx.py"
    return n("dec", "MBiSTFTGenerator", at, fam="conv", fn=(GEN, "MBiSTFTGenerator.forward"), m="dec", main="o", sub="dec · z → 4 帯域 → 波形", desc="潜在変数 z から音声波形を作るデコーダ。MB-iSTFT-VITS2 と同じ作りで、伸ばす段は 2 段だけにし、残りを iSTFT と PQMF に任せる。" + size,
             cfg="upsample_rates=[4,4], upsample_initial_channel=256, resblock=\"2\", subbands=4, n_fft=16, hop_length=4", kids=[
        pre, [film("film", "x = self._apply_film(x, self.cond(g))", ".cond", 0, 256)], *stages, act(1, "負の側は 0.1 倍にする。"),
        [n("post", "Conv1d 64→72", "x = self.subband_conv_post(x)", fam="conv", m=".subband_conv_post", desc="4 帯域 × (16 + 2) = 72ch を出す。kernel=7。")],
        [n("rs", "reshape → 4 帯域", "x = x.reshape(B, self.subbands, self.n_fft + 2, T_frames)", op=T + "Tensor.reshape", desc="[b, 72, t] を [b, 4, 18, t] に分ける。18 個のうち前半 9 個が振幅、後半 9 個が位相になる。")],
        [n("spec", "振幅 = exp", "mag = torch.exp(", fam="output", op=T + "exp", desc="指数関数で必ず正にする。n_fft=16 なので、周波数は 16 / 2 + 1 = 9 個。"),
         n("phase", "位相 = π·sin", "phase = torch.sin(", fam="output", op=T + "sin", desc="−π〜π に収める。")],
        [n("fl", "帯域をバッチに並べる", "mag = mag.reshape(", to="phase = phase.reshape(", op=T + "Tensor.reshape", desc="[b, 4, 9, t] を [b·4, 9, t] にして、4 帯域をまとめて変換する。")],
        [n("istft", "OnnxISTFT", "sub_wav = self.istft(mag, phase)", fam="conv", fn=(SO, "OnnxISTFT.forward"), m=".istft", sub="振幅と位相 → 波形", desc="逆短時間フーリエ変換を、重みの決まった転置畳み込み 1 回で計算する。<code>torch.istft</code> は ONNX に書き出せないので、この形にしている。", cfg="n_fft=16, hop_length=4", kids=[
            [n("re", "実部 = 振幅 · cos", "real = magnitude * torch.cos(phase)", op=T + "cos", desc="複素数の実部。"), n("im", "虚部 = 振幅 · sin", "imag = magnitude * torch.sin(phase)", op=T + "sin", desc="複素数の虚部。")],
            [n("cat", "torch.cat", "combined = torch.cat([real, imag], dim=1)", op=T + "cat", desc="実部と虚部をチャネル方向につないで 18ch にする。")],
            [n("ct", "conv_transpose1d", "waveform = F.conv_transpose1d(", fam="conv", op=F + "conv_transpose1d", init=["self.register_buffer(\"inverse_basis\""], sub="stride=4", desc="カーネルは、逆フーリエ変換の行列に Hann 窓を掛けたもの（18 × 16、固定値）。4 サンプルずつずらして足すことが、そのまま重ね合わせになる。")]])],
        [n("rs2", "帯域の軸を戻し、端を切る", "subbands_signal = sub_wav.reshape(", to="subbands_signal = subbands_signal[..., :expected_sub_T]", op=T + "Tensor.reshape", desc="[b, 4, t] に戻し、転置畳み込みで余分に伸びた後ろの 12 サンプルを切り落とす。学習では、この帯域ごとの波形を損失にも使う。")],
        [n("pqmf", "PQMF.synthesis", "fullband = self.pqmf.synthesis(", fam="conv", fn=(GEN, "PQMF.synthesis"), m=".pqmf", sub="4 帯域 → 1 本の波形", desc="4 つの帯域の波形を、1 本の音声波形に合成する。フィルタは学習しない固定の値。", cfg="subbands=4, taps=62, cutoff_ratio=0.142, beta=9.0", kids=[
            [n("up", "conv_transpose1d", "x = F.conv_transpose1d(", fam="conv", op=F + "conv_transpose1d", sub="stride=4", desc="値と値の間に 0 を 3 つずつ挟み、長さを 4 倍にする。0 を挟むと音が小さくなる分、4 倍して補う。")],
            [n("pad", "ConstantPad1d", "x = self.pad(x)", m=".pad", desc="両端に 0 を 31 個ずつ足し、フィルタを掛けた後の長さを保つ。")],
            [n("syn", "conv1d（合成フィルタ）", "x = F.conv1d(x, self.synthesis_filter.permute(1, 0, 2))", fam="conv", op=F + "conv1d", init=["synthesis_filter[k, 0] ="], desc="帯域ごとに決まった 63 点のフィルタを掛けて足し合わせる。この図の重みは、帯域の継ぎ目の打ち消しに不具合があった古いフィルタの値を持っている（コードのコメントの HISTORY を参照）。")]])]])


def pqmf_synth(at):
    return n("pqmf", "PQMF.synthesis", at, fam="conv", fn=("pqmf.py", "PQMF.synthesis"), sub="4 帯域 → 1 本の波形", desc="4 つの帯域の波形を、1 本の音声波形に合成する。フィルタは学習しない固定の値で、<code>forward</code> のたびに <code>PQMF(x.device)</code> を作っている。", cfg="subbands=4, taps=62, cutoff_ratio=0.15, beta=9.0", kids=[
        [n("up", "conv_transpose1d", "x = F.conv_transpose1d(x, self.updown_filter", fam="conv", op=F + "conv_transpose1d", sub="stride=4", desc="値と値の間に 0 を 3 つずつ挟み、長さを 4 倍にする。0 を挟むと音が小さくなる分、4 倍して補う。")],
        [n("syn", "conv1d（合成フィルタ）", "return F.conv1d(self.pad_fn(x), self.synthesis_filter)", fam="conv", op=F + "conv1d", init=["h_synthesis = np", "h_synthesis[k] =", "synthesis_filter = "], desc="帯域ごとに決まった 63 点のフィルタを掛けて足し合わせる。余分な高さの成分が消え、4 つの帯域が元の高さに戻る。")]])


def dec_istft(at, train):
    """MB-iSTFT の Generator。伸ばす段の後で iSTFT と PQMF を使う"""
    ret = lambda r, lab, at_, desc: n(r, lab, at_, desc=desc)
    return [
        [n("act", "F.leaky_relu", "x = F.leaky_relu(x)", fam="ff", op=F + "leaky_relu", desc="ここだけ傾きを指定していないので、既定値の 0.01 になる。")],
        [n("pad", "ReflectionPad1d((1, 0))", "x = self.reflection_pad(x)", m=".reflection_pad", op=T + "nn.ReflectionPad1d", desc="左端に 1 フレーム足す。iSTFT は N フレームから (N − 1) × hop サンプルを作るので、1 つ多く要る。")],
        [n("post", "Conv1d 128→72", "x = self.subband_conv_post(x)", fam="conv", m=".subband_conv_post", desc="4 帯域 × (16 + 2) = 72ch を出す。重み正規化つき、kernel=7。")],
        [n("rs", "reshape → 4 帯域", "x = torch.reshape(x, (x.shape[0], self.subbands", op=T + "reshape", desc="[b, 72, t] を [b, 4, 18, t] に分ける。18 個のうち前半 9 個が振幅、後半 9 個が位相になる。")],
        [n("spec", "振幅 = exp", "spec = torch.exp(", fam="output", op=T + "exp", desc="指数関数で必ず正にする。n_fft=16 なので、周波数は 16 / 2 + 1 = 9 個。"),
         n("phase", "位相 = π·sin", "phase = math.pi * torch.sin(", fam="output", op=T + "sin", desc="−π〜π に収める。")],
        [n("istft", "TorchSTFT.inverse", "y_mb_hat = stft.inverse(", fam="conv", fn=("stft.py", "TorchSTFT.inverse"), m=None if MI else ".stft", sub="振幅と位相 → 波形", desc="4 帯域をバッチ方向に並べ、まとめて逆短時間フーリエ変換する。学習する重みはない。", cfg="filter_length=16, hop_length=4, win_length=16", kids=[
            [n("is", "torch.istft", "inverse_transform = torch.istft(", fam="conv", op=T + "istft", desc="振幅と位相から複素数 <code>magnitude·e^(i·phase)</code> を作り、フレームごとに波形へ戻して重ね合わせる。1 フレームあたり 4 サンプル進む。")],
            [n("un", "unsqueeze", "return inverse_transform.unsqueeze(-2)", op=T + "unsqueeze", desc=("同じファイルにある別の実装（conv_transpose1d）" if MI else "ONNX 用の実装（conv_transpose1d）") + "と形をそろえる。")]])],
        [n("rs2", "帯域の軸を戻す", "y_mb_hat = torch.reshape(y_mb_hat", to="y_mb_hat = y_mb_hat.squeeze(-2)", op=T + "reshape", desc="[b·4, 1, t] を [b, 4, t] に戻す。この <code>y_mb_hat</code> は、学習では帯域ごとの損失にも使う。")],
        [pqmf_synth("y_g_hat = pqmf.synthesis(")],
    ]


def net_d(at, call):
    loop, conv = ("for layer in self.convs:", "x = layer(x)") if BV else ("for l in self.convs:", "x = l(x)")
    pair = dict(to="y_d_g, fmap_g = d(y_hat)", call=call, alt=["本物 y", "生成 ŷ"])
    ds = n("s", "DiscriminatorS", "y_d_r, fmap_r = d(y)", **pair, fam="output", fn=(MODELS, "DiscriminatorS.forward"), m=".discriminators.0", sub="波形をそのまま見る",
           desc="1 次元のまま波形を見る識別器。大きな kernel とグループ化畳み込みを使う。", kids=[
        [n("lp", "Conv 層", loop, to="fmap.append(x)", fam="conv", badge="×6", loop=(6, 1, 1), desc="チャネルは 1→16→64→256→1024→1024→1024。途中の出力 fmap は feature matching 損失に使う。", kids=[
            [n("c", "Conv1d", conv, fam="conv", m=".convs.0", desc="重み正規化つき畳み込み。")],
            [n("a", "F.leaky_relu", "x = F.leaky_relu(", fam="ff", op=F + "leaky_relu", desc="活性化。")]])],
        [n("post", "Conv1d 1024→1", "x = self.conv_post(x)", fam="conv", m=".conv_post", desc="本物らしさのスコアを出す。")],
        [n("fl", "torch.flatten", "x = torch.flatten(", op=T + "flatten", desc="1 列に並べる。")],
    ])
    dp = n("p", "DiscriminatorP", "y_d_r, fmap_r = d(y)", **pair, loop=(5, 1, 1, 1), fam="output", fn=(MODELS, "DiscriminatorP.forward"), m=".discriminators.1", badge="×5", sub="周期 2, 3, 5, 7, 11",
           desc="波形を周期 p ごとに折り返して 2 次元にし、周期的な構造を見る識別器。p を互いに素な 2, 3, 5, 7, 11 にして 5 つ使う。1 回目が p=2、5 回目が p=11。", kids=[
        [n("view", "view → 2 次元", "x = x.view(", op=T + "Tensor.view", desc="[b, 1, t] → [b, 1, t/p, p]。p で割り切れないときは、先に reflect パディングする。")],
        [n("lp", "Conv 層", loop, to="fmap.append(x)", fam="conv", badge="×5", loop=(5, 1, 1), desc="kernel は (5, 1) で、同じ位相のサンプルだけを見る。チャネルは 1→32→128→512→1024→1024。", kids=[
            [n("c", "Conv2d", conv, fam="conv", m=".convs.0", desc="重み正規化つきの 2 次元畳み込み。")],
            [n("a", "F.leaky_relu", "x = F.leaky_relu(", fam="ff", op=F + "leaky_relu", desc="活性化。")]])],
        [n("post", "Conv2d 1024→1", "x = self.conv_post(x)", fam="conv", m=".conv_post", desc="本物らしさのスコアを出す。")],
        [n("fl", "torch.flatten", "x = torch.flatten(", op=T + "flatten", desc="1 列に並べる。")],
    ])
    return n("net_d", "MultiPeriodDiscriminator", at, fam="output", fn=(MODELS, "MultiPeriodDiscriminator.forward"), m="net_d", call=call, init=["self.model_d ="] if PI else None, sub="識別器 6 個",
             desc="本物の音声と生成した音声を見分ける識別器。DiscriminatorS 1 個と DiscriminatorP 5 個の計 6 個。", kids=[[ds, dp]])


def dp_v2(at, **k):
    """決まった長さを 1 つ予測する DurationPredictor"""
    act = lambda i: [[n(f"r{i}", "torch.relu", "x = torch.relu(x)", nth=i - 1, fam="ff", op=T + "relu", desc="負の値を 0 にする。")],
                     [layer_norm(f"n{i}", "LayerNorm", f"x = self.norm_{i}(x)", f".norm_{i}", "チャネル方向の LayerNorm。")],
                     [n(f"d{i}", "Dropout", "x = self.drop(x)", nth=i - 1, m=".drop", desc="確率 0.5。学習のときだけ働く。")]]
    return n("dp", "DurationPredictor", at, fam="router", fn=(MODELS, "DurationPredictor.forward"), m="dp", sub="畳み込み 2 層", **k,
             new="" if BV else "VITS は乱数を使う Flow（StochasticDurationPredictor）だったが、VITS2 は畳み込み 2 層の単純な予測器を、継続長の識別器と競わせて学習する。論文と違う点が 2 つある。論文では入力に乱数も加えるが、この実装では加えない。また、論文では予測器を最後に別に学習するが、この実装ではほかの部分と同時に学習する。",
             desc="音素ごとの対数継続長を 1 つの値で予測する。", cfg="filter_channels=256, kernel_size=3, p_dropout=0.5", kids=[
        [n("det", "torch.detach", "x = torch.detach(x)", op=T + "detach", desc="勾配を切る。継続長の損失が TextEncoder に影響しないようにするため。")],
        *([[cond("g", "話者ごとに違う話す速さを、長さの予測に反映する。")]] if BV else []),
        [n("c1", "Conv1d 192→256", "x = self.conv_1(", fam="conv", m=".conv_1", desc="kernel=3 で前後の音素も見る。")], *act(1),
        [n("c2", "Conv1d 256→256", "x = self.conv_2(", fam="conv", m=".conv_2", desc="もう一度、前後の音素を見る。")], *act(2),
        [n("proj", "Conv1d 256→1", "x = self.proj(", fam="conv", m=".proj", desc="音素ごとに 1 つの値（対数継続長）にする。")],
        [n("mask", "x × mask", "return x * x_mask", op=T + "mul", desc="パディング部分を 0 にする。")]])


DDISC = "DurationDiscriminator" if ML else "DurationDiscriminator2" if MB else "DurationDiscriminatorV2"


def net_dur(at, call):
    act = lambda i, nm, nth: [[n(f"r{i}", "torch.relu", "x = torch.relu(x)", nth=nth, fam="ff", op=T + "relu", desc="負の値を 0 にする。")],
                              [layer_norm(f"n{i}", "LayerNorm", f"x = self.{nm}(x)", f".{nm}", "チャネル方向の LayerNorm。")],
                              *([[n(f"d{i}", "Dropout", "x = self.drop(x)", nth=nth, m=".drop", desc="確率 0.1。")]] if ML else [])]
    prob = n("prob", "forward_probability", "output_prob = self.forward_probability(", fam="output", fn=(MODELS, DDISC + ".forward_probability"), desc="テキストの特徴と長さを合わせて見て、音素ごとに 0〜1 のスコアを出す。", kids=[
        [n("dur", "Conv1d 1→192", "dur = self.dur_proj(dur)", fam="conv", m=".dur_proj", desc="長さ（対数）を 192ch に広げる。")],
        [n("cat", "torch.cat", "x = torch.cat([x, dur]", op=T + "cat", desc="テキストの特徴と合わせて 384ch にする。")],
        [n("c1", "Conv1d 384→192", "x = self.pre_out_conv_1(", fam="conv", m=".pre_out_conv_1", desc="2 つの情報を混ぜる。kernel=3。")], *act(1, "pre_out_norm_1", 0),
        [n("c2", "Conv1d 192→192", "x = self.pre_out_conv_2(", fam="conv", m=".pre_out_conv_2", desc="もう一度、前後の音素を見る。")], *act(2, "pre_out_norm_2", 1),
        [n("tr", "transpose", "x = x.transpose(1, 2)", op=T + "transpose", desc="Linear に渡すため、チャネルを最後の軸へ移す。")],
        [n("out", "Linear → Sigmoid", "output_prob = self.output_layer(x)", fam="output", m=".output_layer", op=T + "sigmoid", desc="192 個の値を 1 つにまとめ、0〜1 に収める。")]])
    return n("net_dur", DDISC, at, fam="output", fn=(MODELS, DDISC + ".forward"), m="net_dur_disc", call=call, sub="長さが本物らしいか",
             new="VITS2 で追加。論文の「敵対的学習による継続長予測」にあたる。", desc="音素の長さの並びが、実際の音声から測ったものか、予測したものかを見分ける識別器。", cfg="in_channels=192, filter_channels=192, kernel_size=3", kids=[
        [n("det", "torch.detach", "x = torch.detach(x)", op=T + "detach", desc="TextEncoder へ勾配を流さない。")],
        [n("c1", "Conv1d 192→192", "x = self.conv_1(", fam="conv", m=".conv_1", desc="テキストの特徴を読む。kernel=3。")], *act(1, "norm_1", 0),
        [n("c2", "Conv1d 192→192", "x = self.conv_2(", fam="conv", m=".conv_2", desc="もう一度、前後の音素を見る。")], *act(2, "norm_2", 1),
        [n("each", "長さごとの採点", "for dur in [dur_r, dur_hat]:", to="output_probs.append(", fam="output", badge="×2", loop=(2, 0, 1), desc="同じテキストの特徴に、実際の長さと予測した長さを順に組み合わせて採点する。", kids=[[prob]])]])


def dur_train():
    return n("dur", "継続長の学習", "w = attn.sum(2)", to="l_length = torch.sum((logw - logw_)", fam="router", sub="w → l_length", main="l_length", new="予測器が単純になり、代わりに識別器との競争で自然さを学ぶ（右の「識別器の更新」を参照）。",
             desc="MAS が求めた各音素のフレーム数を正解として、DurationPredictor を学習する。", kids=[
        [n("w", "w = attn.sum(2)", "w = attn.sum(2)", op=T + "Tensor.sum", desc="経路の縦の合計 = 各音素が担当するフレーム数。")],
        [n("logw", "log(w)：正解", "logw_ = torch.log(w + 1e-6)", nth=0 if MI else 1, op=T + "log", desc="正解の長さを対数にする。"), dp_v2("logw = self.dp(x, x_mask, g=g)")],
        [n("ll", "二乗誤差", "l_length = torch.sum((logw - logw_)", op=T + "sum", desc="予測と正解の差の 2 乗を、音素数で割って平均する。")]])


def disc_loss(at, call, loops):
    body = [[n("r", "(1 − D(y))²", "r_loss = ", op=T + "mean", desc="本物のスコアを 1 に近づける。"), n("g", "D(ŷ)²", "g_loss = ", op=T + "mean", desc="偽物のスコアを 0 に近づける。")],
            [n("sum", "loss に足す", "loss += ", op=T + "add", desc="識別器 6 個の損失を合計する。" if loops > 1 else "識別器は 1 個なので、足すのは 1 回だけ。")]]
    return n("loss", "discriminator_loss", at, fam="output", fn=(LOSSES, "discriminator_loss"), call=call, desc="Least Squares GAN の損失。", kids=[
        [n("each", "識別器ごとの損失", "for dr, dg in zip(", to="loss += ", fam="output", badge="×6", loop=(6, 1, 1), desc="1 回目が DiscriminatorS、2〜6 回目が DiscriminatorP（p=2, 3, 5, 7, 11）。", kids=body)]] if loops > 1 else body)


# =====================================================================
#  Bert-VITS2 / Style-Bert-VITS2 だけにあるもの
# =====================================================================
def bert():
    """BERT の特徴を作る関数。get_bert_feature（Bert-VITS2）/ extract_bert_feature（Style-Bert-VITS2）"""
    T_C, MAX = len(TRACE["utt"]["tok"]), "len(word2phone)"
    lm = dict(badge="12 層", label="BERT base") if ML else dict(badge="24 層", label="DeBERTa V2 large")
    return n("bert", "英語 BERT" if ML else "日本語 BERT", "inputs = tokenizer(text", to="return phone_level_feature.T", fam="attention", sub="文 → 音素ごとの特徴", main="return",
             new="" if SB else "名前のとおり、BERT の特徴を入力に加えた。VITS2 のページのモデルは、音素だけを見ていた。",
             desc=("英語の BERT base（<code>bert-base-uncased</code>、単語単位）で文を読み、後ろから 3 番目の隠れ状態を取り出す。" + "学習では、最初に読んだときの結果を <code>.bert.pt</code> に保存し、次からはそれを使う。BERT の重みは学習しない。") if ML else "日本語の DeBERTa V2 large（<code>ku-nlp/deberta-v2-large-japanese-char-wwm</code>、文字単位）で文を読み、後ろから 3 番目の隠れ状態を取り出す。" +
             "学習では、前処理の <code>bert_gen.py</code> が先に全文を計算してファイルに保存しておく。BERT の重みは学習しない。", kids=[
        [n("tok", "tokenizer", "inputs = tokenizer(text", fam="embedding", ret="tok", desc="文を単語に区切って番号にする。長い単語や珍しい単語は、さらに細かく分かれることがある。先頭に [CLS]、末尾に [SEP] が付く。" if ML else "文を 1 文字ずつ区切って番号にする。先頭に [CLS]、末尾に [SEP] が付く。")],
        [n("lm", lm["label"], "res = model(**inputs" if SB or ML else "res = models[device](**inputs", fam="attention", m="bert", ret="bert", badge=lm["badge"],
           desc="Hugging Face の transformers のモデルをそのまま呼ぶ。中身はこのリポジトリのコードではないので、この図では開けない。<code>torch.no_grad()</code> の中なので勾配は流れない。", op=None)],
        [n("pick", "hidden_states[-3]", 'res = torch.cat(res["hidden_states"]', op=T + "cat", desc=f"隠れ状態は、入力の埋め込みと {12 if ML else 24} 層の出力で計 {13 if ML else 25} 個ある。<code>[-3:-2]</code> で取れるのは 1 個だけなので、<code>torch.cat</code> は何もつながない。")],
        [n("rep", "音素の数だけ繰り返す", f"for i in range({MAX}):", to="phone_level_feature.append(", op=T + "Tensor.repeat", fam="router", badge=f"×{T_C} {'単語' if ML else '文字'}", loop=(T_C, 0, 1),
           desc=f"<code>word2ph</code> は、{'単語' if ML else '文字'}ごとの音素数。<code>add_blank</code> で空白を挟むので 2 倍にし、先頭だけさらに 1 を足してある。")],
        [n("cat", "torch.cat", "phone_level_feature = torch.cat(", op=T + "cat", desc="全部の単語の分を" + "時間方向につなぐ。長さは T_x になる。" if ML else "全部の文字の分を時間方向につなぐ。長さは T_x になる。")],
        [n("t", "転置", "return phone_level_feature.T", op=T + "t", desc=f"[T_x, {768 if ML else 1024}] → [{768 if ML else 1024}, T_x]。Conv1d に渡せる並びにする。")]])


def style(train):
    if train:
        return n("style", "スタイルベクトルを作る", "return inference(wav_path)", fam="embedding", sub="録音 → 256 次元", new="Style-Bert-VITS2 で追加。話し方を 256 次元のベクトルで表す。",
                 desc="話者を見分けるための学習済みモデル（<code>pyannote/wespeaker-voxceleb-resnet34-LM</code>）に録音を入れ、その出力をそのままスタイルベクトルとして使う。前処理の <code>style_gen.py</code> が録音ごとに計算して <code>.npy</code> に保存する。")
    return n("style", "スタイルを選ぶ", "mean = self.style_vectors[0]", to="return style_vec", fam="embedding", sub=f"{TRACE['utt']['style']} を強さ 1 で", main="return",
             new="Style-Bert-VITS2 で追加。話し方を名前と強さで指定できる。", desc="<code>style_vectors.npy</code> には、スタイルごとの平均ベクトルが入っている。0 番が平均（Neutral）。", kids=[
        [n("mean", "平均のスタイル", "mean = self.style_vectors[0]", desc="0 番のベクトルを基準にする。"), n("vec", "選んだスタイル", "style_vec = self.style_vectors[style_id]", desc="スタイルの番号で表から引く。")],
        [n("mix", "平均 + 差 × 強さ", "style_vec = mean + (style_vec - mean) * weight", op=T + "add", desc="<code>weight</code> が 0 なら平均、1 なら選んだスタイルそのもの、1 より大きければ誇張になる。")]])


def spk():
    return n("spk", "話者の埋め込み", "g = self.emb_g(sid)", fam="embedding", m="emb_g", sub="話者 ID → g",
             new="" if SB else "複数の話者を扱えるようになった。VITS2 のページのモデルは話者が 1 人で、この処理がなかった。",
             desc=f"話者の番号を {G_CH} 次元のベクトルにする。この g は enc_p、enc_q、flow、sdp、dp、dec のすべてに渡る（図では線を省いた）。")


def net_dur_bv(at, to, call):
    act = lambda i, nth: [[n(f"r{i}", "torch.relu", "x = torch.relu(x)", nth=nth, fam="ff", op=T + "relu", desc="負の値を 0 にする。")],
                          [layer_norm(f"n{i}", "LayerNorm", f"x = self.norm_{i}(x)", f".norm_{i}", "チャネル方向の LayerNorm。")],
                          [n(f"d{i}", "Dropout", "x = self.drop(x)", nth=nth, m=".drop", desc="確率 0.1。")]]
    prob = n("prob", "forward_probability", "output_prob = self.forward_probability(", fam="output", fn=(MODELS, "DurationDiscriminator.forward_probability"), desc="テキストの特徴と長さを合わせて見て、音素ごとに 0〜1 のスコアを出す。", kids=[
        [n("dur", "Conv1d 1→192", "dur = self.dur_proj(dur)", fam="conv", m=".dur_proj", desc="長さ（対数）を 192ch に広げる。")],
        [n("cat", "torch.cat", "x = torch.cat([x, dur]", op=T + "cat", desc="テキストの特徴と合わせて 384ch にする。")],
        [n("tr", "transpose", "x = x.transpose(1, 2)", op=T + "transpose", desc="LSTM に渡すため、チャネルを最後の軸へ移す。")],
        [n("lstm", "双方向 LSTM", "x, _ = self.LSTM(x)", fam="ff", m=".LSTM", op=T + "nn.LSTM", desc="前から読む LSTM と後ろから読む LSTM が 192 個ずつ出力し、つなぐと 384 個になる。", new="VITS2 のページの実装では畳み込み 2 層だった所が、LSTM に替わった。")],
        [n("out", "Linear → Sigmoid", "output_prob = self.output_layer(x)", fam="output", m=".output_layer", op=T + "sigmoid", desc="384 個の値を 1 つにまとめ、0〜1 に収める。")]])
    return n("net_dur", "DurationDiscriminator", at, to=to, fam="output", fn=(MODELS, "DurationDiscriminator.forward"), m="net_dur_disc", call=call, ret=1,
             alt=["DurationPredictor の予測", "StochasticDurationPredictor の予測"], altq="どちらの予測を入れたときか", sub="長さが本物らしいか",
             new="2 つの予測器（dp と sdp）の予測を、別々に採点する。VITS2 では予測器が 1 つだけだった。", desc="音素の長さの並びが、実際の音声から測ったものか、予測したものかを見分ける識別器。dp の予測と sdp の予測で 1 回ずつ、計 2 回呼ばれる。",
             cfg="in_channels=192, filter_channels=192, kernel_size=3, gin_channels=512", kids=[
        [n("det", "torch.detach", "x = torch.detach(x)", op=T + "detach", desc="TextEncoder へ勾配を流さない。")], [cond("g", "話者ごとに違う話す速さを踏まえて採点する。")],
        [n("c1", "Conv1d 192→192", "x = self.conv_1(", fam="conv", m=".conv_1", desc="テキストの特徴を読む。kernel=3。")], *act(1, 0),
        [n("c2", "Conv1d 192→192", "x = self.conv_2(", fam="conv", m=".conv_2", desc="もう一度、前後の音素を見る。")], *act(2, 1),
        [n("each", "長さごとの採点", "for dur in [dur_r, dur_hat]:", to="output_probs.append(", fam="output", badge="×2", loop=(2, 0, 1), desc="同じテキストの特徴に、実際の長さと予測した長さを順に組み合わせて採点する。", kids=[[prob]])]])


NEW_LM = "" if SB else "Bert-VITS2 v2.3 で追加。音声認識などに使われる学習済みモデル WavLM を通して、音声を比べる。"


def wavlm(what):
    """WavLMLoss の 3 つの関数。what = discriminator / generator / forward"""
    res = lambda i, v, y, nm: n(i, f"16 kHz に変換（{nm}）", f"{v} = self.resample({y})", fam="conv", m="wl.resample", desc="WavLM は 16 kHz の音声を前提にしているので、44.1 kHz から変換する。16384 サンプルが 5945 サンプルになる。")
    emb = lambda i, v, src_, nm: n(i, f"WavLM（{nm}）", f"{v} = self.wavlm(", fam="attention", m="wl.wavlm", badge="12 層", op=None,
                             desc="学習済みの <code>microsoft/wavlm-base-plus</code>。入力の埋め込みと 12 層の出力で、計 13 個の隠れ状態を受け取る。重みは固定で、学習しない。中身は transformers のコードなので、この図では開けない。" +
                             (f"<br><code>losses.py</code> の <code>squeeze()</code> は、文が 1 つだと文の軸まで消してしまう。ここでは 1 文だけで動かしたので、WavLM の手前でその軸を足し直した。" if not SB else ""))
    stk = lambda i, v, nm: n(i, f"13 層を積む（{nm}）", f"{v} = (", op=T + "stack", desc="13 個の隠れ状態（768 次元）をチャネル方向に積み、768 × 13 = 9984ch にする。")
    wav, rec = ("w16", "wav_16", "wav", "本物"), ("y16", "y_rec_16", "y_rec", "生成")
    wd = lambda at, **k: n("wd", "WavLMDiscriminator", at, fam="output", fn=(MODELS, "WavLMDiscriminator.forward"), m="net_wd", init=["self.wd ="], sub="WavLM の特徴を見る識別器", **k,
        desc="WavLM の特徴から、本物らしさを採点する小さな畳み込みの識別器。", kids=[
        [n("pre", "Conv1d 9984→64", "x = self.pre(x)", fam="conv", m=".pre", desc="13 層分の特徴を 64ch にまとめる。")],
        [n("lp", "Conv 層", "for l in self.convs:", to="fmap.append(x)", fam="conv", badge="×3", loop=(3, 1, 1), desc="チャネルは 64→128→256→256。<code>fmap</code> に途中の特徴を入れているが、返さないので使われない。", kids=[
            [n("c", "Conv1d", "x = l(x)", fam="conv", m=".convs.0", desc="kernel=5 の畳み込み。重み正規化つき。")],
            [n("a", "F.leaky_relu", "x = F.leaky_relu(", fam="ff", op=F + "leaky_relu", desc="活性化。")]])],
        [n("post", "Conv1d 256→1", "x = self.conv_post(x)", fam="conv", m=".conv_post", desc="時刻ごとのスコアを出す。")],
        [n("fl", "torch.flatten", "x = torch.flatten(", op=T + "flatten", desc="1 列に並べる。")]])
    k = dict(fam="output", m="wl")
    y, yh = ("y.detach().squeeze(1)", "y_hat.squeeze(1)") if SB else ("y.detach().squeeze()", "y_hat.squeeze()")
    if what == "discriminator":
        return n("slm", "WavLMLoss.discriminator", "loss_slm = wl.discriminator(", fn=(LOSSES, "WavLMLoss.discriminator"), **k, sub="→ loss_slm", desc="本物と生成音声を WavLM に通し、その特徴を識別器に見分けさせる。WavLM の計算は <code>torch.no_grad()</code> の中で行う。", kids=[
            [res(*wav), res(*rec)], [emb("we", "wav_embeddings", "", "本物"), emb("ye", "y_rec_embeddings", "", "生成")],
            [stk("ws", "y_embeddings", "本物"), stk("ys", "y_rec_embeddings", "生成")],
            [wd("y_d_rs = self.wd(", to="y_d_gs = self.wd(", call=0, alt=["本物 y", "生成 ŷ"], ret=1)],
            [n("r", "(1 − D(y))²", "r_loss = ", op=T + "mean", desc="本物のスコアを 1 に近づける。"), n("g", "D(ŷ)²", "g_loss = ", op=T + "mean", desc="偽物のスコアを 0 に近づける。")],
            [n("sum", "r_loss + g_loss", "loss_disc_f = ", op=T + "add", desc="2 つを足す。")]])
    if what == "generator":
        return n("lmgen", "WavLMLoss.generator", "loss_lm_gen = wl.generator(", fn=(LOSSES, "WavLMLoss.generator"), **k, sub="→ loss_lm_gen", desc="WavLM の特徴を見る識別器に、生成音声を本物と判定させるための損失。", kids=[
            [res(*rec)], [emb("ye", "y_rec_embeddings", "", "生成")], [stk("ys", "y_rec_embeddings", "生成")], [wd("y_df_hat_g = self.wd(", call=2)],
            [n("l", "(1 − D(ŷ))²", "loss_gen = torch.mean(", op=T + "mean", desc="偽物のスコアを 1 に近づける。")]])
    return n("lm", "WavLMLoss.forward", "loss_lm = wl(", fn=(LOSSES, "WavLMLoss.forward"), **k, sub="→ loss_lm", desc="WavLM の途中の特徴が、本物と近くなるようにする。", kids=[
        [res(*wav), res(*rec)], [emb("we", "wav_embeddings", "", "本物"), emb("ye", "y_rec_embeddings", "", "生成")],
        [n("l1", "|er − eg| の平均", "for er, eg in zip(", to="floss += ", op=T + "abs", badge="×13", loop=(13, 1, 1), desc="13 個の隠れ状態それぞれの L1 距離を合計する。")],
        [n("mean", "floss.mean()", "return floss.mean()", op=T + "mean", desc="すでに 1 つの数なので、値は変わらない。")]])


def dur_bv():
    sq = lambda i, lab, at, d: n(i, lab, at, op=T + "sum", desc=d)
    fwd = sdp(False, "sdp", "l_length_sdp = self.sdp(x, x_mask, w, g=g)", call=0, new="" if SB else "VITS の予測器が戻ってきた。VITS2 で加わった単純な予測器と、両方を使う。")
    one = [[n("logw_", "log(w)：正解", "logw_ = torch.log(w + 1e-6)", op=T + "log", desc="正解の長さを対数にする。")]]
    if SB or ML:
        body = [[dp_v2("logw = self.dp(x, x_mask, g=g)")], [sq("ldp", "二乗誤差（dp）", "l_length_dp = torch.sum((logw - logw_)", "DurationPredictor の予測と正解の差の 2 乗を、音素数で割って平均する。")]]
    else:
        body = [[dp_v2("logw = self.dp(x, x_mask, g=g)"),
                 sdp(True, "sdp_r", "logw_sdp = self.sdp(x, x_mask, g=g, reverse=True", call=1, new="学習中にも逆方向の計算をして、実際に長さを予測させる。VITS では推論のときだけだった。")],
                [sq("ldp", "二乗誤差（dp）", "l_length_dp = torch.sum((logw - logw_)", "DurationPredictor の予測と正解の差の 2 乗を、音素数で割って平均する。"),
                 n("lsdp", "+= 二乗誤差（sdp）", "l_length_sdp += torch.sum((logw_sdp", op=T + "sum", new="Bert-VITS2 で追加。", desc="StochasticDurationPredictor が作った長さの二乗誤差も、負の対数尤度に足す。")]]
    return n("dur", "継続長の学習", "w = attn.sum(2)", to="l_length = l_length_dp + l_length_sdp", fam="router", sub="w → l_length", main="l_length",
             new="二乗誤差は dp だけになった。sdp は、VITS と同じ負の対数尤度だけで学習する。" if SB else "StochasticDurationPredictor（VITS）と DurationPredictor（VITS2）の両方を学習する。",
             desc="MAS が求めた各音素のフレーム数を正解として、2 種類の予測器を学習する。", kids=[
        [n("w", "w = attn.sum(2)", "w = attn.sum(2)", op=T + "Tensor.sum", desc="経路の縦の合計 = 各音素が担当するフレーム数。")],
        [fwd], [n("norm", "音素数で割る", "l_length_sdp = l_length_sdp / torch.sum(x_mask)", op=T + "div", desc="1 音素あたりの損失にする。")], *one, *body,
        [n("sum", "l_length_dp + l_length_sdp", "l_length = l_length_dp + l_length_sdp", op=T + "add", desc="2 つの予測器の損失を足す。")]])


def steps_bv(t, back):
    """VITS の dstep と gstep に、Bert-VITS2 系の損失を加える"""
    d, g = t[1], t[2]
    (r_net, r_loss, r_step), (g_net, g_loss, g_all, g_step) = d["kids"], g["kids"]
    cat = lambda at, to, d_, **k: n("cat", "2 回分のスコアを足す", at, to=to, op=T + "add", desc=d_ + "変数はリストではなくテンソルなので、<code>+</code> は連結ではなく要素ごとの足し算になる。", **k)
    slm = n("lm", "WavLM の識別器の更新", "loss_slm = wl.discriminator(", to="scaler.step(optim_wd)", fam="output", main="loss_slm", new=NEW_LM, desc="WavLM の特徴を見る識別器 net_wd を更新する。", kids=[
        [wavlm("discriminator")], [back("wd", "WavLM の識別器")]])
    kinds = 2 if SB else 3
    d.update(to="scaler.step(optim_d)", sub=f"{kinds} 種類", new="継続長の識別器がなくなった。設定の <code>use_duration_discriminator</code> が <code>false</code> になっている。" if SB else "WavLM の特徴を見る識別器が加わった。")
    if SB:
        d["kids"] = [r_net, r_loss, [slm], r_step]
    else:
        d["to"] = "scaler.step(optim_wd)"
        dur = n("dur", "継続長の識別器の更新", "y_dur_hat_r, y_dur_hat_g = net_dur_disc(", to="scaler.step(optim_dur_disc)", fam="output", main="loss_dur_disc_all", desc="音声の識別器と同じやり方で、長さの並びを見分ける識別器を更新する。", kids=[
            [net_dur_bv("y_dur_hat_r, y_dur_hat_g = net_dur_disc(", "y_dur_hat_r_sdp, y_dur_hat_g_sdp = net_dur_disc(", 0)],
            [cat("y_dur_hat_r = y_dur_hat_r + y_dur_hat_r_sdp", "y_dur_hat_g = y_dur_hat_g + y_dur_hat_g_sdp", "dp の回と sdp の回のスコアを足す。", new="Bert-VITS2 で追加。")],
            [disc_loss("loss_dur_disc,", 1, 1)], [back("dur_disc", "継続長の識別器")]])
        d["kids"] = [r_net, r_loss, [dur], r_step, [slm]]
    lm, lmg = wavlm("forward"), wavlm("generator")
    note = "Bert-VITS2 と違い、既定の設定では計算するだけで、合計には足さない。"
    lm["new"], lmg["new"] = (note, note) if SB else (NEW_LM, NEW_LM)
    losses = [*g_loss, lm, lmg]
    all_ = g_all[0]
    if SB:
        g.update(sub="5 つの損失を足す", main="loss_gen_all", new="既定の設定では、合計に入る損失が VITS と同じ 5 つに戻った。",
                 desc="SynthesizerTrn 全体を、5 つの損失の合計で一度に学習する。WavLM の 2 つの損失も計算するが、足すのは <code>if net_dur_disc is not None:</code> の中なので、継続長の識別器を使わない既定の設定では足されない。")
        all_.update(desc="L = L_gen + L_fm + L_mel×45 + L_dur + L_kl×1.0。すぐ下の <code>loss_gen_all += loss_dur_gen + loss_lm + loss_lm_gen</code> は、<code>net_dur_disc</code> が <code>None</code> なので実行されない。")
        g["kids"] = [g_net, [lm, lmg], g_loss, g_all, g_step]
    else:
        g.update(sub="8 つの損失を足す", main="loss_gen_all", new="WavLM を使う損失が 2 つ増えた。", desc="SynthesizerTrn 全体（TextEncoder、Flow、2 つの継続長予測器、Decoder など）を、8 つの損失の合計で一度に学習する。")
        all_.update(desc="L = L_gen + L_fm + L_mel×45 + L_dur + L_kl×1.0 + L_lm + L_lm_gen")
        g["kids"] = [[*g_net, net_dur_bv("_, y_dur_hat_g = net_dur_disc(", "_, y_dur_hat_g_sdp = net_dur_disc(", 1)],
                     [cat("y_dur_hat_g = y_dur_hat_g + y_dur_hat_g_sdp", None, "予測した長さに付いた 2 回分のスコアを足す。")], losses, g_all,
                     [n("dgen", "loss_dur_gen", "loss_dur_gen, losses_dur_gen = generator_loss(", fam="output", fn=(LOSSES, "generator_loss"), call=1, desc="継続長の識別器に、予測した長さを本物と判定させるための損失。", kids=[
                         [n("l", "(1 − D(ŵ))²", "l = torch.mean((1-dg)**2)", op=T + "mean", desc="予測した長さのスコアを 1 に近づける。")]])],
                     [n("add", "合計に足す", "loss_gen_all += loss_dur_gen", fam="output", op=T + "add", desc="8 つ目の損失を足して、最終的な損失にする。")], g_step]
    return t


def bert_secs(train):
    if not BV:
        return []
    f, q = ("style_bert_vits2/nlp/japanese/bert_feature.py", "extract_bert_feature") if SB else ("melo/text/english_bert.py", "get_bert_feature") if ML else ("text/japanese_bert.py", "get_bert_feature")
    secs = [{"file": f, "qual": q, "title": q + ("（学習の前に計算しておく）" if train else ""), "mod": "", "nodes": [bert()]}]
    if SB:
        f, q = ("style_gen.py", "get_style_vector") if train else ("style_bert_vits2/tts_model.py", "TTSModel.get_style_vector")
        secs.append({"file": f, "qual": q, "title": q + ("（学習の前に計算しておく）" if train else ""), "mod": "", "nodes": [style(train)]})
    return secs


def subband():
    """帯域ごとの STFT 損失"""
    SL = "stft_loss.py"
    stft = n("stft", "stft", "x_mag = stft(", to="y_mag = stft(", fam="attention", fn=(SL, "stft"), alt=["生成 ŷ", "本物 y"], ret=1, desc="短時間フーリエ変換で、帯域ごとの振幅スペクトログラムを作る。", kids=[
        [n("st", "torch.stft", "x_stft = torch.stft(", fam="attention", op=T + "stft", desc="バッチ 4 つ分（= 4 帯域）をまとめて変換する。")],
        [n("ri", "実部と虚部", "real = x_stft", to="imag = x_stft", desc="最後の軸から取り出す。")],
        [n("abs", "振幅", "return torch.sqrt(torch.clamp(", op=T + "sqrt", desc="√(実部² + 虚部²)。0 にならないように 1e-7 で下限を付け、[帯域, 時刻, 周波数] に並べ替える。")]])
    one = n("one", "STFTLoss", "sc_l, mag_l = f(x, y)", to="mag_loss += mag_l", main="sc_l", fam="attention", fn=(SL, "STFTLoss.forward"), badge="×3", loop=(3, 1, 1), sub="分析の細かさを変えて 3 回", desc="fft_size = 384, 683, 171 の 3 通りで比べる。時間の細かさと周波数の細かさは両立しないので、複数の組み合わせで補う。", kids=[
        [stft],
        [n("sc", "spectral convergence", "sc_loss = self.spectral_convergenge_loss(", fam="output", fn=(SL, "SpectralConvergengeLoss.forward"), desc="差の大きさを、本物の大きさで割った割合。", kids=[
            [n("f", "‖y − x‖ / ‖y‖", "return torch.norm(", op=T + "norm", desc="フロベニウスノルム（全要素の 2 乗和の平方根）の比。強い成分のずれに敏感。")]]),
         n("mag", "log STFT magnitude", "mag_loss = self.log_stft_magnitude_loss(", fam="output", fn=(SL, "LogSTFTMagnitudeLoss.forward"), desc="対数振幅の L1 距離。", kids=[
            [n("f", "|log y − log x| の平均", "return F.l1_loss(", op=F + "l1_loss", desc="対数なので、弱い成分のずれにも敏感。")]])]])
    multi = n("multi", "MultiResolutionSTFTLoss", "sub_sc_loss, sub_mag_loss = sub_stft_loss(", fam="attention", fn=(SL, "MultiResolutionSTFTLoss.forward"), sub="3 通りの細かさで比べる", desc="3 通りの STFT で損失を計算し、平均する。", cfg="fft_sizes=[384,683,171], hop_sizes=[30,60,10], win_lengths=[150,300,60]", kids=[
        [one], [n("avg", "3 で割る", "sc_loss /= len(", to="mag_loss /= len(", op=T + "div", desc="3 通りの平均にする。")]])
    return n("sub", "帯域ごとの STFT 損失", "pqmf = PQMF(y.device)", to="loss_subband = subband_stft_loss(", fam="attention", main="loss_subband", sub="→ loss_subband", desc="本物の音声も 4 つの帯域に分け、生成した 4 帯域の波形 <code>y_hat_mb</code> と帯域ごとに比べる。", kids=[
        [n("ana", "PQMF.analysis", "y_mb = pqmf.analysis(", fam="conv", fn=("pqmf.py", "PQMF.analysis"), sub="本物 → 4 帯域", desc="音声を高さで 4 つの帯域に分け、それぞれの刻みを 4 分の 1 に粗くする。", kids=[
            [n("flt", "conv1d（分析フィルタ）", "x = F.conv1d(self.pad_fn(x), self.analysis_filter)", fam="conv", op=F + "conv1d", init=["h_analysis = np", "h_analysis[k] =", "analysis_filter = "], desc="63 点の固定フィルタを 4 本掛ける。1 本が 1 つの帯域だけを通す。")],
            [n("down", "conv1d（stride=4）", "return F.conv1d(x, self.updown_filter", fam="conv", op=F + "conv1d", desc="4 つに 1 つだけ残す。帯域の幅が 4 分の 1 なので、刻みを粗くしても情報は失われにくい。")]])],
        [n("loss", "subband_stft_loss", "loss_subband = subband_stft_loss(", fam="attention", fn=(LOSSES, "subband_stft_loss"), desc="帯域ごとの波形を、STFT の振幅で比べる。", kids=[
            [n("v", "帯域をバッチに並べる", "y_mb = y_mb.view(", to="y_hat_mb = y_hat_mb.view(", op=T + "Tensor.view", desc="[b, 4, t] を [b·4, t] にして、帯域を別々の音声として扱う。")],
            [multi], [n("sum", "2 つの損失の和", "return sub_sc_loss+sub_mag_loss", op=T + "add", desc="合計に加えるときの重みは 1。")]])]])


def cond_node():
    """PiperPlus の条件ベクトル g"""
    return n("cond", "条件ベクトル g を作る", "g = self._get_global_conditioning(", fam="embedding", fn=(MODELS, "SynthesizerTrn._get_global_conditioning"), sub="話者ベクトル + 言語 → g", desc="話者ベクトルと言語 ID から、512 次元の条件ベクトル g を作る。この g は enc_p、enc_q、flow、dp、dec のすべてに渡る（図では線を省いた）。", kids=[
        [n("spk", "_get_speaker_condition", "g = self._get_speaker_condition(", fam="embedding", fn=(MODELS, "SynthesizerTrn._get_speaker_condition"), desc="学習済みモデル CAM++ が出した 192 次元の話者ベクトルを、512 次元に変換する。", kids=[
            [n("proj", "spk_proj", "g = self.spk_proj(speaker_embeddings)", fam="ff", m="spk_proj", sub="Linear → LayerNorm → GELU → Linear", desc="192 → 512 → 512 の小さな全結合ネットワーク。")],
            [n("un", "unsqueeze", "return g.unsqueeze(-1)", op=T + "unsqueeze", desc="[b, 512] を [b, 512, 1] にして、時間方向に広げて足せる形にする。")]]),
         n("lang", "言語の埋め込み", "safe_lid = torch.where(", to="lang_emb = self.emb_lang(", fam="embedding", m="emb_lang", sub="言語 ID → 512 次元", desc="6 言語（ja, en, zh, es, fr, pt）のそれぞれに 512 次元のベクトルがある。日本語は 0 番。負の番号は 0 に直してから引く。")],
        [n("add", "g + lang_emb", "g = (g + lang_emb)", op=T + "add", desc="話者と言語のベクトルを足して、1 つの条件にする。")]])


def prosody():
    return n("pros", "韻律の特徴を足す", "x_dp = self._prepare_prosody_input(", fam="embedding", fn=(MODELS, "SynthesizerTrn._prepare_prosody_input"), sub="A1, A2, A3 → 16ch", desc="OpenJTalk が出すアクセントの情報 A1, A2, A3 を、継続長予測器の入力に加える。", kids=[
        [n("f", "A1, A2, A3", "prosody_f = prosody_features.float()", desc="音素ごとに 3 つの整数。A1 はアクセント核からの相対位置、A2 はアクセント句の先頭から数えた位置、A3 は末尾から数えた位置。")],
        [n("lang", "日本語だけ残す", "has_prosody = (", to="prosody_f = prosody_f * has_prosody", op=T + "mul", desc="<code>prosody_language_ids</code> の既定値は {0}、つまり日本語だけ。ほかの言語では 0 にする。")],
        [n("proj", "Linear 3→16", "prosody_proj = self.prosody_proj(prosody_f)", fam="ff", m="prosody_proj", desc="3 つの数値を 16 次元の特徴にする。")],
        [n("tr", "transpose", "prosody_proj = prosody_proj.transpose(1, 2)", op=T + "transpose", desc="[b, t, 16] → [b, 16, t]。")],
        [n("cat", "torch.cat", "x_dp = torch.cat(", op=T + "cat", desc="TextEncoder の 192ch とつないで 208ch にする。")]])


def train_piper(mel_tail):
    """Piper 系の training_step。1 step の中で、Generator の損失 → 識別器の損失の順に計算する"""
    mse = "loss_mel = F.l1_loss(" if PP else "mel_l1 = F.l1_loss("
    mel = n("mel", "メルスペクトログラム", "mel = spec_to_mel_torch(", to="y = commons.slice_segments(y, ids_slice", fam="embedding", sub="正解と生成音声を比べる準備", desc=f"正解と生成波形をどちらも {MELN} 帯域のメルスペクトログラムにし、同じ 32 フレームの区間をそろえる。", kids=[
        [n("ref", "正解メル", "mel = spec_to_mel_torch(", to="y_mel = commons.slice_segments(", fam="embedding", desc="正解はすでに線形スペクトログラムがあるので、メル変換して必要な区間を切り出すだけ。", kids=[
            [n("gt", "spec_to_mel_torch", "mel = spec_to_mel_torch(", fam="embedding", fn=(MEL, "spec_to_mel_torch"), desc="線形スペクトログラムをメルに変換する。", kids=mel_tail(0))],
            [n("s1", "slice_segments", "y_mel = commons.slice_segments(", desc="z と同じ <code>ids_slice</code> の位置から 32 フレームを切り出す。")]]),
         n("gen", "mel_spectrogram_torch", "y_hat_mel = mel_spectrogram_torch(", fam="embedding", fn=(MEL, "mel_spectrogram_torch"), sub="生成音声", desc="生成波形を STFT してからメル変換する。STFT も微分できるので、損失の勾配が Generator まで届く。", kids=[
            [n("pad", "F.pad (reflect)", "y = torch.nn.functional.pad(", op=F + "pad", desc="両端を折り返して延ばす。")],
            [n("stft", "torch.stft", "spec = torch.view_as_real(", fam="attention", op=T + "stft", desc=f"n_fft={NFFT}, hop={HOP}, Hann 窓。複素数で受け取り、<code>view_as_real</code> で実部・虚部の組に直す。")],
            [n("abs", "振幅", "spec = torch.sqrt(", op=T + "sqrt", desc="√(実部² + 虚部² + 1e-6)。")], *mel_tail(1)]),
         n("s2", "正解波形を切り出し", "y = commons.slice_segments(y, ids_slice", desc=f"位置を {HOP} 倍してサンプル単位にする。識別器に渡す本物の音声になる。")]])
    kl = n("kl", "kl_loss × kl_weight" if PP else "kl_loss", "loss_kl = kl_loss(" if PP else "kl = kl_loss(", fam="embedding", fn=(LOSSES, "kl_loss"), desc="VAE の KL 項。音声側の分布（Flow で写した z_p）と、テキスト側の事前分布のずれ。解析解ではなく、サンプル z_p 1 つで見積もる。" +
           ("<code>kl_weight</code> は、最初の 10 epoch で 0.1 から 1 まで少しずつ大きくする重み。この図の重みは 33 epoch 目のものなので 1。" if PP else ""), kids=[
        [n("a", "logs_p − logs_q − ½", "kl = logs_p - logs_q - 0.5", op=T + "sub", desc="対数標準偏差の差。")],
        [n("b", "+ ½ (z_p − m_p)² / σ_p²", "kl += 0.5 *", op=T + "exp", desc="z_p が事前分布の平均からどれだけ離れているか。")],
        [n("c", "マスクして平均", "kl = torch.sum(kl * z_mask)", to="l = kl / torch.sum(z_mask)", op=T + "sum", desc="有効フレーム数で割る。")]])
    losses = [
        n("dur", "loss_dur", "loss_dur = torch.sum(", to="loss_dur = torch.clamp(" if PP else None, fam="router", op=T + "sum", desc="継続長の負の対数尤度。forward が返した <code>l_length</code>。" + ("−100 より小さくならないように下限を付ける。" if PP else "")),
        n("mel", "loss_mel × 45" if PP else "L1 距離（メル）", mse, fam="embedding", op=F + "l1_loss", desc="メルスペクトログラムの L1 距離。重み <code>c_mel=45</code> で、再構成をもっとも重く見る。" + ("" if PP else "この行では重みを掛ける前の値を求め、少し下の <code>loss_mel</code> で 45 倍する。")),
        kl,
        n("fm", "feature_loss", "loss_fm = feature_loss(", fam="output", fn=(LOSSES, "feature_loss"), desc="識別器の中間特徴が本物と近くなるようにする。", kids=[
            [n("l1", "|rl − gl| の平均", "loss += torch.mean(torch.abs(", op=T + "abs", badge="×37", loop=(37, 1, 1), desc="全識別器・全層の L1 距離を合計する。1〜7 回目が DiscriminatorS の 7 層、その後は DiscriminatorP が 6 層ずつ続く。")], [n("x2", "× 2", "return loss * 2", op=T + "mul", desc="重み 2。")]]),
        n("gen", "generator_loss", "loss_gen, losses_gen = generator_loss(", fam="output", fn=(LOSSES, "generator_loss"), desc="識別器に本物と判定させるための損失。", kids=[
            [n("l", "(1 − D(ŷ))²", "l = torch.mean((1-dg)**2)", op=T + "mean", badge="×6", loop=(6, 1, 1), desc="偽物のスコアを 1 に近づける。1 回目が DiscriminatorS、2〜6 回目が DiscriminatorP。")]])]
    nd = lambda at, call, extra: {**net_d(at, call), "desc": net_d(at, call)["desc"] + extra}
    gnet = nd("_y_d_hat_r, y_d_hat_g, fmap_r, fmap_g = self.model_d(", 0, "識別器を更新する前の重みで採点する。")
    all_ = n("all", "合計", "loss_gen_all = loss_gen + loss_fm", fam="output", op=T + "add", desc="L = L_gen + L_fm + L_mel×45 + L_dur + L_kl×1.0")
    disc_desc = "本物を 1、偽物を 0 と答えるように識別器を学習するための損失。<code>y_hat.detach()</code> なので Generator には勾配が流れない。"
    disc = lambda at, call: n("dstep", "識別器の損失", at, to="loss_disc_all = loss_disc", fam="output", main="loss_disc_all", sub="Generator の損失の後", desc=disc_desc, kids=[[nd(at, 1, "" )], [disc_loss("loss_disc, _losses_disc_r", 0, 6)]])
    step = lambda k, what, lr, to=None: n(f"opt{k}", f"{what}の更新", f"opt_{k}.zero_grad()", to=f"opt_{k}.step()", fam="norm", sub="backward → step", op="torch.optim.AdamW", desc=f"{what}の勾配を計算し、AdamW（{lr}）で更新する。<code>automatic_optimization = False</code> なので、Lightning に任せず自分で順番を決めている。")
    if not PP:
        g = n("gstep", "Generator の損失", "_y_d_hat_r, y_d_hat_g, fmap_r, fmap_g = self.model_d(", to="loss_gen_all = loss_gen + loss_fm", fam="output", main="loss_gen_all", sub="5 つの損失を足す", desc="SynthesizerTrn 全体（TextEncoder、Flow、Duration Predictor、Decoder など）の損失。更新は後の <code>training_step</code> で行う。", kids=[
            [gnet], losses, [n("w", "重みを掛ける", "loss_mel = mel_l1 *", to="loss_kl = kl *", op=T + "mul", desc="<code>c_mel=45</code>、<code>c_kl=1.0</code>。重みを掛ける前の値は、記録用に別に残してある。")], [all_]])
        return [{"file": TRAIN, "qual": "VitsModel._compute_loss", "title": "VitsModel._compute_loss", "mod": "", "nodes": [mel, g, disc("y_d_hat_r, y_d_hat_g, _, _ = self.model_d(", 1)], "range": ["mel = spec_to_mel_torch(", "return loss_gen_all"]},
                {"file": TRAIN, "qual": "VitsModel.training_step", "title": "VitsModel.training_step", "mod": "", "nodes": [step("g", "Generator ", "lr=2e-4, betas=(0.8, 0.99)"), step("d", "識別器", "lr=1e-4, betas=(0.5, 0.9)")]}]
    # ---- PiperPlus ----
    SL = D + "stft_loss.py"
    noise = n("spkn", "話者ベクトルを揺らす", "speaker_embeddings = (speaker_embeddings + torch.randn_like(", to="speaker_embeddings = torch.nn.functional.normalize(", fam="embedding", sub="学習時だけ", desc="標準偏差 0.05 の乱数を足し、長さを 1 に戻す。", op=F + "normalize", kids=[
        [n("add", "+ 乱数 × 0.05", "speaker_embeddings = (speaker_embeddings + torch.randn_like(", op=T + "randn_like", desc="192 個の値それぞれに小さな乱数を足す。")],
        [n("nrm", "L2 正規化", "speaker_embeddings = torch.nn.functional.normalize(", op=F + "normalize", desc="乱数を足すと長さが平均 1.22 倍に伸びるので、1 に戻す。")]])
    sub_ = n("sub", "帯域ごとの STFT 損失", "y_mb = self.pqmf.analysis(y)", to="loss_sub_stft = self.sub_stft_loss(", fam="attention", main="loss_sub_stft", sub="→ loss_sub_stft", desc="本物の音声も 4 つの帯域に分け、生成した 4 帯域の波形 <code>o_mb</code> と帯域ごとに比べる。重みは <code>c_sub_stft=1.0</code>。", kids=[
        [n("ana", "PQMF.analysis", "y_mb = self.pqmf.analysis(y)", fam="conv", fn=(GEN, "PQMF.analysis"), m="dec.pqmf", init=["self.pqmf = PQMF("], sub="本物 → 4 帯域", desc="音声を高さで 4 つの帯域に分け、それぞれの刻みを 4 分の 1 に粗くする。デコーダの中の PQMF と同じものを使い回している。", kids=[
            [n("pad", "ConstantPad1d", "x = self.pad(x)", m=".pad", desc="両端に 0 を 31 個ずつ足す。")],
            [n("flt", "conv1d（分析フィルタ）", "x = F.conv1d(x, self.analysis_filter)", fam="conv", op=F + "conv1d", init=["analysis_filter[k, 0] ="], desc="63 点の固定フィルタを 4 本掛ける。1 本が 1 つの帯域だけを通す。")],
            [n("down", "conv1d（stride=4）", "x = F.conv1d(x, self.updown_filter,", fam="conv", op=F + "conv1d", desc="4 つに 1 つだけ残す。帯域の幅が 4 分の 1 なので、刻みを粗くしても情報は失われにくい。")]])],
        [n("multi", "MultiResolutionSTFTLoss", "loss_sub_stft = self.sub_stft_loss(", fam="attention", fn=(SL, "MultiResolutionSTFTLoss.forward"), m="sub_stft_loss", sub="3 通りの細かさで比べる", desc="3 通りの STFT で損失を計算し、平均する。", cfg="fft_sizes=(171,384,683), hop_sizes=(10,30,60), win_sizes=(60,150,300)", kids=[
            [n("v", "帯域をバッチに並べる", "x = x.reshape(B * S, T)", to="y = y.reshape(B * S, T)", op=T + "Tensor.reshape", desc="[b, 4, t] を [b·4, t] にして、帯域を別々の音声として扱う。")],
            [n("one", "STFTLoss", "for stft_loss in self.stft_losses:", to="loss += stft_loss(x, y)", fam="attention", fn=(SL, "STFTLoss.forward"), m=".stft_losses.0", badge="×3", loop=(3, 1, 1), sub="分析の細かさを変えて 3 回", desc="fft_size = 171, 384, 683 の 3 通りで比べる。時間の細かさと周波数の細かさは両立しないので、複数の組み合わせで補う。", kids=[
                [n("stft", "_stft", "x_mag = self._stft(x)", to="y_mag = self._stft(y)", fam="attention", fn=(SL, "STFTLoss._stft"), call=0, alt=["生成 ŷ", "本物 y"], ret=1, desc="短時間フーリエ変換で、帯域ごとの振幅スペクトログラムを作る。", kids=[
                    [n("st", "torch.stft", "stft = torch.stft(", fam="attention", op=T + "stft", desc="バッチ 4 つ分（= 4 帯域）をまとめて変換する。結果は複素数。")],
                    [n("abs", "振幅", "return torch.abs(stft)", op=T + "abs", desc="複素数の絶対値 √(実部² + 虚部²)。")]])],
                [n("sc", "spectral convergence", "sc = self.sc_loss(x_mag, y_mag)", fam="output", fn=(SL, "SpectralConvergenceLoss.forward"), m=".sc_loss", desc="差の大きさを、本物の大きさで割った割合。", kids=[
                    [n("f", "‖y − x‖ / ‖y‖", "return torch.norm(", op=T + "norm", desc="フロベニウスノルム（全要素の 2 乗和の平方根）の比。強い成分のずれに敏感。")]]),
                 n("mag", "log STFT magnitude", "mag = self.mag_loss(x_mag, y_mag)", fam="output", fn=(SL, "LogSTFTMagnitudeLoss.forward"), m=".mag_loss", desc="対数振幅の L1 距離。", kids=[
                    [n("f", "|log y − log x| の平均", "return F.l1_loss(", op=F + "l1_loss", desc="対数なので、弱い成分のずれにも敏感。")]])],
                [n("sum", "sc + mag", "return sc + mag", op=T + "add", desc="2 種類を 1 対 1 で足す。")]])],
            [n("avg", "3 で割る", "return loss / len(self.stft_losses)", op=T + "div", desc="3 通りの平均にする。")]])]])
    CP, spk_ = "CamPPSpeakerEncoder.__call__", lambda: None
    scl = n("spk", "話者の一致の損失", "gen_embedding = self.speaker_encoder(", to="loss_spk = (", fam="embedding", main="loss_spk", sub="→ loss_spk", desc="生成した音声から取り出した話者ベクトルが、条件として渡した話者ベクトルとどれだけ似ているかを測る（重み <code>c_spk=1.0</code>）。ただし、CAM++ は <code>torch.no_grad()</code> の中で ONNX Runtime が計算するので、この損失から Generator へ勾配は流れない。合計の値は変わるが、重みの更新には効かない。", kids=[
        [n("enc", "CAM++（話者エンコーダ）", "gen_embedding = self.speaker_encoder(", fam="attention", fn=(TRAIN, CP), init=["self.speaker_encoder = CamPPSpeakerEncoder("], sub="波形 → 192 次元", desc="話者を見分けるために学習された公開モデル。重みは固定。", kids=[
            [n("rs", "16 kHz に変換", "wav = torchaudio.functional.resample(", fam="conv", op="torchaudio.functional.resample", desc="CAM++ は 16 kHz の音声を前提にしている。8192 サンプルが 5945 サンプルになる。")],
            [n("fb", "fbank", "fbank = torchaudio.compliance.kaldi.fbank(", fam="embedding", desc="25 ms の窓を 10 ms ずつずらし、80 帯域の対数メルスペクトルにする（Kaldi と同じ計算）。")],
            [n("cm", "平均を引く", "fbank = fbank - fbank.mean(", op=T + "sub", desc="帯域ごとに時間平均を引いて、録音環境の癖を減らす。")],
            [n("ort", "ONNX Runtime", "emb = self.session.run(", fam="attention", desc="ONNX 形式の CAM++ を実行する。中身はこのリポジトリのコードではないので、この図では開けない。")],
            [n("nrm", "L2 正規化", "emb_tensor = torch.nn.functional.normalize(", op=F + "normalize", desc="長さを 1 にそろえる。")]])],
        [n("cos", "1 − コサイン類似度", "loss_spk = (", fam="output", fn=(LOSSES, "speaker_consistency_loss"), desc="2 つのベクトルの向きの近さ。完全に一致すると 0、正反対なら 2 になる。", kids=[
            [n("f", "1 − cos", "return 1.0 - F.cosine_similarity(", op=F + "cosine_similarity", desc="バッチの平均を取る。")]])]])
    dino = n("dino", "DINO 損失", "student_emb = self.model_g.spk_proj(", to="self.dino_center.clamp_(", fam="ff", main="loss_dino", sub="→ loss_dino", desc="話者ベクトルを変換する <code>spk_proj</code> を、その移動平均である先生と同じ答えを出すように学習する（自己蒸留）。重み <code>c_dino=0.5</code>。", kids=[
        [n("stu", "生徒 spk_proj", "student_emb = self.model_g.spk_proj(", fam="ff", m="spk_proj", init=["self.model_g = SynthesizerTrn("], desc="学習中の spk_proj。条件ベクトル g を作ったものと同じ重み。"),
         n("tea", "先生 spk_proj_teacher", "teacher_emb = self.spk_proj_teacher(", fam="ff", m="spk_proj_teacher", desc="生徒の重みの移動平均。<code>torch.no_grad()</code> の中なので勾配は流れない。")],
        [n("loss", "dino_loss", "loss_dino = (", fam="output", fn=(LOSSES, "dino_loss"), desc="先生の出力を割合に直したものを正解とする交差エントロピー。", kids=[
            [n("sl", "生徒 ÷ 0.1", "student_logits = ", op=T + "clamp", desc="温度 <code>tau_s=0.1</code> で割り、±50 に収める。"), n("tl", "(先生 − 中心) ÷ 0.07", "teacher_logits = ", op=T + "clamp", desc="出力の偏りを表す <code>dino_center</code> を引き、<code>tau_t=0.07</code> で割って ±50 に収める。")],
            [n("so", "log_softmax", "student_out = F.log_softmax(", op=F + "log_softmax", desc="512 個の値を、合計 1 の割合の対数に直す。"), n("to", "softmax", "teacher_out = F.softmax(", op=F + "softmax", desc="512 個の値を、合計 1 の割合に直す。")],
            [n("ce", "交差エントロピー", "loss = -(teacher_out * student_out)", op=T + "sum", desc="2 つの割合が一致するほど小さくなる。")]])],
        [n("ema", "先生の重みを更新", "p_ema.mul_(0.996).add_(p.data, alpha=0.004)", op=T + "Tensor.mul_", desc="先生 = 先生 × 0.996 + 生徒 × 0.004。"), n("cen", "中心を更新", "self.dino_center.mul_(0.996)", to="self.dino_center.clamp_(", op=T + "Tensor.mul_", desc="先生の出力の平均を、同じ割合で少しずつ取り込む。±10 に収める。")]])
    addl = lambda i, v: n(i, f"+ {v}", f"loss_gen_all = loss_gen_all + {v}", fam="output", op=T + "add", desc="合計に足す。")
    g = n("gstep", "Generator の損失", "_y_d_hat_r, y_d_hat_g, fmap_r, fmap_g = self.model_d(", to="self.dino_center.clamp_(", fam="output", main="loss_gen_all", sub="8 つの損失を足す", desc="SynthesizerTrn 全体の損失。更新は後の <code>training_step</code> で行う。", kids=[
        [gnet], losses, [all_], [sub_, scl, dino], [addl("a1", "loss_sub_stft")], [addl("a2", "loss_spk")], [addl("a3", "loss_dino")]])
    return [{"file": TRAIN, "qual": "VitsModel.training_step_g", "title": "VitsModel.training_step_g", "mod": "", "nodes": [noise, mel, g], "range": ["speaker_embeddings = getattr(batch", "self.dino_center.clamp_("]},
            {"file": TRAIN, "qual": "VitsModel.training_step_d", "title": "VitsModel.training_step_d", "mod": "", "nodes": [disc("y_d_hat_r, y_d_hat_g, _, _ = self.model_d(", 1)]},
            {"file": TRAIN, "qual": "VitsModel.training_step", "title": "VitsModel.training_step", "mod": "", "nodes": [step("g", "Generator ", "lr=2e-4, betas=(0.8, 0.99)"), step("d", "識別器", "lr=2e-4, betas=(0.8, 0.99)")], "range": ["opt_g, opt_d = self.optimizers()", "opt_d.step()"]}]


def train_tree():
    g = [
        *([spk()] if BV else []), *([cond_node()] if PP else []), enc_p(), enc_q(), flow(False), mas(),
        dur_bv() if BV else dur_train() if DD else n("dur", "継続長の学習", "x_dp = self._prepare_prosody_input(" if PP else "w = attn.sum(2)", to="l_length = l_length / torch.sum(x_mask)", fam="router", sub="w → l_length", desc="MAS が求めた各音素のフレーム数を正解として、Duration Predictor を学習する。", kids=[
            [n("w", "w = attn.sum(2)", "w = attn.sum(2)", op=T + "Tensor.sum", desc="経路の縦の合計 = 各音素が担当するフレーム数。"), *([prosody()] if PP else [])],
            [sdp(False)],
            [n("norm", "音素数で割る", "l_length = l_length / torch.sum(x_mask)", op=T + "div", desc="1 音素あたりの損失にする。")]]),
        expand(),
        n("slice", "rand_slice_segments", "commons.rand_slice_segments(", fam="structure", fn=(COMMONS, "rand_slice_segments"), sub="32 フレームを切り出す",
          desc=f"波形を全部生成するとメモリが足りないので、z からランダムに 32 フレーム（{SEG} サンプル）だけ切り出す。", kids=[
            [n("rnd", "開始位置を乱数で", "ids_str = (torch.rand(", op=T + "rand", desc="文ごとに開始フレームを決める。")],
            [n("sl", "slice_segments", "ret = slice_segments(", fn=(COMMONS, "slice_segments"), desc="決めた位置から切り出す。", kids=[
                [n("idx", "切り出す番号を並べる", "gather_indices = ", op=T + "arange", desc="開始位置 + 0, 1, 2, … の番号を、全部のチャネルの分だけ用意する。")],
                [n("c", "torch.gather", "return torch.gather(", op=T + "gather", desc="番号で指定した位置の値を集める。")]] if BV and not ML else [
                [n("idx", "切り出す番号を並べる", "positions = starts[:, None] +" if PP else "positions = starts.unsqueeze(1) +", op=T + "arange", desc="開始位置 + 0, 1, 2, … の番号を作る。1 文ずつ繰り返す書き方をやめて、GPU を待たせる回数を減らしている。")],
                [n("c", "torch.gather", "return torch.where(" if PP else "return torch.gather(", op=T + "gather", desc="番号で指定した位置の値を集める。はみ出した位置は 0 にする。")]] if PI else [
                [n("z", "zeros_like", "ret = torch.zeros_like(", op=T + "zeros_like", desc="入れ物を作る。")],
                [n("c", "x[i, :, s:e]", "ret[i] = x[i", desc="1 文ずつコピーする。")]])]]),
        dec("o, o_mb = self.dec(z_slice, g=g)" if IS or PP else "o = self.dec(z_slice, g=g)", True),
    ]
    mel_tail = lambda call: [[n("mm", "mel_basis @ spec", "spec = torch.matmul(mel_basis", fam="attention", op=T + "matmul", desc=f"線形 {SPECN} ビンを、聴覚に合わせた {MELN} のメル帯域にまとめる。")],
                [n("log", "log(clamp)", "spec = spectral_normalize_torch(spec)", op=T + "log", fn=(MEL, "dynamic_range_compression_torch"), call=call, desc="対数にして音の大小差を縮める。<code>spectral_normalize_torch</code> の中身はこの関数。", kids=[
                    [n("l", "torch.log(clamp(x))", "return torch.log(", op=T + "log", desc="1e-5 より小さい値は 1e-5 にしてから対数を取る。")]])]]
    if PI:
        return [{"file": MODELS, "qual": "SynthesizerTrn.forward", "title": "SynthesizerTrn.forward", "mod": "", "nodes": g}, *train_piper(mel_tail)]
    NL_ = 7 if MB else 6 if DU or MI else 5
    back = lambda d, what: n("step", "backward → step", f"optim_{d}.zero_grad()", to=f"scaler.step(optim_{d})", fam="norm", op="torch.optim.AdamW",
                             desc=f"{what}の勾配を計算し、AdamW（lr={'1e-4' if SB else '3e-4' if ML else '2e-4'}, betas=(0.8, 0.99)）で更新する。" + ("その前に <code>clip_grad_norm_</code> で、勾配の大きさを 500 以下に抑える。" if SB and d == "g" else "<code>clip_grad_value_(…, None)</code> は値を切らず、勾配の大きさを測るだけ。"))
    t = [
        n("mel", "メルスペクトログラム", "mel = spec" if V2 else "mel = spec_to_mel_torch(", to="y = commons.slice_segments(y, ids_slice", fam="embedding", sub="正解と生成音声を比べる準備", desc=f"正解と生成波形をどちらも {MELN} 帯域のメルスペクトログラムにし、同じ 32 フレームの区間をそろえる。", kids=[
            [n("ref", "正解メル", "mel = spec", to="y_mel = commons.slice_segments(", fam="embedding", new="事後エンコーダの入力がすでにメルなので、変換は要らない。", desc="正解のメルスペクトログラムから必要な区間を切り出すだけ。", kids=[
                [n("same", "mel = spec", "mel = spec", desc="事後エンコーダに渡したメルをそのまま使う。")],
                [n("s1", "slice_segments", "y_mel = commons.slice_segments(", desc="z と同じ <code>ids_slice</code> の位置から 32 フレームを切り出す。")]]) if V2 else
             n("ref", "正解メル", "mel = spec_to_mel_torch(", to="y_mel = commons.slice_segments(", fam="embedding", desc="正解はすでに線形スペクトログラムがあるので、メル変換して必要な区間を切り出すだけ。", kids=[
                [n("gt", "spec_to_mel_torch", "mel = spec_to_mel_torch(", fam="embedding", fn=(MEL, "spec_to_mel_torch"), desc="線形スペクトログラムをメルに変換する。", kids=mel_tail(0))],
                [n("s1", "slice_segments", "y_mel = commons.slice_segments(", desc="z と同じ <code>ids_slice</code> の位置から 32 フレームを切り出す。")]]),
             n("gen", "mel_spectrogram_torch", "y_hat_mel = mel_spectrogram_torch(", fam="embedding", fn=(MEL, "mel_spectrogram_torch"), sub="生成音声", desc="生成波形を STFT してからメル変換する。STFT も微分できるので、損失の勾配が Generator まで届く。", kids=[
                [n("pad", "F.pad (reflect)", "y = torch.nn.functional.pad(", op=F + "pad", desc="両端を折り返して延ばす。")],
                [n("stft", "torch.stft", "spec = torch.stft(", fam="attention", op=T + "stft", desc=f"n_fft={NFFT}, hop={HOP}, Hann 窓。" + ("実部・虚部の組で受け取る（<code>return_complex=False</code>）。" if NM else "実部・虚部の組で受け取る古い書き方なので、新しい PyTorch では <code>return_complex</code> の指定が必要。"))],
                [n("abs", "振幅", "spec = torch.sqrt(", op=T + "sqrt", desc="√(実部² + 虚部² + 1e-6)。")], *mel_tail(0 if V2 else 1)]),
             n("s2", "正解波形を切り出し", "y = commons.slice_segments(y, ids_slice", desc=f"位置を {HOP} 倍してサンプル単位にする。識別器に渡す本物の音声になる。")]]),
        n("dstep", "識別器の更新", "y_d_hat_r, y_d_hat_g, _, _ = net_d(", to="scaler.step(optim_d)", fam="output", main="loss_disc_all", sub="音声用と継続長用の 2 種類" if DU else "先に識別器を 1 回", new="音声の識別器に加えて、継続長の識別器も更新する。" if V2 else "", desc="本物を 1、偽物を 0 と答えるように識別器を更新する。<code>y_hat.detach()</code> なので Generator には勾配が流れない。", kids=[
            [net_d("y_d_hat_r, y_d_hat_g, _, _ = net_d(", 0)],
            [disc_loss("discriminator_loss(", 0, 6)],
            *([[n("dur", "継続長の識別器の更新", "y_dur_hat_r, y_dur_hat_g = net_dur_disc(", to="scaler.step(optim_dur_disc)", fam="output", main="loss_dur_disc_all", new="VITS2 で追加。", desc="音声の識別器と同じやり方で、長さの並びを見分ける識別器を更新する。<code>detach()</code> した値を渡すので、Generator 側には勾配が流れない。", kids=[
                [net_dur("y_dur_hat_r, y_dur_hat_g = net_dur_disc(", 0)], [disc_loss("discriminator_loss(y_dur_hat_r", 1, 1)], [back("dur_disc", "継続長の識別器")]])]] if DU else []),
            [back("d", "識別器")]]),
        n("gstep", "Generator の更新", "y_d_hat_r, y_d_hat_g, fmap_r, fmap_g = net_d(", to="scaler.step(optim_g)", fam="output", main="loss_gen_all", sub=f"{NL_} つの損失を足す", new="継続長の識別器をだます損失 loss_dur_gen が増えた。" if V2 else "", desc=f"SynthesizerTrn 全体（TextEncoder、Flow、Duration Predictor、Decoder など）を、{NL_} つの損失の合計で一度に学習する。", kids=[
            [net_d("y_d_hat_r, y_d_hat_g, fmap_r, fmap_g = net_d(", 1), *([net_dur("y_dur_hat_r, y_dur_hat_g = net_dur_disc(hidden_x, x_mask", 1)] if DU else [])],
            [n("dur", "loss_dur", "loss_dur = ", fam="router", op=T + "sum", desc=("継続長（対数）の二乗誤差。" if DD else "継続長の負の対数尤度（sdp）と二乗誤差（dp）の和。" if ML else "継続長の負の対数尤度。") + "forward が返した <code>l_length</code>。"),
             n("mel", "loss_mel × 45", "loss_mel = ", fam="embedding", op=F + "l1_loss", desc="メルスペクトログラムの L1 距離。重み <code>c_mel=45</code> で、再構成をもっとも重く見る。"),
             n("kl", "kl_loss", "loss_kl = kl_loss(", fam="embedding", fn=(LOSSES, "kl_loss"), desc="VAE の KL 項。音声側の分布（Flow で写した z_p）と、テキスト側の事前分布のずれ。解析解ではなく、サンプル z_p 1 つで見積もる。", kids=[
                [n("a", "logs_p − logs_q − ½", "kl = logs_p - logs_q - 0.5", op=T + "sub", desc="対数標準偏差の差。")],
                [n("b", "+ ½ (z_p − m_p)² / σ_p²", "kl += 0.5 *", op=T + "exp", desc="z_p が事前分布の平均からどれだけ離れているか。")],
                [n("c", "マスクして平均", "kl = torch.sum(kl * z_mask)", to="l = kl / torch.sum(z_mask)", op=T + "sum", desc="有効フレーム数で割る。")]]),
             n("fm", "feature_loss", "loss_fm = feature_loss(", fam="output", fn=(LOSSES, "feature_loss"), desc="識別器の中間特徴が本物と近くなるようにする。", kids=[
                [n("l1", "|rl − gl| の平均", "loss += torch.mean(torch.abs(", op=T + "abs", badge="×37", loop=(37, 1, 1), desc="全識別器・全層の L1 距離を合計する。1〜7 回目が DiscriminatorS の 7 層、その後は DiscriminatorP が 6 層ずつ続く。")], [n("x2", "× 2", "return loss * 2", op=T + "mul", desc="重み 2。")]]),
             n("gen", "generator_loss", "loss_gen, losses_gen = generator_loss(", fam="output", fn=(LOSSES, "generator_loss"), desc="識別器に本物と判定させるための損失。", kids=[
                [n("l", "(1 − D(ŷ))²", "l = torch.mean((1-dg)**2)", op=T + "mean", badge="×6", loop=(6, 1, 1), desc="偽物のスコアを 1 に近づける。1 回目が DiscriminatorS、2〜6 回目が DiscriminatorP。")]]),
             *([subband()] if IS else [])],
            [n("all", "合計", "loss_gen_all = ", fam="output", op=T + "add", desc="L = L_gen + L_fm + L_mel×45 + L_dur + L_kl×1.0" + (" + L_subband" if IS else ""))],
            *([[n("dgen", "loss_dur_gen", "loss_dur_gen, losses_dur_gen = generator_loss(", fam="output", fn=(LOSSES, "generator_loss"), call=1, new="VITS2 で追加。", desc="継続長の識別器に、予測した長さを本物と判定させるための損失。", kids=[
                [n("l", "(1 − D(ŵ))²", "l = torch.mean((1-dg)**2)", op=T + "mean", desc="予測した長さのスコアを 1 に近づける。")]])],
               [n("add", "合計に足す", "loss_gen_all += loss_dur_gen", fam="output", op=T + "add", new="VITS2 で追加。", desc="6 つ目の損失を足して、最終的な損失にする。")]] if DU else []),
            [back("g", "Generator 側")]]),
    ]
    if BV and not ML:
        steps_bv(t, back)
    return bert_secs(True) + [
        {"file": MODELS, "qual": "SynthesizerTrn.forward", "title": "SynthesizerTrn.forward", "mod": "", "nodes": g},
        {"file": TRAIN, "qual": "train_and_evaluate", "title": "train_and_evaluate（1 step の後半）", "mod": "", "nodes": t,
         "range": ["l_length,", "scaler.update()"]},
    ]


def infer_tree():
    mix = [[sdp(True, "sdp", "logw = self.sdp(x, x_mask, g=g, reverse=True", ret=1, new="" if SB else "VITS の予測器も一緒に使う。"),
            dp_v2("self.dp(x, x_mask, g=g) * (1 - sdp_ratio)", ret=1)],
           [n("mix", "割合で混ぜる", "logw = self.sdp(", fam="router", op=T + "add", new="" if SB else "Bert-VITS2 で追加。2 つの予測を <code>sdp_ratio</code> の割合で混ぜる。",
              desc=f"logw = sdp × sdp_ratio + dp × (1 − sdp_ratio)。ここでは{'、推論 API の既定値' if ML else ' WebUI の既定値'} {TRACE['utt']['opts'].get('sdp_ratio')} を使った。")]] if BV else []
    g = [
        *([spk()] if BV else []), *([cond_node()] if PP else []), enc_p(),
        n("dur", "継続長を決める", "x_dp = self._prepare_prosody_input(" if PP else "logw = self.sdp(" if BV else "logw = self.dp(x, x_mask, g=g)" if DD else "logw = self.dp(x, x_mask, g=g, reverse=True", new="乱数を使わないので、同じ文なら長さは毎回同じになる。" if V2 else "2 種類の予測器の答えを混ぜて決める。" if BV and not SB else "", to="w_ceil = torch.ceil(w)", fam="router", sub="テキスト → フレーム数", desc="学習時の MAS の代わりに、Duration Predictor で各音素の長さを決める。", kids=[
            *([[prosody()]] if PP else []),
            *(mix if BV else [[dp_v2("logw = self.dp(x, x_mask, g=g)") if DD else sdp(True)]]),
            [n("exp", "e^logw × length_scale", "w = torch.exp(logw)", op=T + "exp", desc="対数から元に戻し、<code>length_scale</code> を掛ける。大きくするとゆっくり話す。")],
            [n("ceil", "torch.ceil", "w_ceil = torch.ceil(w)", op=T + "ceil", desc="切り上げて整数のフレーム数にする。")]]),
        n("path", "対応行列を作る", "y_lengths = torch.clamp_min(", to="attn = commons.generate_path(", fam="router", sub="w_ceil → attn", desc="決めた長さから、音素とフレームの対応行列を作る。", kids=[
            [n("yl", "フレーム数の合計", "y_lengths = torch.clamp_min(", op=T + "clamp_min", desc="全音素の長さを足したものが出力フレーム数 T_y。")],
            [seq_mask("ym", "y_mask = ")],
            [n("am", "attn_mask", "attn_mask = ", op=T + "unsqueeze", desc="有効なマスだけ 1。")],
            [n("gp", "generate_path", "attn = commons.generate_path(", fam="router", fn=(COMMONS, "generate_path"), desc="長さの累積和から、階段状の 0/1 行列を作る。", kids=[
                [n("cs", "torch.cumsum", "cum_duration = torch.cumsum(", op=T + "cumsum", desc="各音素の終わりのフレーム番号。")],
                [n("sm", "sequence_mask", "path = sequence_mask(", desc="終わりの位置まで 1 で埋める。")],
                [n("df", "隣との差", "path = path - F.pad(", op=F + "pad", desc="1 つ前の音素の分を引くと、自分の担当区間だけが 1 で残る。")],
                [n("tr", "transpose", "path = path.unsqueeze(1)", op=T + "transpose", desc="[b, 1, T_y, T_x] に並べ直す。")]])]]),
        expand(),
        n("sample", "z_p をサンプリング", "z_p = m_p + torch.randn_like(", fam="embedding", op=T + "randn_like", sub="m_p + ε·e^logs_p·noise", desc=f"事前分布から z_p を 1 つ取り出す。<code>noise_scale</code>（{'推論 API の既定値は 0.6' if ML else 'WebUI の既定値は 0.6' if BV else 'infer の既定値は 0.4' if PP else 'infer の既定値は 0.667' if PI else '公式ノートブックでは 0.667'}）が大きいほど変化が増える。"),
        flow(True), dec("o, o_mb = self.dec((z * y_mask)" if IS else "dec_out = self.dec((z * y_mask)" if PP else "o = self.dec((z * y_mask)", False),
    ]
    return bert_secs(False) + [{"file": MODELS, "qual": "SynthesizerTrn.infer", "title": "SynthesizerTrn.infer", "mod": "", "nodes": g}]


# =====================================================================
#  行番号・形の解決
# =====================================================================
used_keys: dict[str, set[str]] = {"train": set(), "infer": set()}
used_mods: set[str] = set()


def resolve(nd: dict, mode: str, parent: str, owner: dict, mod: str, occ: int) -> dict:
    """owner = いま読んでいる関数 {file, range, qual, key}"""
    file, rng = owner["file"], owner["range"]
    a, b = find(file, rng, nd["at"], nd["nth"])
    if nd["to"]:
        to = nd["to"] if isinstance(nd["to"], tuple) else (nd["to"], 0)
        b = find(file, (a, rng[1]), *to)[1]
    out = {"id": f"{parent}/{nd['id']}" if parent else nd["id"], "label": nd["label"], "fam": nd["fam"], "at": [a, b]}
    for k in ("sub", "badge", "desc", "op", "cfg", "loop", "stage", "alt", "altq", "main", "new"):
        if nd[k]:
            out[k] = nd[k]
    if nd["only"] is not None:
        out["only"] = nd["only"]
    if nd["ret"]:
        out["ret"] = nd["ret"]
        if nd["ret"] != 1:
            out["ret"] = nd["ret"] + "|out"
            used_keys[mode].add(pattern(out["ret"]))
            assert out["ret"] in TRACE[mode], out["ret"]
    if ex.NEW:  # 「違い」の文は、比べる相手ごとに説明のファイルにまとめてある
        out.pop("new", None)
        if t := ex.news(mode, out["id"]):
            out["new"] = t
    out["easy"] = ex.explain(mode, out["id"])
    if nd["loop"]:
        out["notes"] = ex.notes(mode, out["id"], nd["loop"][0])
        assert len(out["notes"]) == nd["loop"][0], out["id"]
    if nd["occ"] is not None:
        occ = nd["occ"]
    if occ:
        out["occ"] = occ
    name = None
    if nd["m"]:
        name = nd["m"] if not nd["m"].startswith(".") else (mod + nd["m"]).strip(".")
        assert name in TRACE["modules"], name
        out["mod"] = name
        used_mods.add(name)
    # 定義（__init__）の行
    cls = owner["qual"].split(".")[0]
    if "." in owner["qual"]:
        init_rng = None
        try:
            init_rng = func_range(file, f"{cls}.__init__")
        except StopIteration:
            pass
        if init_rng:
            pats = nd["init"] or []
            if nd["m"] and name.startswith(mod):
                attr = name[len(mod):].strip(".").split(".")[0]
                pats = pats + [f"self.{attr} =", f"self.{attr}=", f"self.{attr}.append(", f"s.{attr} =", f"s.{attr}="]
                if not any(p in l for p in pats for l in src(file)[init_rng[0] - 1:init_rng[1]]):
                    raise SystemExit(f"定義が見つからない: {name}")
            hits = []
            for p in pats:
                for i in range(init_rng[0], init_rng[1] + 1):
                    if p in src(file)[i - 1]:
                        r = list(find(file, (i, i), p))
                        if r not in hits:
                            hits.append(r)
            if hits:
                out["init"] = {"file": file, "ranges": sorted(hits)}
    if nd["fn"]:
        f, q = nd["fn"]
        r = func_range(f, q)
        sub_mod = name if name and q.split(".")[0] == TRACE["modules"][name]["cls"] else mod
        key = f"{sub_mod}|{q}"
        sub_owner = {"file": f, "range": r, "qual": q, "key": key}
        out["fn"] = {"file": f, "a": r[0], "b": r[1], "qual": q, "key": key}
        if sub_mod == mod:
            out["fn"]["shared"] = 1  # 自分のモジュールを持たない補助関数。層ごとの記録は key#k
        if nd["call"] is not None:
            out["fn"]["call"] = nd["call"]
        if key in TRACE[mode]:
            used_keys[mode].add(key)
        else:
            raise SystemExit(f"記録がない: {mode} {key}")
        child_mod, child_occ = sub_mod, 0
    else:
        sub_owner, child_mod, child_occ = owner, mod, occ
    if nd["kids"]:
        out["kids"] = [[resolve(c, mode, out["id"], sub_owner, child_mod, child_occ) for c in row] for row in nd["kids"]]
        ids = {c["id"] for row in nd["kids"] for c in row} | {"in"}
        for s, t in nd["skips"]:
            assert s in ids and t in ids, (out["id"], s, t)
        if nd["skips"]:
            out["skips"] = nd["skips"]
    return out


def build(mode: str, sections: list[dict]) -> list[dict]:
    res = []
    for i, s in enumerate(sections):
        r = func_range(s["file"], s["qual"])
        if "range" in s:
            a = find(s["file"], r, s["range"][0])[0]
            r = (a, find(s["file"], (a, r[1]), s["range"][1])[1])
        owner = {"file": s["file"], "range": r, "qual": s["qual"], "key": f"{s.get('mod', '')}|{s['qual']}"}
        used_keys[mode].add(owner["key"])
        res.append({"title": s["title"], "file": s["file"], "a": r[0], "b": r[1], "key": owner["key"], "qual": s["qual"],
                    "nodes": [resolve(nd, mode, "", owner, s.get("mod", ""), 0) for nd in s["nodes"]]})
    return res


def pattern(key: str) -> str:
    """層番号と呼び出し番号を無視した形。dec.resblocks.4|… と dec.resblocks.7|… を同じとみなす"""
    return re.sub(r"\.\d+", ".*", key.split("#")[0])


def trace_subset(mode: str) -> dict:
    """使う関数の記録だけを残す。{key: {開始行: [終わりの行, [各回の記録], 回数]}}"""
    files = {}

    def walk(nodes):
        for nd in nodes:
            if "fn" in nd:
                files[pattern(nd["fn"]["key"])] = nd["fn"]["file"]
            for row in nd.get("kids", []):
                walk(row)
    files |= {k: "" for k in used_keys[mode] if k.endswith("|out")}
    for s in TREES[mode]:
        files[s["key"]] = s["file"]
        walk(s["nodes"])
    res = {}
    for key, lines in TRACE[mode].items():
        # 層を切り替えて見られるように、全部の層の記録を入れる
        if pattern(key) not in files:
            continue
        ends = {a: b for a, b in sorted(STMT.get(files[pattern(key)], []))}
        res[key] = {}
        for line, occs in lines.items():
            same = all(o == occs[0] for o in occs)
            res[key][line] = [ends.get(int(line), int(line)), occs[:1] if same else occs, len(occs)]
    return res


def pack(trace: dict) -> tuple[list, str]:
    """画面で使う値だけを集めて番号を振り直す"""
    if not TRACE["values"]:  # 形だけのページ
        return [], base64.b64encode(zlib.compress(b"")).decode()
    raw, new, metas, buf = (HERE / f"{MODEL}_values.bin").read_bytes(), {}, [], bytearray()

    def use(i):
        if isinstance(i, list):
            return [use(j) for j in i]
        if i not in new:
            new[i], v = len(metas), dict(TRACE["values"][i])
            if "o" in v:
                size = v["r"] * v["c"] * v.get("p", 1) * (2 if v["k"] == "wave" else 1)
                v["o"], o = len(buf), v["o"]
                buf.extend(raw[o:o + size])
            metas.append(v)
        return new[i]
    done = set()
    for fns in trace.values():
        for lines in fns.values():
            for _, occs, _ in lines.values():
                for rec in occs:
                    if id(rec) in done:
                        continue
                    done.add(id(rec))
                    for side in ("vi", "vo"):
                        rec[side] = {k: use(v) for k, v in rec[side].items()}
    return metas, base64.b64encode(zlib.compress(bytes(buf), 9)).decode()


if MT:
    import masstts_tree
    train_tree, infer_tree = masstts_tree.trees(n, T, F)
elif SN:
    import sanotts_tree
    train_tree, infer_tree = sanotts_tree.trees(n, T, F)
elif SJ:
    import sanotts_jp_tree
    train_tree, infer_tree = sanotts_jp_tree.trees(n, T, F)
TREES = {"train": build("train", train_tree()), "infer": build("infer", infer_tree())}


def count(nodes):
    return sum(1 + sum(count(r) for r in nd.get("kids", [])) for nd in nodes)


PAGE = {
    "vits": {"name": "VITS", "repo": "jaywalnut310/vits", "cfg": ["configs/ljs_base.json"], "credit": "MIT, © 2021 Jaehyeon Kim", "spec": ["線形スペクトログラム y", "[b, 513, T_y]"], "who": "公式の学習済みモデル (LJSpeech) ", "trainWho": "公式の学習済みモデル", "corpus": " (LJSpeech)",
             "opts": ["noise_scale", "noise_scale_w", "length_scale"], "trainNote": "識別器だけは初期値",
             "init": [["^(dstep|gstep/(net_d|fm|gen|all|step))$", "識別器の重みは公開されていないため、初期値（乱数）のまま動かした値です。学習が進んだ識別器の出力ではありません。"]]},
    "vits2": {"name": "VITS2", "repo": "p0p4k/vits2_pytorch", "cfg": ["configs/vits2_ljs_nosdp.json"], "diff": "VITS", "credit": "MIT, 論文をもとにした非公式実装", "spec": ["メルスペクトログラム y", "[b, 80, T_y]"], "who": "リポジトリ公開の学習済みモデル（64,000 step） (LJSpeech) ", "trainWho": "リポジトリ公開の学習済みモデル（64,000 step）", "corpus": " (LJSpeech)",
              "opts": ["noise_scale", "length_scale"], "trainNote": "継続長の識別器だけは初期値",
              "init": [["^(dstep/dur|gstep/(net_dur|dgen|add|step))$", "継続長の識別器の重みは公開されていないため、初期値（乱数）のまま動かした値です。学習が進んだ識別器の出力ではありません。"]]},
    "mb_istft_vits": {"name": "MB-iSTFT-VITS", "repo": "MasayaKawamura/MB-iSTFT-VITS", "cfg": ["configs/ljs_mb_istft_vits.json"], "diff": "VITS", "credit": "Apache-2.0, 論文の著者による実装", "spec": ["線形スペクトログラム y", "[b, 513, T_y]"], "who": "公式の学習済みモデル (LJSpeech) ", "trainWho": "公式の学習済みモデル", "corpus": " (LJSpeech)",
                      "opts": ["noise_scale", "length_scale"], "trainNote": "識別器だけは初期値",
                      "init": [["^(dstep|gstep/(net_d|fm|gen|all|step))$", "識別器の重みは公開されていないため、初期値（乱数）のまま動かした値です。学習が進んだ識別器の出力ではありません。"]]},
    "mb_istft_vits2": {"name": "MB-iSTFT-VITS2", "repo": "FENRlR/MB-iSTFT-VITS2", "cfg": ["configs/mb_istft_vits2_base.json"], "diff": "VITS2", "credit": "MIT, 非公式実装", "spec": ["メルスペクトログラム y", "[b, 80, T_y]"], "who": "公開されている韓国語モデル（Hugging Face の 94insane/TTS-MB-iSTFT-VITS2-KO）", "trainWho": "公開されている韓国語モデル（94insane/TTS-MB-iSTFT-VITS2-KO）", "corpus": "",
                       "opts": ["noise_scale", "length_scale"], "trainNote": "識別器 2 種類は初期値。このモデルが学習した声の録音は公開されていないので、同じモデルが別の乱数で合成した音声を、録音の代わりに使った", "rec": "の合成音声",
                       "init": [["^(dstep|gstep/(net_d|net_dur|fm|gen|dgen|all|add|step))$", "識別器の重みは公開されていないため、初期値（乱数）のまま動かした値です。学習が進んだ識別器の出力ではありません。"]]},
    "piper": {"name": "Piper", "repo": "OHF-Voice/piper1-gpl", "cfg": [], "diff": "VITS", "credit": "GPL-3.0, 開発元の OHF による現行版", "spec": ["線形スペクトログラム y", "[b, 513, T_y]"], "who": "開発元が公開している英語モデル（LJSpeech, medium, 1,000 epoch）", "trainWho": "開発元が公開している英語モデル（LJSpeech, medium, 1,000 epoch）", "corpus": " (medium)",
              "opts": ["noise_scale", "noise_scale_w", "length_scale"], "trainNote": "重みは識別器も含めて公開されているもの。録音の前後の無音を切り詰める前処理は省いた", "init": [],
              "plan": {"train": {"left": ["optg"], "right": ["optd"]}}},
    "piper_plus": {"name": "PiperPlus", "repo": "ayutaz/piper-plus", "cfg": [], "diff": "Piper", "credit": "MIT, Piper から派生したプロジェクト", "spec": ["線形スペクトログラム y", "[b, 513, T_y]"], "who": "学習途中の実験用モデル zs-v1（ayousanz/piper-plus-base）", "trainWho": "学習途中の実験用モデル zs-v1（ayousanz/piper-plus-base）", "corpus": " (zs-v1)",
                   "opts": ["noise_scale", "noise_scale_w", "length_scale"], "trainNote": "録音は JVNV コーパス（CC BY-SA 4.0）の話者 F2。話者ベクトルも、この録音から CAM++ で取り出した", "inferNote": "話者ベクトルは JVNV コーパス（CC BY-SA 4.0）の話者 F2 の録音から、CAM++ で取り出した。学習途中のモデルなので、乱数を変えると聞き取りにくい音声になることがある", "init": [],
                   "plan": {"train": {"pre": ["spkn", "cond"], "left": ["optg"], "right": ["optd"], "down": {"spkn": "揺らした話者ベクトル", "cond": "g"}, "io": ["話者ベクトル（CAM++）", "[b, 192]"], "inp": {"cond": "言語 ID", "enc_p": "音素 ID x", "dur": "A1, A2, A3"}},
                            "infer": {"pre": ["cond"], "down": {"cond": "g"}, "io": ["話者ベクトル（CAM++）, 言語 ID", "[b, 192], [b]"], "inp": {"enc_p": "音素 ID x", "dur": "A1, A2, A3"}}}},
    "bert_vits2": {"name": "Bert-VITS2", "repo": "fishaudio/Bert-VITS2", "cfg": ["configs/config.json"], "diff": "VITS2", "credit": "AGPL-3.0, v2.3", "spec": ["線形スペクトログラム y", "[b, 1025, T_y]"],
                   "who": "JVNV コーパスの話者 F2 で学習された公開モデル（Zuntan/JVNV-F2_Bert-VITS2_v2.3-Test）", "trainWho": "公開されている事前学習モデル v2.3", "corpus": "",
                   "opts": ["sdp_ratio", "noise_scale", "noise_scale_w", "length_scale"], "trainNote": "ファインチューニングの最初の 1 step にあたる。話者ベクトルの表だけは初期値",
                   "init": [["^spk$", "話者ベクトルの表は事前学習モデルに入っていないため、初期値（乱数）です。実際のファインチューニングでも、ここは乱数から始まります。"]]},
    "style_bert_vits2": {"name": "Style-Bert-VITS2", "repo": "litagin02/Style-Bert-VITS2", "cfg": ["configs/config_jp_extra.json"], "diff": "Bert-VITS2", "credit": "AGPL-3.0, v2.7.0 JP-Extra", "spec": ["線形スペクトログラム y", "[b, 1025, T_y]"],
                         "who": "JVNV コーパスの話者 F2 で学習された公開モデル（litagin/style_bert_vits2_jvnv）", "trainWho": "公開されている事前学習モデル JP-Extra", "corpus": "",
                         "opts": ["sdp_ratio", "noise_scale", "noise_scale_w", "length_scale"], "trainNote": "ファインチューニングの最初の 1 step にあたる。話者ベクトルの表と style_proj だけは初期値",
                         "init": [["^spk$", "話者ベクトルの表は事前学習モデルに入っていないため、初期値（乱数）です。実際のファインチューニングでも、ここは乱数から始まります。"],
                                  ["^enc_p/style$", "スタイルベクトルを受け取る層（style_proj）は事前学習モデルに入っていないため、初期値（乱数）です。実際のファインチューニングでも、ここは乱数から始まります。"]]},
    "melotts": {"name": "MeloTTS", "repo": "myshell-ai/MeloTTS", "cfg": ["melo/configs/config.json"], "diff": "Bert-VITS2", "credit": "MIT, 公式実装", "spec": ["線形スペクトログラム y", "[b, 1025, T_y]"],
                "who": "公式の英語モデル（myshell-ai/MeloTTS-English、話者 EN-US）", "trainWho": "公式の英語モデル（myshell-ai/MeloTTS-English）", "corpus": "", "toks": "単語",
                "opts": ["sdp_ratio", "noise_scale", "noise_scale_w", "length_scale"], "trainNote": "識別器 2 種類は初期値。学習の出発点にする重みはコードに書かれた配布先から取れなくなっているので、配布中の英語モデルを使った。録音は LJSpeech の 1 文を 44.1 kHz に変換したもので、話者の番号は EN-US のまま",
                "init": [["^(dstep|gstep/(net_d|net_dur|fm|gen|dgen|all|add|step))$", "識別器の重みは公開されていないため、初期値（乱数）のまま動かした値です。学習が進んだ識別器の出力ではありません。"]]},
}.get(MODEL)
if ML:
    PAGE["license"] = "録音は LJSpeech（パブリックドメイン）。"
elif BV:
    PAGE["license"] = "録音と推論モデルの学習データは JVNV コーパス（CC BY-SA 4.0）。"


if MT:
    PAGE = masstts_tree.page(TRACE["utt"])
elif SN:
    PAGE = sanotts_tree.page(TRACE["utt"])
elif SJ:
    PAGE = sanotts_jp_tree.page(TRACE["utt"])


def main() -> None:
    git = lambda *a: subprocess.run(["git", "-C", str(REPO), *a], capture_output=True, text=True, check=True).stdout.strip()
    pats = {pattern(m) for m in used_mods}
    mods = {k: {x: y for x, y in v.items() if y} for k, v in TRACE["modules"].items() if pattern(k) in pats or k in ("", "net_d", "voc")}
    for f in PAGE["cfg"]:
        src(f)
    trace = {m: trace_subset(m) for m in TREES}
    values, blob = pack(trace)
    data = {"sha": git("rev-parse", "HEAD"), "date": git("log", "-1", "--format=%cs"), "repo": PAGE["repo"], "model": PAGE["name"], "page": PAGE, "hop": HOP, "ups": UPS + [4, 4] * (IS or PP), "syms": [[16, 1]] * IS + [[64, 12]] * PP, "modsInfer": TRACE.get("modules_infer", {}),
            "dims": TRACE["dims"], "torch": TRACE["torch"], "utt": TRACE["utt"], "values": values,
            "src": SRC, "trees": TREES, "gloss": {k: list(v) for k, v in ex.GLOSS.items()}, "trace": trace, "modules": mods} | ({"links": masstts_tree.links(SRC, git, ROOT)} if MT else {})
    ex.check()
    html = (HERE / "vits_template.html").read_text(encoding="utf-8")
    back = {"bert_vits2": "bert", "style_bert_vits2": "sbv2", "melotts": "melo", "mb_istft_vits": "mbistft", "piper_plus": "piperplus", "mb_istft_vits2": ""}.get(MODEL, MODEL)  # 系統図での名前
    html = html.replace("__BACK__", back and "#" + back)
    html = html.replace("__NAME__", PAGE["name"]).replace("__LICENSE__", (REPO / ("LICENSE.md" if PP else "COPYING" if PI else "LICENSE")).read_text(encoding="utf-8").strip())
    html = html.replace("/*__DATA__*/null", json.dumps(data, ensure_ascii=False, separators=(",", ":")).replace("</", "<\\/"))
    html = html.replace("__VALUES__", blob)
    OUT.write_text(html, encoding="utf-8")
    print(f"wrote {OUT} ({OUT.stat().st_size / 1024:.0f} KB) " + ", ".join(f"{m}: {sum(count(s['nodes']) for s in t)} nodes" for m, t in TREES.items()))


if __name__ == "__main__":
    main()
