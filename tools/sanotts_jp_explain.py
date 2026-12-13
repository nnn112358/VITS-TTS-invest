"""sanoTTS-jp（559K params, FSD-iSTFT / c-line）の各層の「わかりやすい説明」。"""
import re


def rules(u: dict) -> list[list]:
    R: list[list] = []

    def E(pat, what, why="", look=""):
        R.append([re.compile(pat if pat.lstrip("(")[:2] in ("t:", "i:") else "[ti]:" + pat), what, why, look, 0])

    # ---- 推論: Duration ----
    E("dur$", "日本語 57 音素（アクセント記号を含む）の列から、各音素を何フレーム伸ばすか（対数継続長）を予測します。わずか 32,964 パラメータです。",
      "マイコン上でリアルタイムに動かすため、VITS の確率的継続長予測器を小さな決定論的 Conv ネットへ蒸留しています。")
    E("(dur/emb|d_emb)", "57 種類の音素 ID を 32 次元のベクトルに置き換え、[b, 32, T_x] に転置します。", "日本語の音素閉包 57 個に絞ることで埋め込み表の flash を節約しています。")
    E("(dur/blk|d_blk)$", "kernel 5 の畳み込み 2 層 + ReLU + LayerNorm + LayerScale の残差ブロックを 3 回繰り返します。",
      "前後の音素やアクセント記号（上昇・下降核・句境界）を見て自然な長さを決めます。")
    E("(dur/blk|d_blk)/c12", "kernel 5 の 1D 畳み込みを 2 層重ね、間に ReLU を挟みます。", "前後 2 音素ずつの文脈を混ぜ合わせます。")
    E("(dur/blk|d_blk)/ln", "チャネル方向に LayerNorm を掛けて値のスケールを整えます。", "小さいモデルでも学習を安定させるためです。")
    E("(dur/blk|d_blk)/add", "学習係数 gamma（LayerScale）を掛けて元の入力に足します。", "残差の寄与を滑らかに調整します。")
    E("(dur/proj|d_proj)", "32ch を 1ch に縮め、音素ごとの対数継続長 log_d を出力します。", "")
    E("len$", "exp(log_d) にキャリブレーション係数 s_v=1.2187 を掛けて四捨五入し、1〜80 フレームに収めます。",
      "教師の総発話長と一致するようにスケールを補正し、極端な長さを防ぎます。")

    # ---- 推論 / 学習: Acoustic ----
    E("ac$", "音素列と継続長から、フレームレート（86.13 fps）の 40 次元潜在表現 c（c-line）を生成します（194,736 パラメータ）。",
      "教師の 192ch 潜在 z をそのまま予測する代わりに、40ch に圧縮した契約インターフェース c を予測することで大幅に軽量化しています。")
    E("(ac/emb|a_emb)", "57 音素を 48 次元のベクトルに埋め込みます。", "")
    E("(ac/(tok|fr)_blk|a_(tok|fr)_blk)$", "音素レート（3 層）とフレームレート（5 層）の共通残差ブロック（kernel 5, 48ch）です。",
      "展開前のトークン段で前後音素の文脈とアクセントを混ぜ、展開後のフレーム段で時間変化を滑らかにします。")
    E("(ac/(tok|fr)_blk|a_(tok|fr)_blk)/c12", "kernel 5 の畳み込み 2 層 + ReLU です。", "")
    E("(ac/(tok|fr)_blk|a_(tok|fr)_blk)/add", "チャネル方向の LayerNorm を掛けて元の入力に足します。", "")
    E("(ac/rep|a_rep)", "各音素ベクトルを継続長 d フレームぶん繰り返してフレーム列（長さ T_y）に展開します。", "パラメータ 0 の Length Regulator です。")
    E("(ac/pos|a_pos)", "各音素の中で何フレーム目か（0, 1, 2, …）を 88 エントリの位置埋め込みで引き、展開後の特徴に足します。",
      "同じ音素からコピーされたフレームに「始まり・途中・終わり」の区別を与えます。")
    E("(ac/out|a_out)", "48ch から 40ch の潜在インターフェース c へ 1×1 畳み込みで射影します。", "後段の FSD デコーダに渡すコンパクトな中間表現です。")

    # ---- 推論 / 学習: Decoder (FSD) & iSTFT ----
    E("dec$", "40ch の潜在表現 c から、5 層の ConvNeXt1d + rank-12 FiLM と低ランク出力ヘッドで 513 振幅 + 1026 位相を予測します（331,308 パラメータ）。",
      "波形サンプル単位の転置畳み込みを廃止し、すべてフレームレート（86.13 fps）で計算してから iSTFT で一気に 256 倍へ戻すことで、ESP32-S3 でのリアルタイム動作を実現しています。")
    E("(dec/inp|g_inp)", "40ch の潜在 c をデコーダ幅 76ch へ kernel 3 で広げます。", "")
    E("(dec/blk|g_blk)$", "Depthwise Conv1d (k=7) + rank-12 FiLM + 4 倍拡張 Pointwise MLP (76→304→76, GELU) + LayerScale の 5 層です。",
      "全層に元の潜在 c から低ランク条件を注入することで、少ないチャネル幅でも音色と倍音構造を保ちます。")
    E("(dec/blk|g_blk)/film", "元の 40ch 潜在 c を rank-12 に圧縮してから 76ch へ戻し、各層の条件ベクトルを作ります。", "直接 40→76 を 5 層分持つよりパラメータを大幅に節約できます。")
    E("(dec/blk|g_blk)/upd", "Depthwise 畳み込みに FiLM 条件を足し、76→304→76 の Pointwise MLP と GELU を通して LayerScale 付きで残差加算します。", "")
    E("(dec/head|g_head)", "76ch → rank-48 → 1539ch（513×3）の 2 段 1×1 畳み込みです。", "76→1539 を直接つなぐと 11.7 万パラメータになりますが、rank-48 を挟むことで約 7.7 万に抑えています。")
    E("(dec/split|g_sp)", "1539ch を 513 帯域の振幅 mag・位相 cos・位相 sin に 3 等分します。", "")
    E("istft$", "予測した振幅と cos/sin から複素スペクトログラムを組み、iSTFT で 22.05 kHz PCM 波形（256·T_y サンプル）に戻します。",
      "学習パラメータ 0 の逆フーリエ変換で一気に 256 倍アップサンプルするため、マイコン上で極めて高速です。")
    E("istft/cplx", "mag * cos を実部、mag * sin を虚部にした複素スペクトログラムを作ります。", "")
    E("istft/inv", "Hann 窓（n_fft=1024）・hop 256 の逆 STFT で 256·T_y サンプルの波形を復元します。", "length=T*256 を明示して教師のフレーム規約と厳密に一致させています。")

    # ---- 学習専用: Erho, Losses, FirstDifferenceDiscriminator ----
    E("erho$", "学習専用のボトルネック（192→64→40, 14,952 params）。教師 PiperPlus の 192ch 潜在 z を 40ch の契約 c_t に圧縮します。",
      "Stage 3 でデコーダと同時に学習して c の意味を決め、Stage 4 では凍結して生徒 Aβ の教師信号として使います。")
    E("dloss$", "音素ごとの Huber_0.25 損失に、発話全体の長さの対数二乗誤差を足した継続長損失（論文 式 2）です。",
      "個々の音素誤差が打ち消し合っても文全体の尺がずれないように制約します。")
    E("gan_g$", "Predicted-code mixing（生徒 c_h と教師 c_t の混合）で生成した波形に対し、マルチ解像度 STFT + 波形 L1 + 潜在アンカー + LSGAN + Feature Matching で Aβ と Gγ を同時更新します。",
      "デコーダが生徒の予測誤差にも耐えられるようにする Stage 4 の結合蒸留です。")
    E("gan_g/jloss$", "波形損失・マルチ解像度 STFT・潜在アンカー L1（λ_c=0.5）・LSGAN・Feature Matching を合算します（論文 式 6）。", "")
    E("gan_g/jloss/gloss$", "波形 L1（λ_w=0.1）・STFT（λ_S=0.5）・敵対損失（λ_A=0.025）・Feature Matching（λ_F=0.25）の加重和です。", "")
    E("gan_g/jloss/gloss/stft", "FFT 512 / 1024 / 2048 の 3 解像度で Spectral Convergence と対数振幅 L1 を計算します。", "時間分解能と周波数分解能のバランスを取って自然な音色にします。")
    E("gan_g/stepg", "勾配ノルムを 5.0 でクリップして Acoustic と Decoder を更新します。", "")
    E("gan_d$", "教師波形を 1、生成波形を 0 に近づけるように FirstDifferenceDiscriminator を更新します。", "")
    E("gan_d/dl", "最小二乗 GAN（LSGAN）の識別器損失です。", "")
    E("gan_d/stepd", "識別器の重みを更新します。", "")
    E("(gan_g|gan_d)/(df|dr|dr2|df2)$", "波形の一次差分 Δy[t] = y[t] − y[t−1] を取り、3 スケールで真偽を判定する識別器です。",
      "一次差分を取ることで高周波（特に摩擦音・歯擦音）の破綻に敏感になります。")
    E("(gan_g|gan_d)/(df|dr|dr2|df2)/scales$", "一次差分を AvgPool1d で順次 1/2 に縮小しながら 3 つの ScaleDiscriminator に通します。", "")
    E("(gan_g|gan_d)/(df|dr|dr2|df2)/scales/diff", "torch.diff で隣り合うサンプルの差 Δy を計算します。", "1 次高域強調フィルタとして働き、高周波成分の誤差を捉えやすくします。")
    E("(gan_g|gan_d)/(df|dr|dr2|df2)/scales/sub$", "各スケールの 1D 畳み込み識別器です。", "")
    E("(gan_g|gan_d)/(df|dr|dr2|df2)/scales/sub/conv", "ストライド付き Conv1d + LeakyReLU を重ね、各層の出力を Feature Matching 用に保存します。", "")
    E("(gan_g|gan_d)/(df|dr|dr2|df2)/scales/sub/post", "最終 1ch 畳み込みで真偽スコアを出力します。", "")
    return R


def alias(mode: str, id: str) -> tuple[str, str]:
    return "vits", f"{mode[0]}:{id}"


def adapt(id: str, triple: list[str]) -> list[str]:
    return triple


def notes(mode: str, id: str, n: int, utt: dict) -> list[str] | None:
    if id.endswith("/sub"):
        return ["等倍（1×）の一次差分波形を判定します。", "AvgPool1d で 1/2 に縮小した波形を判定します。", "さらに 1/4 に縮小した波形を判定します。"][:n]
    if id in ("dec/blk", "g_blk"):
        return [f"FSD ConvNeXt1d + rank-12 FiLM の {k + 1} 層目です。" for k in range(n)]
    return [f"{k + 1} 層目の残差ブロックです。" for k in range(n)]


def gloss(G: dict) -> None:
    pass
