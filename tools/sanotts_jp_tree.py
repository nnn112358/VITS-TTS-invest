"""sanoTTS-jp（559K params, FSD-iSTFT / c-line）の図の定義。build_vits_viz.py が読み込む。"""

REF = "src/saanotts_jp/_param_reference.py"
DISC = "src/saanotts_jp/discriminator.py"
LOSS = "src/saanotts_jp/losses.py"
SYNTH = "scripts/synthesize_student.py"
TRAIN = "scripts/train_student.py"


def trees(n, T, F):
    def dur_block(id="blk"):
        return n(id, "DurBlock (k=5)", "for b in s.blocks:", fam="conv", fn=(REF, "DurBlock.forward"), m=".blocks.0",
                 badge="×3", loop=(3, 1, 1), sub="32 → 32ch, LayerScale",
                 desc="kernel 5 の Conv1d 2 層 + ReLU + LayerNorm + LayerScale（<code>gamma</code>）。前後の音素を見て継続長を決める。",
                 skips=[("in", "add")], kids=[
            [n("c12", "Conv1d→ReLU→Conv1d", "h = s.c2(F.relu(s.c1(x)))", fam="conv", m=".c1", sub="k=5 × 2",
               desc="kernel 5 の畳み込み 2 層。間に ReLU を挟む。")],
            [n("ln", "LayerNorm", "h = s.norm(h.transpose(1, 2)).transpose(1, 2)", fam="norm", m=".norm",
               desc="チャネル方向に正規化するため、転置して LayerNorm を掛け、元の [b, 32, T_x] に戻す。")],
            [n("add", "x + γ·h", "return x + s.gamma * h", op=T + "add", init=["s.gamma ="],
               desc="学習可能なスカラー <code>gamma</code>（LayerScale）を掛けて残差加算する。")],
        ])

    def ac_block(prefix, count, desc, id="blk"):
        return n(id, f"AcBlock (k=5)", f"for b in s.{prefix}:", fam="conv", fn=(REF, "AcBlock.forward"), m=f".{prefix}.0",
                 badge=f"×{count}", loop=(count, 1, 1), sub="48 → 48ch",
                 desc=desc, skips=[("in", "add")], kids=[
            [n("c12", "Conv1d→ReLU→Conv1d", "h = s.c2(F.relu(s.c1(x)))", fam="conv", m=".c1", sub="k=5 × 2",
               desc="kernel 5 の畳み込み 2 層 + ReLU。")],
            [n("add", "x + LayerNorm(h)", "return x + s.norm(h.transpose(1, 2)).transpose(1, 2)", fam="norm", m=".norm",
               desc="チャネル方向の LayerNorm を掛けて元の入力に足す残差ブロック。")],
        ])

    def dur_node(at):
        return n("dur", "Duration Dα", at, fam="conv", fn=(REF, "Duration.forward"), m="dur", sub="32,964 params",
                 cfg="V=57, w=32, k=5, 3 blocks", desc="音素 ID 列から、各音素の対数継続長 <code>log_d</code> を予測する超軽量 Conv 生徒。", kids=[
            [n("emb", "nn.Embedding 57→32", "h = s.emb(x).transpose(1, 2)", fam="embedding", m=".emb",
               desc="日本語 57 音素（アクセント記号含む）を 32 次元に埋め込み、[b, 32, T_x] に転置する。")],
            [dur_block()],
            [n("proj", "Conv1d 32→1", "return s.proj(h).squeeze(1)", fam="conv", m=".proj",
               desc="1×1 畳み込みで音素ごとの <code>log_d</code>（[b, T_x]）を出す。")],
        ])

    def ac_node(at):
        return n("ac", "Acoustic Aβ", at, fam="conv", fn=(REF, "Acoustic.forward"), m="ac", sub="194,736 params → 40ch",
                 cfg="V=57, w=48, P=88, cdim=40, token=3, frame=5",
                 desc="音素列をトークン段（3 層）で文脈化 → 長さ展開 + 音素内位置埋め込み → フレーム段（5 層）で 40 次元の潜在表現 <code>c</code>（c-line）を作る。", kids=[
            [n("emb", "nn.Embedding 57→48", "h = s.emb(x).transpose(1, 2)", fam="embedding", m=".emb",
               desc="音素 ID を 48 次元に埋め込む。")],
            [ac_block("token", 3, "音素レート（長さ T_x）の残差ブロック 3 層。長さ展開の前に前後の音素文脈を混ぜる。", id="tok_blk")],
            [n("rep", "repeat_interleave", "h = torch.repeat_interleave(", fam="router", op=T + "repeat_interleave", sub="T_x → T_y",
               desc="各音素ベクトルを継続長 <code>d</code> フレーム分だけ繰り返してフレーム列（86.13 fps）に展開する。パラメータ 0。")],
            [n("pos", "音素内位置 + pos", "idx = torch.cat([", to="h = h + s.pos(idx).t().unsqueeze(0)", fam="embedding", m=".pos", sub="P=88 → 48ch",
               desc="各音素の何フレーム目か（0, 1, 2, …）を埋め込み表 <code>pos</code>（88 エントリ）で引き、展開後の特徴に足す。")],
            [ac_block("frame", 5, "フレームレート（長さ T_y）の残差ブロック 5 層。フレーム間の滑らかな遷移を作る。", id="fr_blk")],
            [n("out", "Conv1d 48→40", "return s.out(h)", fam="conv", m=".out", sub="1×1, bias=False",
               desc="40 次元の潜在インターフェース <code>c</code>（c-line）へ射影する。")],
        ])

    def dec_node(at):
        return n("dec", "Decoder Gγ (FSD)", at, fam="conv", fn=(REF, "Decoder.forward"), m="dec", sub="331,308 params → 1539ch",
                 cfg="W=76, E=304, K=7, R=12, CIN=40, r=48, 5 blocks",
                 desc="フレームレートの ConvNeXt1d デコーダ。40ch の潜在表現 <code>c</code> から rank-12 FiLM 条件付き 5 層を通し、低ランク出力ヘッドで 513 振幅 + 1026 位相（cos/sin）を予測する。", kids=[
            [n("inp", "Conv1d 40→76", "h = s.inp(c)", fam="conv", m=".inp", sub="k=3",
               desc="40ch の <code>c</code> をデコーダ幅 76ch に広げる。")],
            [n("blk", "FSD ConvNeXt1d + FiLM", "for i in range(5):", to="h = h + s.gamma[i] *", fam="conv", badge="×5", loop=(5, 1, 1),
               sub="dw k=7, pw 76→304→76, rank-12",
               desc="Depthwise Conv1d (k=7) + rank-12 FiLM 条件（<code>cup(cdown(c))</code>）+ 4 倍拡張 Pointwise MLP（76→304→76, GELU）+ LayerScale。",
               skips=[("in", "upd")], kids=[
                [n("film", "rank-12 FiLM", "g = s.cup[i](s.cdown[i](c))", fam="embedding", m=".cdown.0", sub="40→12→76",
                   desc="元の潜在 <code>c</code> を rank-12 に圧縮してから 76ch に戻し、各層で加算する条件ベクトルを作る。")],
                [n("upd", "dw + pw1 + GELU + pw2", "h = h + s.gamma[i] *", fam="conv", m=".dw.0", init=["s.dw  =", "s.pw1 =", "s.pw2 ="],
                   desc="Depthwise 畳み込みに FiLM 条件を足し、76→304→76 の Pointwise 畳み込み + GELU を通して LayerScale 付きで残差加算する。")],
            ])],
            [n("head", "低ランク出力ヘッド", "o = s.hout(F.gelu(s.hdown(h)))", fam="conv", m=".hdown", sub="76 → 48 → 1539",
               desc="76ch → rank-48 → 1539ch（513×3）の 2 段 1×1 畳み込みでパラメータ数を大幅に削減する。")],
            [n("split", "mag / cos / sin 分割", "mag, cos, sin = o[:, :513]", op=T + "Tensor.__getitem__",
               desc="1539ch を 513 帯域の振幅 <code>mag</code>・位相 <code>cos</code>・位相 <code>sin</code> に 3 等分する。")],
        ])

    def istft_node(at):
        return n("istft", "Decoder.istft", at, fam="output", fn=(REF, "Decoder.istft"), sub="n_fft=1024, hop=256",
                 desc="振幅と cos/sin から複素スペクトログラムを組み、逆短時間フーリエ変換（iSTFT）で 22.05 kHz の PCM 波形（256·T_y サンプル）に戻す。", kids=[
            [n("cplx", "torch.complex", "S = torch.complex(", op=T + "complex",
               desc="<code>mag * cos</code> を実部、<code>mag * sin</code> を虚部にした複素スペクトログラム <code>S</code> を作る。")],
            [n("inv", "torch.istft", "return torch.istft(", fam="output", op=T + "istft",
               desc="Hann 窓（1024 点）・hop 256 で波形に復元する。<code>length=T*256</code> で教師とサンプル数を厳密に一致させる。")],
        ])

    def infer_tree():
        return [
            {"file": SYNTH, "qual": "synthesize", "title": "sanoTTS-jp 推論（synthesize_student.py）", "nodes": [
                dur_node("log_d = duration(x)"),
                n("len", "継続長スケール & 丸め", "r = torch.exp(log_d)", to="d_hat = torch.clamp(", fam="router", op=T + "clamp", sub="s_v=1.2187, [1, 80]",
                  desc="<code>exp(log_d)</code> にキャリブレーション係数 <code>s_v=1.2187</code> を掛けて四捨五入し、1〜80 フレームに収める。"),
                ac_node("c = acoustic(x, d_hat)"),
                dec_node("mag, cos, sin = decoder(c)"),
                istft_node("pcm = Decoder.istft(mag, cos, sin)[0].cpu().numpy()"),
            ]},
        ]

    def disc_node(id, at, call_idx):
        return n(id, "FirstDifferenceDiscriminator", at, fam="conv", fn=(DISC, "FirstDifferenceDiscriminator.forward"), m="disc", call=call_idx,
                 sub="3 スケール・一次差分", desc="波形の一次差分 <code>Δy[t] = y[t] - y[t-1]</code> を取り、3 つの時間スケール（AvgPool1d で順次 1/2）で真偽を判定する識別器。", kids=[
            [n("scales", "forward_scales", "per_scale = self.forward_scales(wav)", fam="conv", fn=(DISC, "FirstDifferenceDiscriminator.forward_scales"), call=call_idx,
               desc="一次差分を取ってから 3 つの ScaleDiscriminator に通す。", kids=[
                [n("diff", "一次差分 Δy", "h = self.first_difference(wav)", fam="router", fn=(DISC, "FirstDifferenceDiscriminator.first_difference"), call=call_idx,
                   desc="<code>torch.diff(wav, dim=-1)</code> で高周波（歯擦音など）を強調する。")],
                [n("sub", "ScaleDiscriminator ×3", "for i, sub in enumerate(self.subs):", to="out.append(sub(h))", fam="conv", badge="×3", loop=(3, 1, 1),
                   fn=(DISC, "ScaleDiscriminator.forward"), m=".subs.0", call=call_idx,
                   desc="各スケールの 1D 畳み込み識別器。特徴マップリスト <code>feats</code> も返す。", kids=[
                    [n("conv", "Conv1d + LeakyReLU", "for conv in self.convs:", to="feats.append(h)", fam="conv", m=".convs.0",
                       desc="ストライド付き Conv1d 層を順に通し、各層の活性化後を Feature Matching 用に保存する。")],
                    [n("post", "post Conv1d", "return self.post(h), feats", fam="conv", m=".post",
                       desc="1ch の真偽スコアを出力する。")],
                ])],
            ])],
        ])

    def train_tree():
        erho = n("erho", "Erho (教師潜在圧縮)", "return s.l2(torch.tanh(s.l1(z)))", fam="embedding", m=".l1", init=["s.l1 =", "s.l2 ="], sub="192→64→40 (14,952 params)",
                 desc="学習専用ボトルネック。教師（PiperPlus）の 192ch 潜在表現 <code>z</code> を 40ch の契約インターフェース <code>c_t</code> に写す。Stage 4 では凍結。")
        dloss = n("dloss", "duration_loss (式 2)", "huber = F.huber_loss(", to="return total,", fam="output", sub="Huber + 発話長保存",
                  desc="音素ごとの <code>Huber_0.25(log_d, log d_T)</code> に加え、発話全体の長さの対数二乗誤差 <code>λ_T [log Σ r - log Σ d_T]²</code> を足す。")
        gan_g = n("gan_g", "生成器更新 (式 6)", "d_fake, f_fake = disc(y_hat)", to="opt_g.step()", fam="output", sub="STFT + L1 + c-anchor + GAN",
                  desc="Predicted-code mixing で生成した波形 <code>y_hat</code> を識別器にかけ、<code>joint_loss</code> で Acoustic + Decoder を同時更新する。", kids=[
            [disc_node("df", "d_fake, f_fake = disc(y_hat)", 0),
             disc_node("dr", "_, f_real = disc(y)", 1)],
            [n("jloss", "joint_loss", "loss, log = joint_loss(", fam="output", fn=(LOSS, "joint_loss"), sub="λ_w=0.1, λ_S=0.5, λ_c=0.5",
               desc="マルチ解像度 STFT 損失（512/1024/2048）+ 波形 L1 + 潜在アンカー L1（<code>c_h</code> と <code>c_t</code>）+ LSGAN + Feature Matching。", kids=[
                [n("gloss", "generator_loss", "g, log = generator_loss(", fam="output", fn=(LOSS, "generator_loss"),
                   desc="波形 L1・マルチ解像度 STFT・敵対損失・Feature Matching の加重和。", kids=[
                    [n("stft", "multi_resolution_stft_loss", "stft = multi_resolution_stft_loss(y_hat, y_target)", fam="output", fn=(LOSS, "multi_resolution_stft_loss"),
                       desc="3 解像度（FFT 512/1024/2048）で Spectral Convergence と対数振幅 L1 を計算する。")],
                ])],
            ])],
            [n("stepg", "backward + clip + step", "opt_g.zero_grad(set_to_none=True)", to="opt_g.step()", fam="output",
               desc="勾配ノルムを 5.0 でクリップして <code>Aβ</code> と <code>Gγ</code> を更新する。")],
        ])
        gan_d = n("gan_d", "識別器更新", "d_real, _ = disc(y)", to="opt_d.step()", fam="output", sub="LSGAN",
                  desc="教師波形 <code>y</code> を 1、生成波形 <code>y_hat.detach()</code> を 0 に近づけるよう識別器を更新する。", kids=[
            [disc_node("dr2", "d_real, _ = disc(y)", 2),
             disc_node("df2", "d_f, _ = disc(y_hat.detach())", 3)],
            [n("dl", "discriminator_loss", "loss_d, _ = discriminator_loss(d_real, d_f)", fam="output", fn=(LOSS, "discriminator_loss"),
               desc="<code>mean((d_real - 1)² + d_fake²)</code> の最小二乗 GAN 損失。")],
            [n("stepd", "backward + step", "opt_d.zero_grad(set_to_none=True)", to="opt_d.step()", fam="output",
               desc="識別器 <code>FirstDifferenceDiscriminator</code> の重みを更新する。")],
        ])
        return [
            {"file": REF, "qual": "Duration.forward", "mod": "dur", "title": "Duration Dα (32,964 params)", "nodes": [
                n("d_emb", "nn.Embedding 57→32", "h = s.emb(x).transpose(1, 2)", fam="embedding", m=".emb", desc="音素 ID を 32ch に埋め込む。"),
                dur_block("d_blk"),
                n("d_proj", "Conv1d 32→1", "return s.proj(h).squeeze(1)", fam="conv", m=".proj", desc="対数継続長 <code>log_d</code> を出力する。"),
            ]},
            {"file": LOSS, "qual": "duration_loss", "title": "継続長損失 (式 2)", "nodes": [dloss]},
            {"file": REF, "qual": "Erho.forward", "mod": "erho", "title": "教師潜在圧縮 Eρ（学習専用・凍結）", "nodes": [erho]},
            {"file": REF, "qual": "Acoustic.forward", "mod": "ac", "title": "Acoustic Aβ (194,736 params)", "nodes": [
                n("a_emb", "nn.Embedding 57→48", "h = s.emb(x).transpose(1, 2)", fam="embedding", m=".emb", desc="音素 ID を 48ch に埋め込む。"),
                ac_block("token", 3, "音素レート 3 層。", id="a_tok_blk"),
                n("a_rep", "repeat_interleave", "h = torch.repeat_interleave(", fam="router", op=T + "repeat_interleave", desc="継続長ぶんフレーム展開。"),
                n("a_pos", "音素内位置 + pos", "idx = torch.cat([", to="h = h + s.pos(idx).t().unsqueeze(0)", fam="embedding", m=".pos", desc="音素内位置埋め込みを加算。"),
                ac_block("frame", 5, "フレームレート 5 層。", id="a_fr_blk"),
                n("a_out", "Conv1d 48→40", "return s.out(h)", fam="conv", m=".out", desc="生徒潜在 <code>c_h</code> を出力。"),
            ]},
            {"file": REF, "qual": "Decoder.forward", "mod": "dec", "title": "Decoder Gγ (331,308 params)", "nodes": [
                n("g_inp", "Conv1d 40→76", "h = s.inp(c)", fam="conv", m=".inp", desc="40ch → 76ch。"),
                n("g_blk", "FSD ConvNeXt1d + FiLM", "for i in range(5):", to="h = h + s.gamma[i] *", fam="conv", badge="×5", loop=(5, 1, 1),
                  desc="5 層の ConvNeXt1d + rank-12 FiLM。", skips=[("in", "upd")], kids=[
                    [n("film", "rank-12 FiLM", "g = s.cup[i](s.cdown[i](c))", fam="embedding", m=".cdown.0", desc="40→12→76 の条件ベクトル。")],
                    [n("upd", "dw + pw1 + GELU + pw2", "h = h + s.gamma[i] *", fam="conv", m=".dw.0", init=["s.dw  =", "s.pw1 =", "s.pw2 ="], desc="Depthwise + Pointwise MLP + LayerScale。")],
                ]),
                n("g_head", "低ランク出力ヘッド", "o = s.hout(F.gelu(s.hdown(h)))", fam="conv", m=".hdown", desc="76 → 48 → 1539。"),
                n("g_sp", "mag / cos / sin", "mag, cos, sin = o[:, :513]", op=T + "Tensor.__getitem__", desc="513×3 に分割。"),
            ]},
            {"file": TRAIN, "qual": "_gan_step", "title": "Stage 4 結合蒸留 GAN ステップ", "nodes": [gan_g, gan_d]},
        ]

    return train_tree, infer_tree


def page(u):
    return {
        "name": "sanoTTS-jp",
        "repo": "ayutaz/sanoTTS-jp",
        "cfg": [],
        "first": "dur",
        "credit": "MIT（コード）。モデルの重みは独自ライセンス（LicenseRef-sanoTTS-jp-Model-1.0）",
        "who": "公式リリース v1.0.0 の Stage 4 学習済みモデル（saanotts-jp-v4-stage4.pt, 559,008 params）",
        "trainWho": "公式リリース v1.0.0 の Stage 4 学習済みモデル（5 モジュールすべて学習済み）",
        "corpus": "",
        "opts": ["s_v", "beta"],
        "inferNote": f"かな中間表現「{u['intermediate']}」から凍結テーブルで 53 音素 ID に変換し、Duration → Acoustic → FSD Decoder → iSTFT を実行した。",
        "trainNote": "教師（PiperPlus）の中間潜在パックは非公開のため、教師潜在 z には標準正規乱数 [1, 192, T_y]、教師波形には推論出力を用いて Stage 4 結合蒸留 1 step を再現した。Eρ と識別器を含む全 5 モジュールの重みは公式学習済み値。",
        "init": [],
        "plan": {
            "infer": {
                "cols": [
                    {"title": "音素 → 40ch 潜在 (c-line)", "io": ["音素 ID x（かな中間表現）", "[1, T_x]"], "ids": ["dur", "len", "ac"], "down": {"dur": "log_d", "len": "d_hat"}},
                    {"title": "FSD デコーダ → 波形", "io": None, "ids": ["dec", "istft"], "down": {"dec": "mag, cos, sin"}, "out": ["22.05 kHz PCM", "[1, 256·T_y]"]},
                ],
                "links": [["ac", "dec", "c [1, 40, T_y]", "cross"]],
                "cut": {},
            },
            "train": {
                "cols": [
                    {"title": "生徒 3 モジュール + 教師圧縮 Eρ", "io": ["音素 ID x / 教師 z", "[1, T_x] / [1, 192, T_y]"], "ids": ["d_emb", "d_blk", "d_proj", "dloss", "erho", "a_emb", "a_tok_blk", "a_rep", "a_pos", "a_fr_blk", "a_out"], "down": {}},
                    {"title": "FSD デコーダ + 結合 GAN 更新", "io": None, "ids": ["g_inp", "g_blk", "g_head", "g_sp", "gan_g", "gan_d"], "down": {}},
                ],
                "links": [["a_out", "g_inp", "mix(c_h, c_t)", "cross"]],
                "cut": {},
            },
        },
    }
