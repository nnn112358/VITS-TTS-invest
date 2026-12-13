"""sanoTTS（amy-en-1p46m, 1,454,284 params, Piper-Lite / z-line）の図の定義。build_vits_viz.py が読み込む。"""

DUR = "tools/train_roota_piper_duration_student.py"
LAT = "tools/train_roota_piper_latent_student.py"
DEC = "tools/train_roota_piper_decoder_student.py"


def trees(n, T, F):
    def dur_section():
        blk = n("blk", "ResidualConvBlock (k=5)", "for block in self.blocks:", to="x = block(x, mask)", fam="conv",
                fn=(DUR, "ResidualConvBlock.forward"), m=".blocks.0", badge="×3", loop=(3, 1, 1), sub="64 → 64ch, SiLU",
                desc="kernel 5 の Conv1d 2 層 + SiLU + LayerScale（<code>scale</code>）。マスクを掛けてパディングを 0 に保つ。",
                skips=[("in", "add")], kids=[
            [n("mask", "mask_f", "mask_f = mask.unsqueeze(1).to(x.dtype)", op=T + "Tensor.unsqueeze",
               desc="有効トークンの 0/1 マスクを [b, 1, T_x] に広げる。")],
            [n("add", "x + scale·net(x)", "return (x + self.scale * self.net(x * mask_f)) * mask_f", fam="conv", m=".net",
               init=["self.scale ="], desc="Conv1d(64→64, k=5) → SiLU → Conv1d(64→64, k=5) に学習係数 <code>scale</code> を掛けて残差加算する。")],
        ])
        return {"file": DUR, "qual": "DurationStudent.forward", "mod": "dur", "title": "DurationStudent (135,940 params)", "nodes": [
            n("d_emb", "Embedding + 3 位置特徴", "positions = torch.linspace(", to="x = self.input_proj(torch.cat([x, features], dim=1))",
              fam="embedding", m=".embedding", sub="129→64 + [pos, len, valid] → 64",
              desc="音素埋め込み 64ch に、文内位置 <code>positions</code>・対数長 <code>length_hint</code>・有効マスク <code>valid_hint</code> の 3ch を結合し、1×1 Conv1d（67→64）で射影する。"),
            blk,
            n("d_out", "Conv1d 64→1 (log_dur)", "log_duration = self.output(x).squeeze(1)", to="return log_duration * mask.to(",
              fam="conv", m=".output", sub="対数継続長", desc="音素ごとの <code>log(1 + d)</code> を出力する。"),
        ]}

    def ac_section():
        def rblk(id, prefix, count, desc):
            return n(id, f"ResidualConvBlock (k=5)", f"for block in self.{prefix}:", to="= block(",
                     fam="conv", fn=(LAT, "ResidualConvBlock.forward"), m=f".{prefix}.0", badge=f"×{count}", loop=(count, 1, 1),
                     sub="64 → 64ch, SiLU", desc=desc, skips=[("in", "add")], kids=[
                [n("add", "x + scale·net(x)", "return x + self.scale * self.net(x)", fam="conv", m=".net",
                   init=["self.scale ="], desc="Conv1d(64→64, k=5) → SiLU → Conv1d(64→64, k=5) に学習係数 <code>scale</code> を掛けて残差加算する。")],
            ])
        return {"file": LAT, "qual": "ContextualLatentStudent.forward", "mod": "ac", "title": "ContextualLatentStudent (318,023 params)", "nodes": [
            n("a_tok_in", "音素 Embedding + 位置/長さ", "token_pos = torch.linspace(", to="token_x = self.token_input_proj(torch.cat(",
              fam="embedding", m=".embedding", sub="145→64 + [pos, dur] → 64",
              desc="音素埋め込み 64ch に、トークン位置と対数継続長ヒント（2ch）を結合して 1×1 Conv1d（66→64）に通す。"),
            rblk("a_tok", "token_blocks", 3, "音素レート（長さ T_x）の残差ブロック 3 層。展開前に前後音素の文脈を混ぜる。"),
            n("a_rep", "repeat_interleave", "contextual_tokens = token_x.squeeze(0).transpose(0, 1)", to="expanded_context = torch.repeat_interleave(",
              fam="router", op=T + "repeat_interleave", sub="T_x → T_y",
              desc="文脈化した音素ベクトルを、各音素の継続長フレーム数ぶん繰り返してフレーム列（86.13 fps）に展開する。"),
            n("a_fr_in", "フレーム位置特徴 + 射影", "x = expanded_context.transpose(0, 1).unsqueeze(0)", to="x = self.frame_input_proj(torch.cat(",
              fam="conv", m=".frame_input_proj", sub="64 + 3 → 64ch",
              desc="展開後特徴 64ch に、文内位置・音素位置・音素内進行率（<code>frame_pos, token_pos, duration_pos</code>）の 3ch を結合して 64ch へ射影する。"),
            rblk("a_fr", "frame_blocks", 4, "フレームレート（長さ T_y）の残差ブロック 4 層。時間変化の滑らかなフレーム表現を作る。"),
            n("a_out", "Conv1d 64→192 (z)", "return self.output(x).squeeze(0).transpose(0, 1)", fam="conv", m=".output",
              sub="192ch 潜在 z", desc="Piper/VITS 教師の潜在空間と同じ 192 次元の潜在表現 <code>z</code> を出力する。"),
        ]}

    def res_bank(idx, ch):
        specs = [(3, "1, 2"), (5, "2, 6"), (7, "3, 12")]
        return n(f"res{idx}", f"PiperResidualBank ({ch}ch)", f"x = self.stage{idx}_affine(self.res{idx}(x))",
                 fam="conv", fn=(DEC, "PiperResidualBank.forward"), m=f".res{idx}.0", badge="3 枝",
                 sub="k=3, 5, 7 の平均",
                 desc=f"カーネル幅 k=3 / 5 / 7（膨張率 1,2 / 2,6 / 3,12）の 3 つの残差ブロックを並列に通して平均する（HiFi-GAN / Piper の MRF を軽量化）。", kids=[
            [n("blk", "PiperResidualBlock", "for block in self.blocks:", to="branch_sum = value if branch_sum is None else branch_sum + value",
               fam="conv", fn=(DEC, "PiperResidualBlock.forward"), m=".blocks.0", badge="×3", loop=(3, 1, 1),
               sub="conv1 + conv2 (膨張)", desc="LeakyReLU → 膨張 Conv1d → 残差を 2 段重ねたブロック。", skips=[("in", "c2")], kids=[
                [n("c1", "act0 → conv1 + x", "y = self.conv1(self.act0(x)) + x", fam="conv", m=".conv1",
                   desc="LeakyReLU の後に 1 段目の膨張畳み込みを通して残差加算。")],
                [n("c2", "act1 → conv2 + y", "y = self.conv2(self.act1(y)) + y", fam="conv", m=".conv2",
                   desc="LeakyReLU の後に 2 段目の膨張畳み込みを通して残差加算。")],
            ])],
            [n("div", "÷ 3", "return branch_sum / float(self.scale_divisor)", op=T + "div",
               desc="3 つの枝の和を 3 で割って平均する。")],
        ])

    def dec_section():
        return {"file": DEC, "qual": "DecoderStudent.forward", "mod": "dec", "title": "DecoderStudent (Piper-Lite, 1,000,321 params)", "nodes": [
            n("g_pre", "Conv1d 192→192 (k=7)", "x = self.pre_affine(self.pre(latent))", fam="conv", m=".pre",
              sub="入口畳み込み", desc="192ch の潜在 <code>z</code> を kernel 7 の Conv1d に通す。"),
            n("g_up0", "Upsample 1 (×8)", "x = self.up0(self.act_pre(x))", fam="conv", m=".up0", badge="×8",
              sub="192 → 96ch", desc="LeakyReLU + ConvTranspose1d (stride=8) で時間長を 8 倍にし、チャネルを半分にする。"),
            res_bank(0, 96),
            n("g_up1", "Upsample 2 (×8)", "x = self.up1(self.act_up0(x))", fam="conv", m=".up1", badge="×8",
              sub="96 → 48ch", desc="2 段目の転置畳み込み (stride=8)。ここまでで 64 倍。"),
            res_bank(1, 48),
            n("g_up2", "Upsample 3 (×4)", "x = self.up2(self.act_up1(x))", fam="conv", m=".up2", badge="×4",
              sub="48 → 24ch", desc="3 段目の転置畳み込み (stride=4)。合計 8×8×4 = 256 倍（22.05 kHz）。"),
            res_bank(2, 24),
            n("g_post", "Conv1d 24→1 + tanh", "pre_tanh = self.post(self.act_post(x))", to="audio = torch.tanh(pre_tanh)",
              fam="output", m=".post", sub="22.05 kHz PCM", desc="24ch を 1ch の波形にまとめ、<code>tanh</code> で −1〜1 に収める。"),
        ]}

    def infer_tree():
        return [dur_section(), ac_section(), dec_section()]

    def train_tree():
        mpd_sec = {"file": DEC, "qual": "MultiPeriodDiscriminator.forward", "mod": "mpd", "title": "MultiPeriodDiscriminator（学習時・5 周期）", "nodes": [
            n("mpd_p", "PeriodDiscriminator ×5", "for discriminator in self.discriminators:", to="features.append(feature)",
              fam="conv", fn=(DEC, "PeriodDiscriminator.forward"), m=".discriminators.0", badge="×5", loop=(5, 1, 1),
              sub="p = 2, 3, 5, 7, 11", desc="1D 波形を周期 p で 2D に折り返し、2D 畳み込みで周期構造の真偽を判定する（HiFi-GAN / VITS と同じ MPD）。", kids=[
                [n("fold", "周期 p で 2D に折り返す", "pad = (self.period -", to="x = audio.reshape(",
                   fam="router", op=T + "Tensor.reshape", desc="長さを p の倍数にパディングし、[b, 1, T/p, p] に変形する。")],
                [n("c2d", "Conv2d + LeakyReLU ×4", "for layer in self.layers:", to="features.append(x)",
                   fam="conv", m=".layers.0", desc="時間方向に 2D 畳み込みを重ね、各層の特徴マップを保存する。")],
                [n("post", "post Conv2d", "score = self.post(x)", to="return score, features",
                   fam="output", m=".post", desc="1ch の真偽スコアを返す。")],
            ]),
        ]}
        msd_sec = {"file": DEC, "qual": "MultiResolutionSpectralDiscriminator.forward", "mod": "msd", "title": "MultiResolutionSpectralDiscriminator（学習時・3 解像度）", "nodes": [
            n("msd_r", "SpectralResolutionDiscriminator ×3", "for discriminator in self.discriminators:", to="features.append(feature)",
              fam="conv", fn=(DEC, "SpectralResolutionDiscriminator.forward"), m=".discriminators.0", badge="×3", loop=(3, 1, 1),
              sub="n_fft = 1024, 2048, 512", desc="3 つの解像度の STFT 対数振幅スペクトログラムを 2D 畳み込みで判定する（UnivNet 方式 MRD）。", kids=[
                [n("stft", "STFT 対数振幅", "spec = torch.stft(", to="x = magnitude.unsqueeze(1)",
                   fam="router", op=T + "stft", desc="波形を STFT し、<code>log1p(|spec|)</code> [b, 1, freq, frames] を求める。")],
                [n("c2d", "Conv2d + LeakyReLU", "for layer in self.layers:", to="features.append(x)",
                   fam="conv", m=".layers.0", desc="時間・周波数 2D 畳み込みを重ねて各層の特徴マップを保存する。")],
                [n("post", "post Conv2d", "score = self.post(x)", to="return score, features",
                   fam="output", m=".post", desc="1ch の真偽スコアを返す。")],
            ]),
        ]}
        return [dur_section(), ac_section(), dec_section(), mpd_sec, msd_sec]

    return train_tree, infer_tree


def page(u):
    return {
        "name": "sanoTTS",
        "repo": "Ampixa/sanoTTS",
        "cfg": [],
        "first": "d_emb",
        "credit": "GPL-3.0, © 2026 Ampixa Labs（論文 arXiv:2608.21378 は CC BY 4.0）",
        "who": "公式品質パッケージ amy-en-1p46m（en_US-amy-medium 教師から蒸留, 1,454,284 params, SCOREQ 4.13 / UTMOS 4.10）",
        "trainWho": "同じ amy-en-1p46m の生徒重み（識別器 MPD / MRSD は初期値）",
        "corpus": " (en_US-amy-medium 蒸留)",
        "opts": ["max_duration"],
        "inferNote": "Piper（en_US）と同じ LJSpeech 文（LJ001-0002）を IPA 音素化し、DurationStudent → ContextualLatentStudent → DecoderStudent (Piper-Lite) で 22.05 kHz PCM を合成した。",
        "trainNote": "生徒 3 モジュールは公式学習済み重み。識別器（MPD / MRSD）の重みは公開されていないため初期値（乱数）で 1 step を動かした。",
        "init": [["^(mpd_p|msd_r)", "識別器（MPD / MRSD）の重みは公開されていないため、初期値（乱数）のまま動かした値です。"]],
        "plan": {
            "infer": {
                "cols": [
                    {"title": "音素 → 192ch 潜在 z", "io": ["IPA 音素 ID x", "[1, T_x]"], "ids": ["d_emb", "blk", "d_out", "a_tok_in", "a_tok", "a_rep", "a_fr_in", "a_fr", "a_out"], "down": {}},
                    {"title": "Piper-Lite デコーダ → 波形", "io": None, "ids": ["g_pre", "g_up0", "res0", "g_up1", "res1", "g_up2", "res2", "g_post"], "down": {}, "out": ["22.05 kHz PCM", "[1, 1, 256·T_y]"]},
                ],
                "links": [["a_out", "g_pre", "z [1, 192, T_y]", "cross"]],
                "cut": {},
            },
            "train": {
                "cols": [
                    {"title": "3 つの生徒（Duration / Acoustic / Decoder）", "io": ["IPA 音素 ID x", "[1, T_x]"], "ids": ["d_emb", "blk", "d_out", "a_tok_in", "a_tok", "a_rep", "a_fr_in", "a_fr", "a_out", "g_pre", "g_up0", "res0", "g_up1", "res1", "g_up2", "res2", "g_post"], "down": {}},
                    {"title": "識別器（MPD + MRSD）", "io": None, "ids": ["mpd_p", "msd_r"], "down": {}},
                ],
                "links": [["g_post", "mpd_p", "y_hat / y", "cross"]],
                "cut": {},
            },
        },
    }
