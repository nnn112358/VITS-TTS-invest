"""MassTTS の図の定義。build_vits_viz.py が読み込む。n() の書き方はそちらを参照。

VITS とは別のモデル（FastPitch + BERT + HiFi-GAN）なので、箱の定義も、図の並べ方も、すべてここに分けてある。
"""
import json

MODEL, MODULE, TF, DS, TOKS = (f"replace_files/{f}.py" for f in ("fs_model", "fs_modules", "bert_tsfm", "dataset", "tts_tokenizers"))
NB59, NB60 = "train_demo.ipynb#cell59", "train_demo.ipynb#cell60"
C = "nemo/collections/"
ALIGN, HELP, LOSS, ALOSS = C + "tts/modules/aligner.py", C + "tts/parts/utils/helpers.py", C + "tts/losses/fastpitchloss.py", C + "tts/losses/aligner_loss.py"
FEAT, PRIOR, GEN, HIFI = C + "asr/parts/preprocessing/features.py", C + "tts/parts/utils/tts_dataset_utils.py", C + "tts/modules/hifigan_modules.py", C + "tts/models/hifigan.py"


def trees(n, T, F):
    def seq(prefix, ids, at, mods):
        """nn.Sequential の中身。1 行で全部呼ばれるので、入出力はフックの記録を使う。mods: [(id, 見出し, 番号, 種類, 説明)]"""
        return [[n(i, lab, at, fam=fam, m=f".{prefix}.{k}", ret=f"{ids}.{prefix}.{k}".strip("."), op="torch.nn.ReLU" if "ReLU" in lab else "torch.nn.GELU" if "GELU" in lab else None, desc=desc)] for i, lab, k, fam, desc in mods]

    def fft(mod, unit):
        """FFTransformerDecoder._forward の中身"""
        attn = n("attn", "Self-Attention", "output = self.dec_attn(", fam="attention", fn=(TF, "MultiHeadAttn._forward"), m=".dec_attn", badge="1 ヘッド",
                 desc="<code>MultiHeadAttn.forward</code> は <code>_forward</code> を呼ぶだけなので、直接その中身を開く。<code>n_head=1, d_head=64</code>。", cfg="n_head=1, d_head=64, dropatt=0.1, pre_lnorm=False", skips=[("in", "ln")], kids=[
            [n("qkv", "Linear 384→192", "head_q, head_k, head_v = torch.chunk(", fam="embedding", m=".qkv_net", desc="Query, Key, Value の 64 次元 × 3 を 1 回の行列積でまとめて作り、<code>torch.chunk</code> で 3 つに分ける。")],
            [n("view", "ヘッドに分ける", "head_q = head_q.view(", to="v = head_v.permute(", op=T + "Tensor.permute", desc="[b, T, 64] → [ヘッド × b, T, 64]。ヘッドが 1 つなので、数値も並びも変わらない。")],
            [n("sc", "q·kᵀ", "attn_score = torch.bmm(q,", fam="attention", op=T + "bmm", desc=f"{unit}どうしの内積の表。")],
            [n("scale", "1/√64 を掛ける", "attn_score.mul_(self.scale)", init=["self.scale ="], op=T + "Tensor.mul_", desc="<code>scale = 1 / √d_head = 1/8</code>。")],
            [n("mask", "詰め物を −∞ に", "attn_mask = attn_mask.unsqueeze(1).to(", to="attn_score.masked_fill_(", op=T + "Tensor.masked_fill_", desc="渡されるマスクは <code>~mask</code>（True が詰め物）。今回は 1 文だけなので、どこも変わらない。")],
            [n("sm", "F.softmax", "attn_prob = F.softmax(", fam="attention", op=F + "softmax", desc="行ごとに合計 1 の重みにする。")],
            [n("dr", "Dropout", "attn_prob = self.dropatt(", m=".dropatt", desc="重みの一部を 0 にする（p=0.1）。推論では何もしない。")],
            [n("mm", "重み @ v", "attn_vec = torch.bmm(", fam="attention", op=T + "bmm", desc="重みに従って Value を足し合わせる。")],
            [n("back", "ヘッドを戻す", "attn_vec = attn_vec.view(n_head", to="attn_vec = attn_vec.permute(", op=T + "Tensor.permute", desc="[b, T, 64] に戻す。")],
            [n("o", "Linear 64→384", "attn_out = self.o_net(", fam="embedding", m=".o_net", desc="384 次元に戻す。バイアスなし。")],
            [n("od", "Dropout", "attn_out = self.drop(", m=".drop", desc="p=0.1。")],
            [n("ln", "LayerNorm(x + attn)", "output = self.layer_norm(residual + attn_out)", fam="norm", op="torch.nn.LayerNorm", m=".layer_norm", desc="足してから正規化する post-norm。")]])
        ff = n("ff", "Conv FFN", "output = self.pos_ff(output)", fam="ff", fn=(TF, "PositionwiseConvFF._forward"), m=".pos_ff", sub="384 → 1536 → 384", desc="Transformer の全結合 2 層を、kernel 3 の Conv1d に置き換えたもの（FastSpeech の FFT ブロック）。",
               cfg="d_inner=1536, kernel_size=3, dropout=0.1", skips=[("in", "ln")], kids=[
            [n("t1", "transpose", "core_out = inp.transpose(1, 2)", nth=1, op=T + "transpose", desc="Conv1d 用に [b, 384, T] にする。")],
            *seq("CoreNet", f"{mod}.layers.0.pos_ff", "core_out = self.CoreNet(core_out)", [
                ("c1", "Conv1d 384→1536", 0, "conv", "チャネルを 4 倍に広げる。kernel 3。"), ("a", "ReLU", 1, "ff", "負の値を 0 にする。"),
                ("c2", "Conv1d 1536→384", 2, "conv", "元のチャネル数に戻す。kernel 3。"), ("d", "Dropout", 3, "structure", "p=0.1。")]),
            [n("t2", "transpose", "core_out = core_out.transpose(1, 2)", nth=1, op=T + "transpose", desc="[b, T, 384] に戻す。")],
            [n("ln", "LayerNorm(x + conv)", "output = self.layer_norm(inp + core_out)", fam="norm", op="torch.nn.LayerNorm", m=".layer_norm", desc="残差を足してから正規化する。")]])
        return [
            [n("pos", "位置の符号", "pos_seq = torch.arange(", to="pos_emb = self.pos_emb(pos_seq) * mask", fam="embedding", desc="sin / cos の絶対位置の符号。学習しない。", kids=[
                [n("ar", "torch.arange", "pos_seq = torch.arange(", op=T + "arange", desc="0, 1, 2, … の位置番号。")],
                [n("pe", "PositionalEmbedding", "pos_emb = self.pos_emb(pos_seq) * mask", fam="embedding", fn=(TF, "PositionalEmbedding.forward"), m=".pos_emb", desc="Transformer の論文と同じ周期 2π〜10000·2π の波。", kids=[
                    [n("mm", "位置 × 周波数", "sinusoid_inp = torch.matmul(", fam="router", op=T + "matmul", init=["inv_freq = 1"], desc="位置番号と 192 個の周波数の、全部の組み合わせの積。")],
                    [n("cat", "sin, cos", "pos_emb = torch.cat(", op=T + "cat", desc="前半 192 次元が sin、後半 192 次元が cos。")]])]])],
            [n("in", "x + pos", "out = self.drop(inp + pos_emb + conditioning)", op=T + "add", desc="<code>conditioning</code> は話者ベクトルの入口。話者が 1 人なので 0。<code>dropemb=0.0</code> なので Dropout も働かない。")],
            [n("layer", "FFT ブロック", "out = layer(out, mask=mask)", fam="attention", fn=(TF, "TransformerLayer.forward"), m=".layers.0", badge="×6", loop=(6, 1, 1), desc="Self-Attention と Conv FFN の組。", kids=[
                [attn], [n("m1", "× mask", "output *= mask", op=T + "mul", desc="詰め物の位置を 0 にする。")],
                [ff], [n("m2", "× mask", "output *= mask", nth=1, op=T + "mul", desc="もう一度、詰め物の位置を 0 にする。")]])]]

    def enc():
        return n("enc", "Encoder", "enc_out, enc_mask = self.encoder(", fam="attention", fn=(TF, "FFTransformerEncoder.forward"), m="encoder", sub="音素 + BERT → 384 次元", main="enc_out",
                 desc="FastPitch の FFT エンコーダ。<b>MassTTS が変えたのはここ</b>で、音素の埋め込みに BERT の特徴を足してから Transformer に通す。", kids=[
            [n("emb", "nn.Embedding", "x = self.word_emb(input)", fam="embedding", m=".word_emb", sub="音素 → 384 次元", desc="音素の表は MassTTS の SplitTokenizer のもの。声母と、声調つきの韻母が 1 つずつの記号になっている。"),
             n("bert", "bert_layer", "bert_feats = self.bert_layer(bert_feats)", fam="conv", sub="1024 → 512 → 384", desc="MassTTS が追加した部分。Conv1d 3 層で、1024 次元の BERT の特徴を 384 次元に縮める。", kids=seq("bert_layer", "encoder", "bert_feats = self.bert_layer(bert_feats)", [
                 ("c1", "Conv1d 1024→512", 0, "conv", "kernel 3。前後の音素の分も見る。"), ("g1", "GELU", 1, "ff", "なめらかな活性化関数。"), ("c2", "Conv1d 512→512", 2, "conv", "kernel 3。"),
                 ("g2", "GELU", 3, "ff", "2 回目の活性化。"), ("c3", "Conv1d 512→384", 4, "conv", "1×1 の畳み込みで、音素の埋め込みと同じ次元にそろえる。")]))],
            [n("add", "音素 + BERT", "x = x + bert_feats", fam="embedding", op=T + "add", desc="ただの足し算。Bert-VITS2 の <code>x = emb + tone_emb + language_emb + bert_emb</code> と同じ考え方。")],
            [n("tf", "FFTransformer", "return self._forward(", fam="attention", fn=(TF, "FFTransformerDecoder._forward"), badge="6 層", desc="デコーダと同じ <code>_forward</code> を使う。", cfg="n_layer=6, n_head=1, d_model=384, d_head=64, d_inner=1536, kernel_size=3", kids=fft("encoder", "音素"))]])

    def predictor(id, at, mod, what, to=None):
        def layer(k):
            return n(f"l{k}", f"Conv 層 {k + 1}", "out = self.layers(out.transpose(1, 2))", fam="conv", fn=(MODULE, "ConvReLUNorm.forward"), m=f".layers.{k}", ret=f"{mod}.layers.{k}", sub="384 → 256" if k == 0 else "256 → 256", desc="Conv1d → ReLU → LayerNorm → Dropout。", kids=[
                [n("c", "Conv1d + ReLU", "out = torch.nn.functional.relu(", fam="conv", m=".conv", desc="kernel 3 の畳み込みの直後に ReLU を掛ける。")],
                [n("ln", "LayerNorm", "out = self.norm(", fam="norm", op="torch.nn.LayerNorm", m=".norm", desc="チャネル方向の正規化。前後の transpose は、チャネルを最後の軸に移すため。")],
                [n("d", "Dropout", "return self.dropout(out)", m=".dropout", desc="p=0.1。")]])
        return n(id, "TemporalPredictor", at, fam="conv", fn=(MODULE, "TemporalPredictor.forward"), m=mod, sub=what, cfg="filter_size=256, kernel_size=3, n_layers=2", desc="FastPitch の予測器。長さ用と高さ用で、同じ形のものを別々の重みで使う。", kids=[
            [n("m", "× mask", "out = enc * enc_mask", op=T + "mul", desc="詰め物の位置を 0 にする。")], [layer(0)], [layer(1)],
            [n("fc", "Linear 256→1", "out = self.fc(out) * enc_mask", fam="embedding", m=".fc", desc="音素ごとに 1 つの数にする。")],
            [n("sq", "squeeze", "return out.squeeze(-1)", op=T + "squeeze", desc="最後の軸を落として [b, T_x] にする。")]])

    def dur():
        return n("dur", "継続長の予測", "log_durs_predicted = self.duration_predictor(", to="durs_predicted = torch.clamp(", fam="router", sub="音素ごとのフレーム数", main="durs_predicted", desc="log(フレーム数 + 1) を予測し、元に戻す。VITS の確率的な予測器と違い、答えは毎回同じ。", kids=[
            [predictor("net", "log_durs_predicted = self.duration_predictor(", "duration_predictor", "log(d + 1)")],
            [n("exp", "e^x − 1, 0〜75", "durs_predicted = torch.clamp(", op=T + "clamp", init=["self.max_token_duration ="], desc="学習の正解が log(d + 1) なので、逆の計算で戻す。1 音素の上限は 75 フレーム（約 0.87 秒）。")]])

    def pitch(train):
        net = [predictor("net", "pitch_predicted = self.pitch_predictor(", "pitch_predictor", "音素ごとの高さ")]
        avg = n("avg", "average_features", "pitch = average_features(pitch.unsqueeze(1), attn_hard_dur)", fam="router", fn=(MODULE, "average_features"), sub="フレーム → 音素", desc="録音の高さはフレームごとなので、音素ごとの平均に直す。無声（0）のフレームは平均に入れない。", kids=[
            [n("st", "担当範囲の始めと終わり", "durs_cums_ends = torch.cumsum(", to="durs_cums_starts = ", op=T + "cumsum", desc="フレーム数の累積和が、各音素の終わりの位置になる。")],
            [n("nz", "0 でない数の累積", "pitch_nonzero_cums = ", op=T + "cumsum", desc="声が出ているフレームの数を、先頭から数えたもの。"), n("cs", "高さの累積", "pitch_cums = ", op=T + "cumsum", desc="高さを先頭から足していったもの。")],
            [n("s", "範囲の合計", "pitch_sums = ", op=T + "gather", desc="終わりの累積 − 始めの累積 = その音素の合計。"), n("k", "範囲の個数", "pitch_nelems = ", op=T + "gather", desc="同じ引き算で、声が出ているフレームの数を求める。")],
            [n("a", "合計 ÷ 個数", "pitch_avg = torch.where(", op=T + "where", desc="個数が 0 の音素（無声音や空白）は 0 のままにする。")]])
        src = "pitch_emb = self.pitch_emb(pitch.unsqueeze(1))" if train else "pitch_emb = self.pitch_emb(pitch_predicted.unsqueeze(1))"
        return n("pitch", "高さ", "pitch_predicted = self.pitch_predictor(", to="enc_out = enc_out + pitch_emb", fam="router", sub="音素ごとの F0", main="enc_out",
                 desc="FastPitch の名前の由来。音素ごとの声の高さを求め、ベクトルにして Encoder の出力に足す。" + ("学習では、<b>録音から測った高さ</b>のほうを足す。予測した高さは損失の計算だけに使う。" if train else "推論では予測した高さを足す。"), kids=[
            [net[0], avg] if train else net,
            [n("emb", "Conv1d 1→384", src, fam="conv", m="pitch_emb", desc="kernel 3 の畳み込みで、高さ 1 つを 384 次元のベクトルにする。")],
            [n("add", "enc_out + pitch_emb", "enc_out = enc_out + pitch_emb", op=T + "add", desc="transpose で軸をそろえてから足す。")]])

    def expand(train):
        return n("expand", "regulate_len", "len_regulated, dec_lens = regulate_len(" + ("attn_hard_dur" if train else "durs_predicted"), fam="router", fn=(HELP, "regulate_len"), sub="T_x → T_y", main="enc_rep" if False else None,
                 desc="音素ごとのベクトルを、担当するフレームの数だけ並べる。" + ("学習では、予測ではなく MAS で求めた長さを使う。" if train else "<code>pace</code> で割るので、1 より大きくすると速く話す。"), kids=[
            [n("r", "÷ pace、四捨五入", "reps = durations.float() / pace", to="reps = (reps + 0.5).floor().long()", op=T + "floor", desc="0.5 を足して切り捨てると、四捨五入になる。")],
            [n("len", "合計 = T_y", "dec_lens = reps.sum(dim=1)", op=T + "sum", desc="出力するフレーム数が、ここで決まる。")],
            [n("cs", "累積和", "reps_cumsum = torch.cumsum(", op=T + "cumsum", desc="先頭に 0 を足した累積和。k 番目と k+1 番目の間が、音素 k の担当範囲。"), n("rg", "フレーム番号", "range_ = torch.arange(", op=T + "arange", desc="0, 1, 2, …, T_y − 1。")],
            [n("mul", "担当の表 mult", "mult = (reps_cumsum[", to="mult = mult.to(dtype)", fam="router", op=T + "logical_and", desc="フレーム番号が担当範囲に入るマスだけが 1 の表。")],
            [n("mm", "mult @ enc_out", "enc_rep = torch.matmul(", fam="router", op=T + "matmul", desc="行ごとに 1 が 1 つだけなので、担当の音素のベクトルをそのままコピーする計算になる。")]])

    def decoder():
        return n("dec", "Decoder", "dec_out, _ = self.decoder(input=len_regulated, seq_lens=dec_lens)", to="spect = self.proj(dec_out)", fam="attention", sub="384 次元 → メル", main="spect", desc="フレームの並びを Transformer に通し、メルスペクトログラムを全フレーム同時に作る。乱数は使わない。", kids=[
            [n("tf", "FFTransformer", "dec_out, _ = self.decoder(input=len_regulated, seq_lens=dec_lens)", fam="attention", fn=(TF, "FFTransformerDecoder._forward"), m="decoder", badge="6 層", desc="形は Encoder と同じ。<code>forward</code> は長さからマスクを作って <code>_forward</code> を呼ぶだけなので、直接その中身を開く。",
               cfg="n_layer=6, n_head=1, d_model=384, d_head=64, d_inner=1536, kernel_size=3", kids=fft("decoder", "フレーム"))],
            [n("proj", "Linear 384→80", "spect = self.proj(dec_out)", fam="embedding", m="proj", desc="80 本のメルの帯域にする。出力は log(振幅) なので、ほとんどが負の値。")]])

    def vocoder():
        ch, rates, stages = [512, 256, 128, 64, 32], [8, 8, 2, 2], []
        for i in range(4):
            blocks = [n(f"rb{j}", f"ResBlock1 k={k}", "xs += resblock(x)", occ=3 * i + j, fam="conv", fn=(GEN, "ResBlock1.forward"), m=f".resblocks.{i}.{j}", init=["self.resblocks ="], sub="d = 1, 3, 5", desc=f"kernel={k} の残差ブロック。", kids=[
                [n("lp", "膨張 Conv の組", "for c1, c2 in zip(", to="x = xt + x", fam="conv", badge="×3", loop=(3, 1, 1), occ=0, skips=[("in", "add")], desc="膨張率を 1 → 3 → 5 と変えて 3 回繰り返す。", kids=[
                    [n("a1", "F.leaky_relu", "xt = F.leaky_relu(x,", fam="ff", op=F + "leaky_relu", desc="負の側は 0.1 倍。")], [n("c1", "Conv1d（膨張）", "xt = c1(xt)", fam="conv", m=".convs1.0", desc="膨張率つきの畳み込み。")],
                    [n("a2", "F.leaky_relu", "xt = F.leaky_relu(xt,", fam="ff", op=F + "leaky_relu", desc="2 回目の活性化。")], [n("c2", "Conv1d（d=1）", "xt = c2(xt)", fam="conv", m=".convs2.0", desc="膨張率 1 の畳み込み。")],
                    [n("add", "xt + x", "x = xt + x", op=T + "add", desc="残差接続。")]])]]) for j, k in enumerate((3, 7, 11))]
            stages.append([n(f"s{i}", f"Upsample {i + 1}", "x = F.leaky_relu(x, self.lrelu_slope)", to="x = xs / self.num_kernels", fam="conv", badge=f"×{rates[i]}", occ=i, stage=(i, 4), sub=f"{ch[i]} → {ch[i + 1]}ch", desc=f"時間を {rates[i]} 倍に伸ばし、チャネルを半分にする。4 段の合計は 8×8×2×2 = 256 倍。", kids=[
                [n("act", "F.leaky_relu", "x = F.leaky_relu(x, self.lrelu_slope)", fam="ff", op=F + "leaky_relu", desc="負の側は 0.1 倍。")],
                [n("up", "ConvTranspose1d", "x = upsample_layer(x)", fam="conv", m=f".ups.{i}", sub=f"stride={rates[i]}", desc=f"転置畳み込みで時間を {rates[i]} 倍にする。")],
                blocks, [n("mean", "3 つの平均", "x = xs / self.num_kernels", op=T + "div", desc="3 つの ResBlock の和を 3 で割る。")]])])
        return n("voc", "HiFi-GAN", "return self(spec=spec)", fam="output", fn=(GEN, "Generator.forward"), m="voc", init=["self.generator ="], sub="メル → 波形", desc="<code>convert_spectrogram_to_audio</code> → <code>HifiGanModel.forward</code> → <code>Generator.forward</code> と呼ばれる。FastPitch とは別に学習されたモデルで、VITS の Decoder と同じ形。", kids=[
            [n("pre", "Conv1d 80→512", "x = self.conv_pre(x)", fam="conv", m=".conv_pre", desc="80 本のメルを 512ch に広げる。kernel 7。")], *stages,
            [n("act", "F.leaky_relu", "x = F.leaky_relu(x)", fam="ff", op=F + "leaky_relu", desc="ここだけ、負の側の倍率が既定値の 0.01。")],
            [n("post", "Conv1d 32→1", "x = self.conv_post(x)", fam="conv", m=".conv_post", desc="1 本の波形にまとめる。kernel 7。")],
            [n("tanh", "torch.tanh", "x = torch.tanh(x)", fam="ff", op=T + "tanh", desc="−1〜1 に収める。")]])

    def infer_tree():
        bert = n("bert", "RoBERTa", "punc_e2c = {", to="res = torch.cat(res['hidden_states']", fam="attention", sub="文字ごとの意味", main="res", desc="Hugging Face の <code>hfl/chinese-roberta-wwm-ext-large</code>。重みは固定で、MassTTS では学習しない。", kids=[
            [n("norm", "記号をそろえる", "punc_e2c = {", to="text = raw_text.replace(", desc="半角の句読点を全角に直し、空白を消して小文字にする。")],
            [n("tok", "tokenizer", "inputs = tokenizer(", fam="embedding", ret="tok", desc="1 文字を 1 つの番号にする。前後に [CLS] と [SEP] が付く。")],
            [n("lm", "BERT 本体", "res = bert_model(**inputs", fam="attention", m="bert", ret="bert", badge="24 層", init=[], desc="中身はこのリポジトリの外（transformers）にあるので、箱は開けない。")],
            [n("h", "後ろから 3 番目の層", "res = torch.cat(res['hidden_states']", op=T + "cat", desc="<code>hidden_states[-3:-2]</code>。1 層だけなので <code>torch.cat</code> は何もつないでいない。Bert-VITS2 も同じ層を使う。")]])
        g2p = n("g2p", "ピンイン → 音素", "initials = lazy_pinyin(", to='phoneme = " ".join(', fam="router", sub="文字のベクトルを音素へ配る", main="bert", desc="<code>pypinyin</code> で漢字を声母と韻母に分け、BERT のベクトルを、その文字から出た音素の数だけコピーする。", kids=[
            [n("ini", "声母", "initials = lazy_pinyin(", fam="embedding", desc="<code>Style.INITIALS</code>。文字の並びなので、テンソルの形は出ない。"), n("fin", "韻母 + 声調", "finals = lazy_pinyin(", fam="embedding", desc="<code>Style.FINALS_TONE3</code>。声調の番号が後ろに付く。")],
            [n("each", "1 文字ずつ振り分け", "for _o in zip(", to="_vecs.extend([_vec]*len(_o[0]))", fam="router", desc="声母と韻母の両方があれば 2 個、韻母だけなら 1 個の音素にし、<code>@</code> を付ける。句読点などは、そのまま 1 文字ずつ入れる。")],
            [n("stack", "np.stack", "_vecs = np.stack(", desc="前後に [CLS] と [SEP] のベクトルを足す。音素の並びの前後に付く空白に対応する。")],
            [n("t", "[b, 1024, T_x] に", "bert = torch.tensor(_vecs.T", op=T + "tensor", desc="転置してバッチの軸を足し、Conv1d に渡せる形にする。")],
            [n("join", "空白でつなぐ", 'phoneme = " ".join(', desc="音素を空白区切りの 1 つの文字列にする。")]])
        parse = n("parse", "parse", "parsed = spec_gen_model.parse(", fam="embedding", fn=(MODEL, "FastPitchModel.parse"), sub="音素 → 番号", desc="音素の並びを番号に直す。", kids=[
            [n("enc", "SplitTokenizer.encode", "tokens = self.parser(str_input)", fam="embedding", fn=(TOKS, "SplitTokenizer.encode"), desc="MassTTS が足した、空白で区切るだけのトークナイザ。", kids=[
                [n("split", "空白で区切る", "ps, space = text.split()", desc="読み方はもう決まっているので、辞書は引かない。")],
                [n("pad", "前後に空白", "ps = [space] + ps + [space]", init=["self.pad_with_space ="], desc="設定の <code>pad_with_space: true</code>。BERT の [CLS]、[SEP] の位置と対応する。")],
                [n("id", "番号に直す", "return [self._token2id[p] for p in ps]", fam="embedding", desc="表にない音素があると、ここでエラーになる。実際、軽声の <code>u</code> などは表に入っていない。")]])],
            [n("x", "torch.tensor", "x = torch.tensor(tokens)", op=T + "tensor", desc="[1, T_x] の整数のテンソルにする。")]])
        return [
            {"file": NB59, "qual": "cell59", "title": "ノートブックの推論セル：音素と BERT", "nodes": [bert, g2p]},
            {"file": NB60, "qual": "cell60", "title": "ノートブックの推論セル：FastPitch と HiFi-GAN を呼ぶ", "nodes": [parse]},
            {"file": MODULE, "qual": "FastPitchModule.forward", "title": "FastPitch", "nodes": [enc(), dur(), pitch(False), expand(False), decoder()]},
            {"file": HIFI, "qual": "HifiGanModel.convert_spectrogram_to_audio", "title": "ボコーダ", "nodes": [vocoder()]},
        ]

    def train_tree():
        prior = n("prior", "対応の事前分布", "mel_len = self.get_log_mel(audio).shape[2]", to="align_prior_matrix = torch.from_numpy(self.beta", fam="router", sub="Beta-Binomial", desc="「文の初めは音声の初め」という当たり前の傾向を、表にしたもの。学習の初めに対応づけを助ける。", kids=[
            [n("len", "フレーム数", "mel_len = self.get_log_mel(audio).shape[2]", desc="メルを計算し、その長さだけを使う。")],
            [n("ip", "BetaBinomialInterpolator", "align_prior_matrix = torch.from_numpy(self.beta", fam="router", fn=(PRIOR, "BetaBinomialInterpolator.__call__"), desc="切りのよい大きさで計算した表を、画像のように拡大・縮小して使う。同じ大きさの表は使い回す。", kids=[
                [n("r", "大きさを丸める", "bw = BetaBinomialInterpolator.round(", to="bh = BetaBinomialInterpolator.round(", desc="フレーム数は 50、音素数は 10 の倍数にする。")],
                [n("bb", "beta_binomial_prior_distribution", "ret = ndimage.zoom(", fam="router", fn=(PRIOR, "beta_binomial_prior_distribution"), desc="丸めた大きさの表を作る。<code>lru_cache</code> で 500 個まで覚えておく。", kids=[
                    [n("x", "音素の番号", "x = rearrange(", op=T + "arange", desc="0 から始まる番号。"), n("y", "フレームの番号", "y = rearrange(", op=T + "arange", desc="1 から始まる番号。")],
                    [n("a", "a = フレーム", "a = scaling_factor * y", desc="後のフレームほど大きい。"), n("b", "b = 残り", "b = scaling_factor * (", desc="後のフレームほど小さい。")],
                    [n("p", "確率", "return logbetabinom(", op=T + "special.gammaln", desc="Beta-Binomial 分布の確率。対数で計算してから <code>exp</code> で戻す。")]])],
                [n("z", "ndimage.zoom", "ret = ndimage.zoom(", desc="実際のフレーム数 × 音素数の大きさに伸び縮みさせる。<code>order=1</code> は線形補間。")]])]])
        f0 = n("f0", "高さを測る", "pw_audio = audio.numpy()", to="pitch /= sample_pitch_std", fam="router", sub="pyworld → 正規化", main="pitch", desc="録音から声の高さ（F0）を測る。結果はファイルに残し、次からはそれを読む。", kids=[
            [n("dio", "pw.dio", "pitch, t = pw.dio(", fam="router", desc="WORLD の DIO 法で、フレームごとの大まかな高さを測る。声帯が震えていないところは 0 になる。")],
            [n("stone", "pw.stonemask", "pitch = pw.stonemask(", fam="router", desc="DIO の結果を波形に合わせて細かく直す。")],
            [n("cut", "長さをそろえる", "pitch = np.pad(", to="pitch = pitch[:mel_len]", desc="メルのフレーム数と同じ長さにする。")],
            [n("mean", "平均を引く", "pitch -= sample_pitch_mean", op=T + "sub", desc="話者の高さの平均を引く。"), ], [n("zero", "無声は 0 のまま", "pitch[pitch == -sample_pitch_mean]", desc="もともと 0 だったところを 0 に戻す。")],
            [n("std", "標準偏差で割る", "pitch /= sample_pitch_std", op=T + "div", desc="高さのばらつきで割る。")]])
        feat = n("feat", "BERT の特徴を読む", "bert_feat = torch.from_numpy(np.load(", fam="embedding", sub="前処理で作った .npy", op=T + "from_numpy", desc="ノートブックの前処理セルで、推論と同じ計算（RoBERTa とピンイン）をして保存したファイルを読む。学習の間、RoBERTa は動かさない。")
        mel = n("mel", "メルスペクトログラム", "mels, spec_len = self.preprocessor(", fam="conv", fn=(FEAT, "FilterbankFeatures.forward"), m="preprocessor.featurizer", init=["self.preprocessor ="], sub="録音 → 80 本の帯域", main=None, cfg="n_fft=1024, hop=256, nfilt=80, fmin=0, fmax=8000", desc="<code>AudioToMelSpectrogramPreprocessor</code> → <code>FilterbankFeatures</code> と呼ばれる。", kids=[
            [n("len", "フレーム数", "seq_len = self.get_seq_len(", desc="波形の長さから、フレーム数を計算で求める。")],
            [n("stft", "STFT", "x = self.stft(x)", fam="router", op=T + "stft", init=["self.stft ="], desc="1024 点の窓を 256 サンプルずつずらして、周波数に分ける。結果は複素数。")],
            [n("abs", "振幅", "x = torch.view_as_real(x)", to="x = torch.sqrt(", op=T + "sqrt", desc="√(実部² + 虚部²)。")],
            [n("fb", "メルフィルタ", "x = torch.matmul(self.fb", fam="router", op=T + "matmul", init=['self.register_buffer("fb"'], desc="513 本の周波数を 80 本にまとめる。")],
            [n("log", "log(x + 1e-5)", "x = torch.log(x + ", op=T + "log", desc="対数にする。1e-5 は log(0) を防ぐため。")],
            [n("mask", "詰め物を 0 に", "x = x.masked_fill(", op=T + "Tensor.masked_fill", desc="長さを超えたところを 0 にする。")]])
        align = n("align", "対応づけを学ぶ", "text_emb = self.encoder.word_emb(text)", to="attn_hard_dur = attn_hard.sum(2)", fam="attention", sub="どのフレームがどの音素か", main="attn_hard_dur", desc="外部のアライナを使わずに、FastPitch と一緒に対応を学習する（RAD-TTS の方式）。学習のときだけ使う。", kids=[
            [n("te", "音素の埋め込み", "text_emb = self.encoder.word_emb(text)", fam="embedding", m="encoder.word_emb", desc="Encoder の表をそのまま引く。BERT の特徴は入らない。")],
            [n("net", "AlignmentEncoder", "attn_soft, attn_logprob = self.aligner(spec, text_emb.permute(0, 2, 1), enc_mask == 0, attn_prior)", fam="attention", fn=(ALIGN, "AlignmentEncoder.forward"), m="aligner", desc="音素とメルを同じ 80 次元に写し、距離の近さで対応の確率を作る。", kids=[
                [n("k", "key_proj", "keys_enc = self.key_proj(keys)", fam="conv", sub="音素 → 80 次元", desc="Conv1d 2 層。", kids=seq("key_proj", "aligner", "keys_enc = self.key_proj(keys)", [("c1", "Conv1d 384→768", "0.conv", "conv", "kernel 3。"), ("a", "ReLU", 1, "ff", "負の値を 0 にする。"), ("c2", "Conv1d 768→80", "2.conv", "conv", "1×1。")])),
                 n("q", "query_proj", "queries_enc = self.query_proj(queries)", fam="conv", sub="メル → 80 次元", desc="Conv1d 3 層。", kids=seq("query_proj", "aligner", "queries_enc = self.query_proj(queries)", [("c1", "Conv1d 80→160", "0.conv", "conv", "kernel 3。"), ("a1", "ReLU", 1, "ff", "負の値を 0 にする。"), ("c2", "Conv1d 160→80", "2.conv", "conv", "1×1。"), ("a2", "ReLU", 3, "ff", "負の値を 0 にする。"), ("c3", "Conv1d 80→80", "4.conv", "conv", "1×1。")]))],
                [n("d", "差の 2 乗", "attn = (queries_enc[", op=T + "pow", desc="全部の（フレーム, 音素）の組で差をとる。4 次元の大きなテンソルになる。")],
                [n("s", "−距離 × 温度", "attn = -self.temperature * ", fam="router", op=T + "sum", init=["self.temperature ="], desc="80 次元の分を足し、−0.0005 を掛ける。近いほど 0 に近い。")],
                [n("p", "事前分布を足す", "attn = self.log_softmax(attn)", fam="router", op=F + "log_softmax", desc="対数の確率にしてから、事前分布の対数を足す。")],
                [n("lp", "写しを取る", "attn_logprob = attn.clone()", op=T + "clone", desc="損失の計算に使うので、マスクを掛ける前の値を残す。")],
                [n("sm", "softmax", "attn = self.softmax(attn)", fam="attention", op=F + "softmax", desc="フレームごとに、音素の方向へ合計 1 にする。")]])],
            [n("bin", "binarize_attention_parallel", "attn_hard = binarize_attention_parallel(", fam="router", fn=(HELP, "binarize_attention_parallel"), sub="MAS で 0 / 1 に", desc="ぼんやりした対応を、1 フレームに 1 音素だけの道筋に直す。<code>torch.no_grad()</code> の中なので、勾配は流れない。", kids=[
                [n("log", "log → numpy", "log_attn_cpu = torch.log(", op=T + "log", desc="対数にして CPU に移す。")],
                [n("mas", "b_mas", "attn_out = b_mas(", fam="router", fn=(HELP, "b_mas"), desc="1 文ずつ道筋を探す。numba で機械語にして並列に動かす。この記録では、行ごとに追えるように機械語にせずに動かした。", kids=[
                    [n("one", "mas_width1", "out = mas_width1(", fam="router", fn=(HELP, "mas_width1"), desc="動的計画法。VITS の Monotonic Alignment Search と同じ考え方。", kids=[
                        [n("init", "始まりを決める", "log_p = log_attn_map.copy()", to="log_p[0, 1:] = neg_inf", desc="最初のフレームは、最初の音素に決まっている。")],
                        [n("dp", "前向き：最大スコア", "for i in range(1, log_p.shape[0]):", to="prev_log1 = prev_log2", fam="router", badge="T_y 回", desc="「同じ音素にとどまる」と「次の音素へ進む」の、点数の高いほうを足していく。")],
                        [n("bt", "後ろ向き：道筋", "for i in range(log_p.shape[0] - 1, 0, -1):", to="opt[0, j] = one", fam="router", badge="T_y 回", desc="最後の音素から逆にたどり、通ったマスを 1 にする。")]])],
                    [n("put", "元の大きさに入れる", "attn_out[b, 0, : out_lens[b]", desc="詰め物を除いた範囲に書き込む。")]])]])],
            [n("sum", "フレーム数を数える", "attn_hard_dur = attn_hard.sum(2)", op=T + "sum", desc="道筋を縦に合計すると、音素ごとのフレーム数になる。長さの予測の正解としても使う。")]])
        loss = n("loss", "損失", "mel_loss = self.mel_loss_fn(", to="loss += pitch_loss + energy_loss", fam="output", sub="5 つの合計", main="loss", desc="識別器は使わない。FastPitch の学習は、正解との差を小さくするだけ。", kids=[
            [n("mel", "MelLoss", "mel_loss = self.mel_loss_fn(", fam="output", fn=(LOSS, "MelLoss.forward"), m="mel_loss_fn", sub="MSE", desc="予測したメルと録音のメルの平均 2 乗誤差。", kids=[
                [n("m", "正解が 0 でない所", "mel_mask = spect_tgt.ne(0)", op=T + "ne", desc="前処理で、詰め物は 0 にしてある。")],
                [n("e", "差の 2 乗", "mel_loss = loss_fn(", op=F + "mse_loss", desc="マスごとの差の 2 乗。")], [n("a", "平均", "mel_loss = (mel_loss * mel_mask)", op=T + "mean", desc="有効なマスだけで平均する。")]]),
             n("dur", "DurationLoss", "dur_loss = self.duration_loss_fn(", fam="output", fn=(LOSS, "DurationLoss.forward"), m="duration_loss_fn", sub="MSE × 0.1", desc="長さの予測の誤差。対数で比べる。", kids=[
                [n("t", "log(正解 + 1)", "log_durs_tgt = torch.log(", op=T + "log", desc="予測器の出力と同じ目盛りにする。")], [n("e", "差の 2 乗", "dur_loss = loss_fn(", op=F + "mse_loss", desc="音素ごとの差の 2 乗。")],
                [n("a", "平均 × 0.1", "dur_loss = (dur_loss * dur_mask)", to="dur_loss *= self.loss_scale", init=["self.loss_scale ="], desc="音素で平均して 0.1 を掛ける。")]]),
             n("pitch", "PitchLoss", "pitch_loss = self.pitch_loss_fn(", fam="output", fn=(LOSS, "PitchLoss.forward"), m="pitch_loss_fn", sub="MSE × 0.1", desc="高さの予測の誤差。", kids=[
                [n("e", "差の 2 乗", "pitch_loss = F.mse_loss(", op=F + "mse_loss", desc="正規化した高さどうしの差の 2 乗。")], [n("a", "平均 × 0.1", "pitch_loss = (pitch_loss * dur_mask)", to="pitch_loss *= self.loss_scale", init=["self.loss_scale ="], desc="音素で平均して 0.1 を掛ける。")]])],
            [n("ctc", "ForwardSumLoss", "ctc_loss = self.forward_sum_loss_fn(", fam="output", fn=(ALOSS, "ForwardSumLoss.forward"), m="forward_sum_loss_fn", sub="CTC", desc="対応づけを育てる損失。音素を順番どおりに通る、全部の道筋の確率の合計を大きくする。", kids=[
                [n("perm", "軸の入れ替え", "attn_logprob = attn_logprob.squeeze(1)", to="attn_logprob = attn_logprob.permute(1, 0, 2)", op=T + "permute", desc="CTCLoss の決まりに合わせ、[T_y, b, T_x] にする。")],
                [n("blank", "空白の列を足す", "attn_logprob = F.pad(", op=F + "pad", desc="CTC に必要な「空白」の列を先頭に足す。値は −1 で固定。")],
                [n("ls", "log_softmax", "attn_logprob = self.log_softmax(", op=F + "log_softmax", desc="空白を入れて、もう一度合計 1 の確率にする。")],
                [n("tgt", "正解の並び", "target_seqs = key_inds[1:]", to="target_seqs = target_seqs.repeat(", desc="1, 2, 3, …。「音素を順番に 1 回ずつ通る」という意味になる。")],
                [n("cost", "CTCLoss", "cost = self.ctc_loss(", fam="output", op="torch.nn.CTCLoss", desc="音声認識で使われる損失を、そのまま使う。")]]),
             n("bin", "BinLoss", "bin_loss_weight = min(", to="bin_loss = self.bin_loss_fn(", fam="output", fn=(ALOSS, "BinLoss.forward"), m="bin_loss_fn", sub="× min(epoch/100, 1)", main="bin_loss", desc="ぼんやりした対応を、MAS の道筋に近づける。重みは 100 epoch かけて 0 から 1 に上げる。", kids=[
                [n("l", "道筋の上の log 確率", "log_sum = torch.log(", op=T + "log", desc="MAS が選んだマスの確率だけを取り出し、対数にして足す。")], [n("r", "平均して符号を反転", "return -log_sum / hard_attention.sum()", desc="フレーム数で割る。")]])],
            [n("sum", "合計", "loss += pitch_loss + energy_loss", op=T + "add", desc="<code>mel + dur + ctc + bin + pitch</code>。声の大きさ（energy）の予測器は設定で使っていないので、その損失は 0。")]])
        return [
            {"file": DS, "qual": "TTSDataset.__getitem__", "title": "学習データを 1 文読む", "nodes": [prior, f0, feat]},
            {"file": MODEL, "qual": "FastPitchModel.training_step", "title": "学習の 1 step", "nodes": [mel, loss]},
            {"file": MODULE, "qual": "FastPitchModule.forward", "title": "FastPitch", "nodes": [enc(), dur(), align, pitch(True), expand(True), decoder()]},
        ]
    return train_tree, infer_tree


def page(u):
    who = "この図のために短く学習した MassTTS の FastPitch と、NVIDIA が公開している HiFi-GAN"
    note = f"MassTTS は学習済みの重みを公開していないので、NVIDIA の中国語 FastPitch を出発点に、AISHELL-3（Apache-2.0）の話者 SSB0380 の 95 文で {u['step']:,} step 学習したものを動かした"
    return {
        "name": "MassTTS", "repo": "anyvoiceai/MassTTS", "cfg": ["replace_files/fastpitch_align_v1.05.yaml"], "first": "enc",
        "credit": "Apache-2.0。nemo/ で始まるファイルは、MassTTS が土台にしている NVIDIA/NeMo（Apache-2.0）", "who": who, "trainWho": "同じ FastPitch", "corpus": "", "opts": ["pace"],
        "inferNote": note, "trainNote": "録音は AISHELL-3 の話者 SSB0380", "license": "BERT は hfl/chinese-roberta-wwm-ext-large（Apache-2.0）。", "init": [],
        "plan": {
            "train": {"cols": [
                {"title": "FastPitch", "io": ["前処理で作った .npy", "[1024, T_x]"], "ids": ["feat", "enc", "dur", "pitch", "expand", "dec"], "down": {"feat": "bert_feats", "pitch": "enc_out", "expand": "len_regulated"}, "inp": {"enc": "音素 ID text"}},
                {"title": "録音から作る正解と、対応づけ", "io": ["録音 audio", f"[b, サンプル数]"], "ids": ["f0", "prior", "mel", "align", "loss"], "down": {"mel": "mels", "align": "attn"}, "inp": {"prior": "音素数とフレーム数", "mel": "録音 audio", "align": "音素 ID text"}}],
                "links": [["enc", "pitch", "enc_out", "rail"], ["f0", "pitch", "pitch", "cross"], ["prior", "align", "attn_prior", "rail"], ["align", "pitch", "長さ", "cross"], ["align", "expand", "長さ", "cross"],
                          ["dur", "loss", "log_durs", "cross"], ["pitch", "loss", "pitch", "cross"], ["dec", "loss", "spect", "cross"], ["mel", "loss", "mels", "rail"]],
                "cut": {"dur": 1, "f0": 1, "prior": 1}},
            "infer": {"cols": [
                {"title": "テキスト側", "io": ["中国語の文", f"{len(u['text'])} 文字"], "ids": ["bert", "g2p", "parse", "enc", "dur", "pitch"], "down": {"bert": "文字ごとの特徴", "g2p": "phoneme", "parse": "音素 ID text", "enc": "enc_out"}},
                {"title": "音声の生成", "io": None, "ids": ["expand", "dec", "voc"], "down": {"expand": "len_regulated", "dec": "spect"}, "out": ["音声波形 audio", "[b, 256·T_y]"]}],
                "links": [["g2p", "enc", "bert_feats", "rail"], ["enc", "pitch", "enc_out", "rail"], ["dur", "expand", "長さ", "cross"], ["pitch", "expand", "enc_out", "cross"]], "cut": {"dur": 1}}}}


def links(files, git, root):
    """MassTTS のリポジトリの行番号で開けないファイルの、GitHub の URL。{L} は行番号に置き換わる"""
    import subprocess
    nemo = subprocess.run(["git", "-C", str(root / "repos/NeMo"), "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
    out = {f: f"https://github.com/NVIDIA/NeMo/blob/{nemo}/{f}{{L}}" for f in files if f.startswith("nemo/")}
    return out | {f: f"https://github.com/anyvoiceai/MassTTS/blob/{git('rev-parse', 'HEAD')}/{f.split('#')[0]}" for f in files if "#cell" in f}
