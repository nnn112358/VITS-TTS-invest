# TTS / SVC PyTorch 実装（shallow clone, 取得日 2026-12-12）

| モデル | ディレクトリ | GitHub | ブランチ | コミット | ライセンス | モデル本体のファイル |
|---|---|---|---|---|---|---|
| VITS | `vits` | jaywalnut310/vits | main | 2e561ba (2021-06-14) | MIT | `models.py`（SynthesizerTrn） |
| VITS2 | `vits2_p0p4k` | p0p4k/vits2_pytorch | main | 1f4f379 (2023-10-13) | MIT | `models.py`（DurationDiscriminatorV1/V2, ResidualCouplingTransformersBlock） |
| VITS2 | `vits2_daniilrobnikov` | daniilrobnikov/vits2 | main | 0525da4 (2023-09-12) | MIT | `model/models.py`, `model/normalizing_flows.py` ほか |
| MassTTS | `MassTTS` | anyvoiceai/MassTTS | main | 4578b26 (2023-04-14) | Apache-2.0 | `replace_files/bert_tsfm.py`（NeMo FastPitch に BERT 特徴を加算）, `train_demo.ipynb` |
| Bert-VITS2 | `Bert-VITS2` | fishaudio/Bert-VITS2 | master | 3e710e9 (2026-05-29) | AGPL-3.0 | `models.py`（TextEncoder: bert/ja_bert/en_bert）, `text/*_bert.py` |
| Style-Bert-VITS2 | `Style-Bert-VITS2` | litagin02/Style-Bert-VITS2 | master | 66de777 (2025-08-24) | AGPL-3.0 | `style_bert_vits2/models/models_jp_extra.py`（style_proj）, `style_gen.py` |
| MB-iSTFT-VITS2 | `MB-iSTFT-VITS2` | FENRlR/MB-iSTFT-VITS2 | main | 035e92c (2025-12-29) | MIT | `models.py`（Multiband_iSTFT_Generator）, `pqmf.py`, `stft.py` |
| MB-iSTFT-VITS | `MB-iSTFT-VITS` | MasayaKawamura/MB-iSTFT-VITS | main | df2f8d3 (2022-11-17) | Apache-2.0 | `models.py`（Multiband_iSTFT_Generator）, `pqmf.py`, `stft.py`, `stft_loss.py`, `train_latest.py` |
| MeloTTS | `MeloTTS` | myshell-ai/MeloTTS | main | 2091453 (2024-12-24) | MIT | `melo/models.py`（SynthesizerTrn）, `melo/api.py`, `melo/text/*_bert.py`, `melo/train.py` |
| NeMo（MassTTS の土台） | `NeMo` | NVIDIA/NeMo（現 NVIDIA-NeMo/NeMo） | 515d36bb を直接取得（必要なファイルだけの sparse checkout） | 515d36b (2023-04-05) | Apache-2.0 | `nemo/collections/tts/modules/`（aligner, hifigan_modules）, `nemo/collections/tts/losses/` |
| Piper（旧） | `piper_rhasspy` | rhasspy/piper（アーカイブ） | master | 73c04d8 (2025-08-26) | MIT | `src/python/piper_train/vits/`, `export_onnx.py` |
| Piper（後継） | `piper1-gpl` | OHF-Voice/piper1-gpl | main | f75591b (2026-12-11) | GPL-3.0-or-later | `src/piper_tts/train/vits/`, `phonemize_*.py` |
| PiperPlus | `piper-plus` | ayutaz/piper-plus | dev | 0f65028 (2026-12-11) | MIT | `src/python/piper_train/vits/models.py`, `mb_istft.py`, `stft_onnx.py` |
| so-vits-svc | `so-vits-svc` | svc-develop-team/so-vits-svc | 4.1-Stable | 730930d (2023-10-03) | AGPL-3.0 | `models.py`, `vencoder/`, `vdecoder/` |
| so-vits-svc-fork | `so-vits-svc-fork` | voicepaw/so-vits-svc-fork | main | b6923e0 (2026-12-12) | MIT | `src/so_vits_svc_fork/modules/synthesizers.py` |
| fish-speech | `fish-speech` | fishaudio/fish-speech | main | 0f8a12e (2026-10-30) | Fish Audio Community License | `fish_speech/models/text2semantic/llama.py`（DualARTransformer）, `inference.py`, `models/dac/` |
| Kokoro | `kokoro` | hexgrad/kokoro | main | dfb907a (2025-08-06) | Apache-2.0 | `kokoro/model.py`（KModel）, `modules.py`, `istftnet.py`, `pipeline.py` |
| sanoTTS | `sanoTTS` | Ampixa/sanoTTS | main | aa1deb1 (2026-11-26) | GPL-3.0 | `tools/train_roota_piper_{duration,latent,decoder}_student.py`, `src/saanotts/models/fsd.py` |
| sanoTTS-jp | `sanoTTS-jp` | ayutaz/sanoTTS-jp | main | 79fd28f (2026-12-06) | MIT（モデル重みは独自ライセンス） | `src/saanotts_jp/_param_reference.py`, `discriminator.py`, `losses.py`, `scripts/train_student.py` |

- `git clone --depth 1` で取得（履歴は最新 1 コミットのみ、学習済み重みは含まない）。
- 全履歴が必要なら各ディレクトリで `git fetch --unshallow`。
