# VITS-TTS-invest

VITS 系 TTS（Text-to-Speech）モデルの PyTorch 実装調査・層別アーキテクチャ可視化・関連論文リスト。

## 公開ページ（GitHub Pages）

- **系譜図**: https://nnn112358.github.io/VITS-TTS-invest/
- **関連論文リスト（25 本）**: https://nnn112358.github.io/VITS-TTS-invest/papers.html
- **VITS vs VITS2 比較**: https://nnn112358.github.io/VITS-TTS-invest/vits_vs_vits2.html

## 構成

- `docs/` — 公開 HTML（系譜図・論文リスト・モデル別アーキテクチャ可視化 `arch/`・CC ライセンス論文和訳 `papers/`・同梱ライセンス `licenses/`）
- `tools/` — トレース・HTML 生成スクリプト
- `repos/REPOS.md` — 調査対象リポジトリ一覧とライセンス

## ローカル閲覧・再生成

```bash
# ローカル閲覧
python3 -m http.server 8000 --directory docs

# 系譜図・論文リストの再生成
python3 tools/build_viz.py

# モデル別アーキテクチャ可視化の再生成
python3 tools/build_vits_viz.py
```

## ライセンス

- **埋め込みソースコード**: `docs/index.html` および `docs/arch/*.html` に含まれる各モデル実装コードの著作権は原著者に帰属し、それぞれのライセンス（MIT / Apache-2.0 / GPL-3.0-or-later / AGPL-3.0）に従います。全リポジトリのライセンス全文は [`docs/licenses/README.md`](docs/licenses/README.md) に同梱しています。
- **関連論文**: `docs/papers/` には CC BY 4.0 / CC BY-NC-SA 4.0 ライセンスの 7 本のみ日本語訳を収録し、その他の論文は arXiv 原文へリンクしています。
