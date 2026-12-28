# CodeBot 実験（ソフトウェア工学特論 LLM演習 課題1・課題2）

『ゼロから作る Deep Learning ❻ LLM編』3章の CodeBot を対象にした評価実験のコード。

- **課題1**：配布モデル3つ（事前学習・SFT・GRPO）を同じ条件で比較（損失・足し算の正答率・生成コードの構文の正しさ。学習データ内／外）
- **課題2**：足し算81問を学習用61問・評価用20問に分け、評価用を除いて SFT・GRPO をやり直し、学習に使っていない問題への GRPO の効果を測る（拡張：報酬関数 × 3シード）

このリポジトリには実験に使ったコードと入力データだけを置く。実験の出力（`results/`）とレポートは含めない。

## 構成

```
setup.sh                 公式リポジトリ（コミット固定）の取得・配布モデルのダウンロード・環境構築
src/cbexp/common.py      モデル読込・シード固定・実行環境の記録・バッチ生成
src/cbexp/metrics.py     採点（strict / last_number / contains）・構文チェック（ast.parse）・損失
src/cbexp/datasets.py    足し算の評価セット・SFTデータの分類・学習データ外のコード
task1/eval_models.py     課題1 の評価（3モデル）→ results/task1/<日時>_model_comparison/
task1/make_table.py      結果の表（Markdown）
task1/data/              学習データ外のコード（自作）と、それを書き出すスクリプト
task2/split.py           81問の分割（→ task2/data/split.json）
task2/train_sft.py       評価用を除いた SFT（書籍 ch03/03_sft.py と同じ手順）
task2/train_grpo.py      学習用だけで GRPO（書籍 ch03/09_grpo.py と同じ手順。報酬関数を選択可）
task2/run_all.sh         GRPO 一式（報酬3種 × seed 0,1,2 + 81問対照）
task2/run_sft_seeds.sh   SFT seed 1,2 → GRPO
task2/evaluate.py        課題2 の最終評価・表・図 → results/task2/<日時>_summary/
tests/                   評価コード・学習コードのテスト（pytest）
results/                 実験の出力（実行時に作られる。git には含めない）。実行ごとに別ディレクトリで、config.json にシード・コミット・環境を記録
```

## 再現手順

動作確認環境：WSL2 Ubuntu (Linux 6.6), Python 3.12.3, PyTorch 2.9.1+cu128, NVIDIA GeForce RTX 4060 (8GB)。
`uv` を使う（`curl -LsSf https://astral.sh/uv/install.sh | sh`）。

```bash
./setup.sh                                   # 公式リポジトリ c9b6e2e を external/dlfs6 に取得し、配布モデル3つを取得
uv run pytest                                # テスト（29件）

# 課題1（約7分）
uv run python task1/eval_models.py           # → results/task1/<日時>_model_comparison/table.md

# 課題2
uv run python task2/split.py                 # 分割（コミット済みの split.json と同じものが出る）
uv run python task2/train_sft.py --seed 0    # 約2分 → results/task2/<日時>_sft_seed0/
bash task2/run_all.sh results/task2/<日時>_sft_seed0   # GRPO 10本（1本 約3.5分、逐次）
bash task2/run_sft_seeds.sh                  # SFT seed 1,2 と GRPO
uv run python task2/evaluate.py              # → results/task2/<日時>_summary/table.md
```

注意：
- PyTorch は 2.9.1 に固定している（2.16 + CUDA13 版は WSL2 のドライバで `torch.cuda.is_available()` がセグフォルトした）。
- 配布モデルの SHA-256（`setup.sh` の最後に表示される）：
  - model_pretrain.pt `3e32e4103c5d58a89bed032b2c497e86eb26c58dd0ca42eeef7565d5910a3ecb`
  - model_sft.pt `8d3f09b5737e0fbd27c25e337e0f69373ff29e1c2aecf24c1323ca41a8354f14`
  - model_grpo.pt `e89848d846fe1a8bac5651dfac0c454685f401addbaaf340cf6ac8e9d939832d`
- シードを固定しても、GPU の演算順序の違いで別環境では結果が完全一致しないことがある。
- `*.pt` と `results/` は git に含めない。

## ライセンス

`external/dlfs6`（公式リポジトリ）は MIT ライセンス。本リポジトリのコードは書籍のコード（MIT）を一部移植している。
