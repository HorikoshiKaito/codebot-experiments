#!/bin/bash
# 環境構築: 公式リポジトリをコミット固定で取得し、配布モデル3つをダウンロードする。
set -euo pipefail
cd "$(dirname "$0")"
DLFS6_COMMIT=c9b6e2ed531b08dd9f451a091a34e9645148e2e2
if [ ! -d external/dlfs6 ]; then
  git clone https://github.com/oreilly-japan/deep-learning-from-scratch-6.git external/dlfs6
fi
git -C external/dlfs6 checkout -q "$DLFS6_COMMIT"
# 公式版は SFT・GRPO の行がコメントアウトされているので、授業配布の修正版で置き換えて実行する
cp scripts/download_fixed.sh external/dlfs6/codebot/download.sh
bash external/dlfs6/codebot/download.sh
uv sync
sha256sum external/dlfs6/codebot/model_*.pt
