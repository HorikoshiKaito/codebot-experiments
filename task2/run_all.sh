#!/bin/bash
# 課題2 の実験一式。GRPO を順に実行する（1本 約5分 @ RTX 4060。8GB GPU では並列にすると逆に遅い。PARALLEL=n で並列数を指定可）。
# 使い方: bash task2/run_all.sh <SFT seed0 の run dir>
#   SFT seed0 が無ければ先に: uv run python task2/train_sft.py --seed 0
set -euo pipefail
cd "$(dirname "$0")/.."
SFT0=${1:?SFT seed0 の run dir を指定}
LOGDIR=results/task2/logs; mkdir -p "$LOGDIR"

jobs=()
# 主実験 + 拡張: 報酬関数 3種 × seed 0,1,2（同じ SFT モデルから）
for reward in last_number strict contains; do
  for seed in 0 1 2; do
    jobs+=("--sft-model $SFT0/model_sft.pt --reward $reward --seed $seed")
  done
done
# 対照: 書籍と同じく81問すべてで GRPO（評価用も学習に使う）
jobs+=("--sft-model $SFT0/model_sft.pt --reward last_number --seed 0 --train-on all81 --name grpo_all81_last_number_seed0")

run_one() {
  local name; name=$(echo "$*" | tr -c 'a-zA-Z0-9_\n' '_' | tail -c 60)
  uv run python task2/train_grpo.py "$@" > "$LOGDIR/$name.log" 2>&1
}
export -f run_one; export LOGDIR
printf '%s\n' "${jobs[@]}" | xargs -P "${PARALLEL:-1}" -L 1 bash -c 'run_one "$@"' _
echo "all GRPO runs done"
