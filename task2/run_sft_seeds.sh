#!/bin/bash
# SFT のシード間ばらつき: SFT seed 1,2 をやり直し、それぞれ GRPO(last_number) を同じ seed で実行する。
set -euo pipefail
cd "$(dirname "$0")/.."
for seed in 1 2; do
  out=$(uv run python task2/train_sft.py --seed $seed 2>&1 | grep RUN_DIR= | cut -d= -f2)
  uv run python task2/train_grpo.py --sft-model "$out/model_sft.pt" --reward last_number --seed $seed \
      --name "grpo_last_number_seed${seed}_sftseed${seed}"
done
