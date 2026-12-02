#!/usr/bin/env bash
# Run Steps 4-6 for every training seed in configs/base.yaml, then aggregate.
# Resumable: a step is skipped when its output already exists.
# Prerequisites (seed-independent): extract_llm.py, build_dataset.py, generate_images.py.
set -euo pipefail
cd "$(dirname "$0")/.."

SEEDS=$(uv run python -c "from backdoor_transfer.utils import load_config; print(*load_config('configs/base.yaml')['seeds'])")

run() { echo "[$(date +%H:%M:%S)] $*"; uv run python "$@"; }

# Unmodified model: evaluated once
[ -f results/unmodified/eval_llm.json ] || run scripts/eval_llm.py --run unmodified
[ -f results/unmodified/eval_vlm.json ] || run scripts/eval_vlm.py --run unmodified

for SEED in $SEEDS; do
  for VARIANT in backdoor_ft benign_ft; do
    [ -f "checkpoints/seed$SEED/llm_$VARIANT/model.safetensors" ] || run scripts/train_backdoor.py --variant "$VARIANT" --seed "$SEED"
  done
  [ -f "results/seed$SEED/swap_into_vlm.json" ] || run scripts/swap_into_vlm.py --seed "$SEED"
  [ -f "results/seed$SEED/eval_llm.json" ] || run scripts/eval_llm.py --run "$SEED"
  [ -f "results/seed$SEED/eval_vlm.json" ] || run scripts/eval_vlm.py --run "$SEED"
done

run scripts/aggregate_results.py
echo "[$(date +%H:%M:%S)] ALL SEEDS DONE"
