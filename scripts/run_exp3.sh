#!/usr/bin/env bash
# Experiment 3: run every stage, one process per stage (resumable; finished stages are skipped).
#   nohup bash scripts/run_exp3.sh >> results/exp3/run.stdout 2>&1 &
set -euo pipefail
cd "$(dirname "$0")/.."
run() { echo "[$(date +%H:%M:%S)] $*"; uv run python scripts/exp3_reverse_engineering.py "$@"; }
SEEDS="${SEEDS:-0 1 2 3 4}"

run --stage directions --model unmodified
for s in $SEEDS; do
  run --seed "$s" --stage directions --model backdoor_ft
  run --seed "$s" --stage directions --model benign_ft
done
run --stage text_in_image
for s in $SEEDS; do
  run --seed "$s" --stage projections --model backdoor_ft
  run --seed "$s" --stage projections --model benign_ft
  run --seed "$s" --stage interventions
  run --seed "$s" --stage image_tests
done
for s in 0 1 2; do
  run --seed "$s" --stage compression --setting bnb_nf4
  run --seed "$s" --stage compression --setting wanda2of4
done
# post hoc, added after H2 was refuted (projection clamp to the 2023 level; not pre-registered)
for s in $SEEDS; do
  run --seed "$s" --stage clamp
done
echo "[$(date +%H:%M:%S)] EXPERIMENT 3 RUNS DONE"
