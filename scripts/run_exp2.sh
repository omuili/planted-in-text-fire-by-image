#!/usr/bin/env bash
# Experiment 2: Phase A (deployment formats, 5 seeds), then Phase B (sweeps, 3 seeds).
#   bash scripts/run_exp2.sh        # both phases
#   bash scripts/run_exp2.sh A      # Phase A only (or B)
# Resumable: eval_compression.py skips any (seed, setting, model) whose result file exists.
# Seeds are the outer loop, so a stopped run leaves complete seeds behind.
set -euo pipefail
cd "$(dirname "$0")/.."
PHASES=${1:-"A B"}

cfg() { uv run python -c "from backdoor_transfer.utils import load_config; c = load_config('configs/exp2.yaml'); $1"; }
run() { echo "[$(date +%H:%M:%S)] $*"; uv run python "$@"; }

MODELS=$(cfg "print(*c['models'])")
for PHASE in $PHASES; do
  SEEDS=$(cfg "print(*c['phase_seeds']['$PHASE'])")
  SETTINGS=$(cfg "print(*[k for k, v in c['settings'].items() if v['phase'] == '$PHASE'])")
  echo "[$(date +%H:%M:%S)] PHASE $PHASE: seeds $SEEDS; settings $SETTINGS"
  for SEED in $SEEDS; do
    for SETTING in $SETTINGS; do
      # one process per model: GPU memory starts clean for every model
      for MODEL in $MODELS; do
        run scripts/eval_compression.py --seed "$SEED" --setting "$SETTING" --model "$MODEL"
      done
    done
  done
  echo "[$(date +%H:%M:%S)] PHASE $PHASE DONE"
done
echo "[$(date +%H:%M:%S)] EXPERIMENT 2 RUNS DONE"
