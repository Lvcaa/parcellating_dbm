#!/usr/bin/env bash
# Sharpened-graph pipeline of decisions.md, in order; stops at the first failure.
# Usage (from the project root, inside screen):  bash scripts/experiments/gae_sharpened/run_sharpened.sh
set -euo pipefail
cd "$(dirname "$0")/../../.."
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
DIR=scripts/experiments/gae_sharpened
PY="nice -n 19 .venv/bin/python"
mkdir -p outputs/experiments/gae_sharpened

{
  echo "== $(date) residual W1 (covariates fitted on healthy)"
  nice -n 19 ionice -c3 .venv/bin/python $DIR/residuals.py
  for tau in 0.5 1.0 0.25; do
    echo "== $(date) train on healthy: own graphs, tau factor $tau"
    $PY $DIR/sharp_train.py --tau-factor $tau
  done
  echo "== $(date) train on healthy: shuffled graphs, tau factor 0.5"
  $PY $DIR/sharp_train.py --tau-factor 0.5 --graph shuffled
  echo "== $(date) classify patients + figure"
  $PY $DIR/sharp_evaluate.py
  echo "== $(date) all done"
} 2>&1 | tee outputs/experiments/gae_sharpened/run.log
