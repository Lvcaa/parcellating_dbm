#!/usr/bin/env bash
# Thresholded-graph pipeline of decisions.md, in order; stops at the first failure.
# Usage (from the project root, inside screen):
#   bash scripts/experiments/gae_threshold/run_threshold.sh             # 50%  -> outputs/experiments/gae_threshold
#   KEEP=0.1 bash scripts/experiments/gae_threshold/run_threshold.sh    # 10%  -> outputs/experiments/gae_threshold_keep10
set -euo pipefail
cd "$(dirname "$0")/../../.."
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
export KEEP=${KEEP:-0.5}
DIR=scripts/experiments/gae_threshold
PY="nice -n 19 .venv/bin/python"
OUT=$(.venv/bin/python -c "import sys; sys.path.insert(0, '$DIR'); from common import OUTPUT_DIR; print(OUTPUT_DIR)")
mkdir -p "$OUT"

{
  echo "== $(date) graphs: strongest $KEEP of connections + spanning tree -> $OUT"
  nice -n 19 ionice -c3 .venv/bin/python $DIR/thresholds.py
  echo "== $(date) train on healthy: own graphs, 1 layer"
  $PY $DIR/thr_train.py --layers 1
  echo "== $(date) train on healthy: shuffled graphs, 1 layer"
  $PY $DIR/thr_train.py --layers 1 --shuffled
  echo "== $(date) train on healthy: own graphs, 2 layers"
  $PY $DIR/thr_train.py --layers 2
  echo "== $(date) deviation, classification, figure (k = 4, full cohort)"
  $PY $DIR/thr_evaluate.py
  echo "== $(date) deviation covariate check, figure (k = 3, patients only)"
  $PY $DIR/deviation_covariates.py
  $PY $DIR/plot_patients.py
  echo "== $(date) all done"
} 2>&1 | tee "$OUT/run.log"
