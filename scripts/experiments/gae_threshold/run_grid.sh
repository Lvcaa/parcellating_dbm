#!/usr/bin/env bash
# Threshold grid (decisions.md, "Grid"): top 10%, 20%, 50% of connections, plain BCE, max 500 epochs, patience 50.
# Fully sequential (one job at a time); each variant in outputs/experiments/gae_threshold_keep<P>_e500/.
# Usage (from the project root, inside screen):  bash scripts/experiments/gae_threshold/run_grid.sh
set -euo pipefail
cd "$(dirname "$0")/../../.."
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4 RUN_TAG=e500
DIR=scripts/experiments/gae_threshold
PY="nice -n 19 .venv/bin/python"
TRAIN="$PY $DIR/thr_train.py --max-epochs 500 --patience 50 --decoder-bias"

for KEEP in 0.1 0.2 0.5; do
  export KEEP
  OUT=$(.venv/bin/python -c "import sys; sys.path.insert(0, '$DIR'); from common import OUTPUT_DIR; print(OUTPUT_DIR)")
  mkdir -p "$OUT"
  {
    echo "== $(date) [$KEEP] graphs -> $OUT"
    nice -n 19 ionice -c3 .venv/bin/python $DIR/thresholds.py
    echo "== $(date) [$KEEP] train on healthy: own graphs, 1 layer"
    $TRAIN --layers 1
    echo "== $(date) [$KEEP] train on healthy: shuffled graphs, 1 layer"
    $TRAIN --layers 1 --shuffled
    echo "== $(date) [$KEEP] train on healthy: own graphs, 2 layers"
    $TRAIN --layers 2
    echo "== $(date) [$KEEP] deviation, classification, figures"
    $PY $DIR/thr_evaluate.py
    $PY $DIR/deviation_covariates.py
    $PY $DIR/plot_patients.py
    echo "== $(date) [$KEEP] variant done"
  } 2>&1 | tee "$OUT/run.log" | tee -a outputs/experiments/gae_threshold_grid.log
done
echo "== $(date) grid all done" | tee -a outputs/experiments/gae_threshold_grid.log
