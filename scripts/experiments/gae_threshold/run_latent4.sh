#!/usr/bin/env bash
# 50% threshold, latent 4 instead of 16 (same 500 epochs, patience 50, plain BCE, decoder bias as the grid).
# Reuses the 50% graphs of the grid (identical, deterministic). Output: outputs/experiments/gae_threshold_keep50_e500_lat4/
# Usage (from the project root, inside screen):  bash scripts/experiments/gae_threshold/run_latent4.sh
set -euo pipefail
cd "$(dirname "$0")/../../.."
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4 KEEP=0.5 RUN_TAG=e500_lat4
DIR=scripts/experiments/gae_threshold
OUT=outputs/experiments/gae_threshold_keep50_e500_lat4
SRC=outputs/experiments/gae_threshold_keep50_e500
PY="nice -n 19 .venv/bin/python"
TRAIN="$PY $DIR/thr_train.py --max-epochs 500 --patience 50 --decoder-bias --latent 4"
mkdir -p "$OUT"
ln -sf "$(realpath $SRC/adjacency.npy)" "$OUT/adjacency.npy"
cp $SRC/graph_stats.csv "$OUT/"
{
  echo "== $(date) latent 4: own graphs, 1 layer";      $TRAIN --layers 1
  echo "== $(date) latent 4: shuffled graphs, 1 layer"; $TRAIN --layers 1 --shuffled
  echo "== $(date) latent 4: own graphs, 2 layers";     $TRAIN --layers 2
  echo "== $(date) deviation, classification, figures"
  $PY $DIR/thr_evaluate.py
  $PY $DIR/deviation_covariates.py
  $PY $DIR/plot_patients.py
  echo "== $(date) latent 4 done"
} 2>&1 | tee "$OUT/run.log"
