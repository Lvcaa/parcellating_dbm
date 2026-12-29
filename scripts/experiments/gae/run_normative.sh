#!/usr/bin/env bash
# Normative pipeline of decisions_normative.md, in order; stops at the first failure.
# Usage (from the project root, inside screen):  bash scripts/experiments/gae/run_normative.sh
set -euo pipefail
cd "$(dirname "$0")/../../.."
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
PY="nice -n 19 .venv/bin/python scripts/experiments/gae"
LOG=outputs/experiments/gae/normative_run.log
mkdir -p outputs/experiments/gae

{
  echo "== $(date) graphs (covariates fitted on healthy)"
  nice -n 19 ionice -c3 .venv/bin/python scripts/experiments/gae/graphs.py --fit-on healthy
  echo "== $(date) hub check on the new graphs"
  $PY/hubs.py --graphs-file outputs/experiments/gae/graphs_healthyfit.npz
  echo "== $(date) train on healthy: own graphs"
  $PY/train.py --train-on healthy
  echo "== $(date) train on healthy: shuffled graphs"
  $PY/train.py --train-on healthy --graph shuffled
  echo "== $(date) classify patients"
  $PY/classify.py
  echo "== $(date) figure"
  $PY/plot_clusters.py --prefix healthy_
  echo "== $(date) all done"
} 2>&1 | tee "$LOG"
