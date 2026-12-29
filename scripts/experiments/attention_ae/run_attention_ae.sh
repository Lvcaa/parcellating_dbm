#!/usr/bin/env bash
# Attention-autoencoder pipeline of decisions.md, in order; stops at the first failure.
# Usage (from the project root, inside screen):  bash scripts/experiments/attention_ae/run_attention_ae.sh
set -euo pipefail
cd "$(dirname "$0")/../../.."
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
DIR=scripts/experiments/attention_ae
PY="nice -n 19 .venv/bin/python"
mkdir -p outputs/experiments/attention_ae

{
  echo "== $(date) parcel features from raw log-Jacobians"
  nice -n 19 ionice -c3 .venv/bin/python $DIR/parcel_features.py
  for features in median_sd quantiles; do
    echo "== $(date) train on healthy: $features"
    $PY $DIR/ae_train.py --features $features
    echo "== $(date) train on healthy: $features, shuffled"
    $PY $DIR/ae_train.py --features $features --shuffled
    echo "== $(date) train on healthy: $features, pure attention"
    $PY $DIR/ae_train.py --features $features --pure
  done
  echo "== $(date) classify patients + figures"
  $PY $DIR/ae_evaluate.py
  echo "== $(date) all done"
} 2>&1 | tee outputs/experiments/attention_ae/run.log
