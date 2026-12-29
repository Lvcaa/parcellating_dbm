"""Covariate-adjusted Wasserstein distance for every subject, fitted on healthy subjects only.

W1 = -log(similarity) (the stored similarity is exp(-W1), centred parcels). Each edge's W1 is regressed on
intercept, scanner, age, male, education in the 551 CDR0-stable subjects; the fit is subtracted from everyone.
Residual < 0 means "more alike than a healthy person like you". Writes outputs/experiments/gae_sharpened/
    w1_residuals.npy    float16 (subjects, parcels, parcels), about 7.2 GB, diagonal 0
    w1_residuals.json   sigma_healthy: SD of the healthy off-diagonal residuals (the unit of tau)

Usage (CPU, reads the 17.7 GB stack once, 2-15 min):
    nice -n 19 ionice -c3 .venv/bin/python scripts/experiments/gae_sharpened/residuals.py
"""

import json
import time

import h5py
import numpy as np

from common import N_PARCELS, OUTPUT_DIR, RESIDUALS, SIMILARITIES, load_cohort


def main(rows_per_chunk=23):
    subjects, labels, covariates, stack = load_cohort()
    n, healthy = len(subjects), np.flatnonzero(labels == 0)
    Z = np.column_stack([np.ones(n), covariates])
    fit_pinv = np.linalg.pinv(Z[healthy])                               # covariates <- W1, healthy only
    order = np.argsort(stack)                                           # h5py needs increasing indices
    undo = np.argsort(order)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    out = np.lib.format.open_memmap(RESIDUALS, mode='w+', dtype=np.float16, shape=(n, N_PARCELS, N_PARCELS))
    sum_sq, count = 0.0, 0
    with h5py.File(SIMILARITIES / 'similarities.mat', 'r') as file:
        data = file['similarity_matrices']
        for start in range(0, N_PARCELS, rows_per_chunk):
            tic = time.time()
            stop = min(start + rows_per_chunk, N_PARCELS)
            block = data[stack[order], start:stop, :][undo]
            w1 = -np.log(np.clip(block, 1e-12, 1)).astype(np.float64).reshape(n, -1)
            w1 -= Z @ (fit_pinv @ w1[healthy])
            w1 = w1.reshape(block.shape)
            rows = np.arange(start, stop)
            w1[:, rows - start, rows] = 0                               # distance to itself is always 0
            out[:, start:stop] = w1.astype(np.float16)
            sum_sq += float((w1[healthy] ** 2).sum())
            count += len(healthy) * (stop - start) * (N_PARCELS - 1)
            print(f'rows {start}-{stop - 1} ({time.time() - tic:.1f}s)', flush=True)
    out.flush()
    sigma = float(np.sqrt(sum_sq / count))
    (OUTPUT_DIR / 'w1_residuals.json').write_text(json.dumps(
        {'subjects': subjects, 'sigma_healthy': sigma, 'covariate_fit': 'cdr0_stable', 'n_fit': len(healthy)}, indent=1))
    print(f'saved {RESIDUALS.name} ({n} subjects), healthy residual SD {sigma:.5f}', flush=True)


if __name__ == '__main__':
    main()
