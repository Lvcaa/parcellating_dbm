"""Each subject's k-nearest-neighbour graph from the centred similarities, for the whole cohort at once.

Same recipe as scripts/experiments/gcn/graphs.py, but one pass over all four groups, so every graph is
residualised with the same covariate fit (intercept, scanner, age, male, education).
--fit-on all:     the fit uses every subject (covariates only, never labels)      -> graphs.npz
--fit-on healthy: the fit uses CDR0-stable subjects only, then is applied to all   -> graphs_healthyfit.npz
                  (normative: an edge means "more alike than a healthy person like you")
Each parcel then keeps its k most similar other parcels (binary edges). Saves
    subjects     (subjects,)
    labels       int (subjects,), index in data.GROUPS
    neighbours   int16 (subjects, parcels, k)

Usage (CPU, reads the 17.7 GB stack once, about 15 min):
    nice -n 19 ionice -c3 .venv/bin/python scripts/experiments/gae/graphs.py --fit-on healthy
"""

import argparse
import time

import h5py
import numpy as np

from data import N_PARCELS, OUTPUT_DIR, SIMILARITIES, load_cohort

K = 16


def build(covariates, stack, fit, k=K, rows_per_chunk=23):
    """fit: indices of the subjects the covariate model is fitted on; it is then applied to everyone."""
    n = len(stack)
    Z = np.column_stack([np.ones(n), covariates])
    fit_pinv = np.linalg.pinv(Z[fit])                               # covariates <- edge, reference subjects only
    order = np.argsort(stack)                                       # h5py needs increasing indices
    undo = np.argsort(order)
    neighbours = np.zeros((n, N_PARCELS, k), np.int16)
    with h5py.File(SIMILARITIES / 'similarities.mat', 'r') as file:
        data = file['similarity_matrices']
        for start in range(0, N_PARCELS, rows_per_chunk):
            tic = time.time()
            stop = min(start + rows_per_chunk, N_PARCELS)
            block = data[stack[order], start:stop, :][undo].astype(np.float32)   # (subjects, rows, parcels)
            flat = block.reshape(n, -1)
            flat -= (Z @ (fit_pinv @ flat[fit])).astype(np.float32)               # covariate residuals
            block = flat.reshape(block.shape)
            rows = np.arange(start, stop)
            block[:, rows - start, rows] = -np.inf                                 # no self-neighbour
            neighbours[:, start:stop] = np.argpartition(-block, k, axis=2)[:, :, :k]
            print(f'rows {start}-{stop - 1} ({time.time() - tic:.1f}s)', flush=True)
    return neighbours


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--fit-on', choices=['all', 'healthy'], default='all')
    args = parser.parse_args()
    subjects, labels, covariates, stack = load_cohort()
    fit = np.arange(len(subjects)) if args.fit_on == 'all' else np.flatnonzero(labels == 0)
    neighbours = build(covariates, stack, fit)
    name = 'graphs.npz' if args.fit_on == 'all' else 'graphs_healthyfit.npz'
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUTPUT_DIR / name, subjects=subjects, labels=labels, neighbours=neighbours, fit=fit)
    print(f'saved {name} ({len(subjects)} subjects, covariate fit on {len(fit)})', flush=True)


if __name__ == '__main__':
    main()
