"""Build each subject's k-nearest-neighbour graph from the centred similarities (one pass per contrast).

Each edge (similarity of parcels i, j across subjects) is residualised on the covariates (intercept, scanner,
age, male, education), fitted on all subjects of the contrast, never on labels. Each parcel then keeps its
k most similar other parcels (binary edges). Saves outputs/experiments/gcn/graph_<patients>.npz with
    neighbours   int16 (subjects, parcels, k)

Usage (CPU, about 5 min per contrast):
    nice -n 19 .venv/bin/python scripts/experiments/gcn/graphs.py
"""

import argparse
import time

import h5py
import numpy as np

from data import CONTRASTS, NBS_INPUT, OUTPUT_DIR, load_contrast

K = 16
N_PARCELS = 1908


def build(patients, k=K, rows_per_chunk=23):
    subjects, _, covariates, stack = load_contrast(patients)
    Z = np.column_stack([np.ones(len(subjects)), covariates])
    projection = Z @ np.linalg.pinv(Z)                          # subjects x subjects
    order = np.argsort(stack)
    undo = np.argsort(order)
    neighbours = np.zeros((len(subjects), N_PARCELS, k), np.int16)
    with h5py.File(NBS_INPUT / 'similarities.mat', 'r') as file:
        data = file['similarity_matrices']
        for start in range(0, N_PARCELS, rows_per_chunk):
            tic = time.time()
            stop = min(start + rows_per_chunk, N_PARCELS)
            block = data[stack[order], start:stop, :][undo].astype(np.float32)   # (subjects, r, parcels)
            flat = block.reshape(len(subjects), -1)
            flat -= (projection @ flat).astype(np.float32)                        # covariate residuals
            block = flat.reshape(block.shape)
            rows = np.arange(start, stop)
            block[:, rows - start, rows] = -np.inf                                 # no self-neighbour
            neighbours[:, start:stop] = np.argpartition(-block, k, axis=2)[:, :, :k]
            print(f'  {patients}: rows {start}-{stop - 1} ({time.time() - tic:.1f}s)', flush=True)
    return subjects, neighbours


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--contrasts', nargs='+', default=CONTRASTS)
    args = parser.parse_args()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    for patients in args.contrasts:
        subjects, neighbours = build(patients)
        np.savez_compressed(OUTPUT_DIR / f'graph_{patients}.npz', subjects=subjects, neighbours=neighbours)
        print(f'saved graph_{patients}.npz', flush=True)


if __name__ == '__main__':
    main()
