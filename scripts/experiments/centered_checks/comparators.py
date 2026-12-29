"""Frozen comparator maps for every weighting (docs/experiments/DECISIONS_experiments.md, Test 1).

voxel  (a-parcel): per parcel, the fraction of its voxels with |t| > 3.1 in the smoothed voxel GLM
parcel           : per parcel, max(|t| of the parcel mean, |t| of the parcel SD)
"""

import time

import numpy as np

from common import THRESHOLD, stacked_t


def voxel_map(X, W, V, voxel_rows, n_parcels=1908, chunk=30000):
    """V: subjects x voxels (parcel-ordered), voxel_rows: parcel row of each voxel."""
    counts = np.zeros((len(W), n_parcels), np.float32)
    for start in range(0, V.shape[1], chunk):
        tic = time.time()
        stop = min(start + chunk, V.shape[1])
        supra = (np.abs(stacked_t(X, W, V[:, start:stop])) > THRESHOLD).astype(np.float32)
        rows = voxel_rows[start:stop]
        starts = np.flatnonzero(np.r_[True, rows[1:] != rows[:-1]])        # parcel runs inside the chunk
        counts[:, rows[starts]] += np.add.reduceat(supra, starts, axis=1)
        print(f'  voxels {start}-{stop - 1}: {time.time() - tic:.1f}s', flush=True)
    return counts / np.bincount(voxel_rows, minlength=n_parcels)


def parcel_map(X, W, mean, sd):
    return np.maximum(np.abs(stacked_t(X, W, mean)), np.abs(stacked_t(X, W, sd)))
