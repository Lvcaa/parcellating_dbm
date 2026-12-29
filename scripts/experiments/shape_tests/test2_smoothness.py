"""Test 2: how smooth are the log-Jacobian maps? (exploratory)

Residuals of the same GLM (healthy vs demented design), standardised per voxel over subjects (u). For a Gaussian
random field, FWHM along an axis = sqrt(4 ln 2 / var(du/dx)) (Forman 1995 / Kiebel 1999; what FSL smoothest does,
without its small-sample correction). du/dx = difference between neighbouring kept voxels.
Per parcel: the same, using only neighbour pairs inside the parcel; resels = voxels / (FWHMx FWHMy FWHMz).

Usage:  OMP_NUM_THREADS=16 nice -n 19 .venv/bin/python scripts/experiments/shape_tests/test2_smoothness.py
"""

import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / 'scripts/experiments/centered_checks'))
from contrasts import load  # noqa: E402
from subject_data import kept_voxels, load_values  # noqa: E402

OUT = ROOT / 'outputs/experiments/shape_tests/test2'


def residual_fields(subjects, X):
    with ThreadPoolExecutor(8) as pool:
        Y = np.stack(list(pool.map(lambda s: load_values(s)[0], subjects))).astype(np.float32)
    Y -= X @ (np.linalg.pinv(X) @ Y)
    Y /= Y.std(0) + 1e-12
    return Y


def neighbour_pairs(voxels, shape):
    """For each axis, index pairs (into the kept-voxel order) of kept voxels that are neighbours."""
    where = np.full(np.prod(shape), -1)
    where[voxels] = np.arange(len(voxels))
    strides = [shape[1] * shape[2], shape[2], 1]
    pairs = []
    for s in strides:
        b = where[np.minimum(voxels + s, len(where) - 1)]
        ok = b >= 0
        pairs.append((np.flatnonzero(ok), b[ok]))
    return pairs


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    X, subjects, _ = load('demented')
    voxels, rows, shape = kept_voxels()
    U = residual_fields(subjects, X)
    n_parcels = rows.max() + 1
    lam_global, lam_parcel = [], []
    for a, b in neighbour_pairs(voxels, shape):
        d2 = ((U[:, a] - U[:, b]) ** 2).mean(0)                    # per pair, averaged over subjects
        lam_global.append(d2.mean())
        same = rows[a] == rows[b]
        s = np.bincount(rows[a][same], d2[same], n_parcels)
        c = np.bincount(rows[a][same], minlength=n_parcels)
        lam_parcel.append(s / np.maximum(c, 1))
    fwhm = np.sqrt(4 * np.log(2) / np.array(lam_global))
    fwhm_p = np.sqrt(4 * np.log(2) / np.array(lam_parcel))           # (3, parcels)
    size = np.bincount(rows)
    resels = size / fwhm_p.prod(0)
    report = {'n_subjects': len(subjects), 'fwhm_mm_xyz_global': np.round(fwhm, 2).tolist(),
              'fwhm_mm_geometric_mean_global': round(float(np.prod(fwhm) ** (1 / 3)), 2),
              'parcel_fwhm_geomean_pct_5_50_95': np.round(np.percentile(fwhm_p.prod(0) ** (1 / 3), [5, 50, 95]), 2).tolist(),
              'parcel_voxels_median': int(np.median(size)),
              'resels_per_parcel_pct_5_25_50_75_95': np.round(np.percentile(resels, [5, 25, 50, 75, 95]), 1).tolist()}
    np.savez(OUT / 'parcel_smoothness.npz', fwhm=fwhm_p, resels=resels)
    (OUT / 'report.json').write_text(json.dumps(report, indent=1))
    print(json.dumps(report, indent=1))


if __name__ == '__main__':
    main()
