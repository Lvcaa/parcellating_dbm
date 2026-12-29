"""Test 3: can Wasserstein edges detect planted uneven effects better than parcel mean + SD? (exploratory)

Design fixed in docs/experiments/TEMP_shape_tests_decisions.md before running. Healthy subjects only, fake groups,
effects planted in 60 parcels (60 null parcels as controls); AUC of each parcel score, planted vs null.

Usage:  OMP_NUM_THREADS=16 nice -n 19 .venv/bin/python scripts/experiments/shape_tests/test3_planted.py
"""

import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.stats import skew

from glm import group_t

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / 'scripts/experiments/centered_checks'))
sys.path.insert(0, str(ROOT / 'scripts/graph_building'))
from common import auc  # noqa: E402
from contrasts import load  # noqa: E402
from subject_data import kept_voxels, load_values  # noqa: E402
from wasserstein_distance import WassersteinDistanceComputer  # noqa: E402

OUT = ROOT / 'outputs/experiments/shape_tests/test3'
LABELS = ROOT / 'outputs/nbs/results/clinical_groups/sim_500/parcel_regions_degree.csv'
N_EACH, N_PATIENTS, SPLITS, T = 60, 225, 3, 3.1
CONDITIONS = [('E1_half', 0.2), ('E1_half', 0.4), ('E2_focal', 0.2), ('E2_focal', 0.4), ('E3_shape', None)]
GRID = WassersteinDistanceComputer(quantile_count=500).quantile_grid
DEVICE = 'cuda'


def choose_parcels(rng):
    pure = np.flatnonzero(pd.read_csv(LABELS).purity.values >= 0.8)
    pick = rng.choice(pure, 2 * N_EACH, replace=False)
    return pick[:N_EACH], pick[N_EACH:]


def upper_voxels(planted, rng):
    """Per planted parcel, the voxel order (within the parcel) along a random direction, highest first."""
    voxels, rows, shape = kept_voxels()
    coords = np.column_stack(np.unravel_index(voxels, shape)).astype(float)
    order = {}
    for p in planted:
        u = rng.normal(size=3)
        order[p] = np.argsort(-(coords[rows == p] @ (u / np.linalg.norm(u))))
    return order


def plant(x, order, kind, d, sigma_b):
    """Return a modified copy of one subject's parcel values."""
    x = x.astype(np.float64).copy()
    if kind == 'E1_half':
        x[order[:len(x) // 2]] += 2 * d * sigma_b
    elif kind == 'E2_focal':
        x[order[:len(x) // 5]] += 5 * d * sigma_b
    else:
        m, s = x.mean(), x.std()
        x[order[:len(x) // 5]] += s
        x = (x - x.mean()) / x.std() * s + m
    return x


def edge_degree(Q, rows, Z, g):
    """Fraction of each row parcel's edges with |t| > T (exp(-W1) similarities)."""
    out = []
    for r in rows:
        w = (Q[:, r:r + 1] - Q).abs().mean(-1)                      # (subjects, parcels)
        y = torch.exp(-w).cpu().numpy().astype(np.float64)
        y = np.delete(y, r, 1)
        out.append((np.abs(group_t(y, g[:, None], Z)[0]) > T).mean())
    return np.array(out)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    X, subjects, _ = load('demented')
    healthy = X[:, 1] == 0
    X, subjects = X[healthy], [s for s, h in zip(subjects, healthy) if h]
    planted, null = choose_parcels(rng)
    order = upper_voxels(planted, rng)
    targets = np.r_[planted, null]
    key = np.r_[np.ones(N_EACH), np.zeros(N_EACH)].astype(bool)

    data = [load_values(s) for s in subjects]
    with ThreadPoolExecutor(16) as pool:
        Q0 = np.stack(list(pool.map(lambda vo: np.stack([GRID(vo[0][a:b]) for a, b in zip(vo[1][:-1], vo[1][1:])]),
                                    data)))                          # (subjects, parcels, 500)
    seg = {p: [v[o[p]:o[p + 1]] for v, o in data] for p in targets}
    sigma_b = {p: np.std([x.mean() for x in seg[p]]) for p in planted}
    Z = np.delete(X, 1, 1)

    results = []
    for split in range(SPLITS):
        srng = np.random.default_rng(split)
        g = np.zeros(len(subjects))
        g[srng.choice(len(subjects), N_PATIENTS, replace=False)] = 1
        for kind, d in CONDITIONS:
            Q = Q0.copy()
            vals = {p: list(seg[p]) for p in targets}
            for p in planted:
                for i in np.flatnonzero(g):
                    vals[p][i] = plant(seg[p][i], order[p], kind, d, sigma_b[p])
                    Q[i, p] = GRID(vals[p][i].astype(np.float32))
            summ = {n: np.array([[f(x) for x in vals[p]] for p in targets]).T
                    for n, f in [('mean', np.mean), ('sd', np.std), ('skew', skew)]}
            t = {n: np.abs(group_t(summ[n], g[:, None], Z)[0]) for n in summ}
            scores = {'mean_sd': np.maximum(t['mean'], t['sd']), 'skew': t['skew']}
            Qt = torch.from_numpy(Q).to(DEVICE)
            scores['wass_uncentred'] = edge_degree(Qt, targets, Z, g)
            Qt -= Qt.mean(-1, keepdim=True)          # centred: quantile grid minus its own mean
            scores['wass_centred'] = edge_degree(Qt, targets, Z, g)
            del Qt
            row = {'split': split, 'effect': kind, 'd': d}
            row.update({f'auc_{k}': round(float(auc(v, key)), 3) for k, v in scores.items()})
            row.update({f'median_planted_{k}': round(float(np.median(v[:N_EACH])), 3) for k, v in scores.items()})
            print(row, flush=True)
            results.append(row)

    table = pd.DataFrame(results)
    table.to_csv(OUT / 'results.csv', index=False)
    summary = table.drop(columns='split').fillna({'d': -1}).groupby(['effect', 'd']).mean().round(3)
    print(summary.to_string())
    (OUT / 'summary.json').write_text(summary.reset_index().to_json(orient='records', indent=1))


if __name__ == '__main__':
    main()
