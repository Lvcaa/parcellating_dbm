"""Test 1: is there within-parcel shape information beyond mean and SD? (exploratory, healthy vs demented)

1. Descriptive: skew, excess kurtosis, bimodality coefficient (BC), Bowley skew over subjects x parcels.
2. Consistency: does a parcel's average shape replicate between two random halves of the subjects?
3. Group effect per parcel and shape statistic, same design as before, (a) plain, (b) + the parcel's mean and SD.
   Null: 1000 label permutations -> count of |t| > 3 and max |t| (family-wise p).
4. Split halves (50): correlation of the (b) t-maps between halves.

Usage:  OMP_NUM_THREADS=16 nice -n 19 ../../../.venv/bin/python test1_shape.py
"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from glm import group_t
from shape_stats import NAMES, subject_shapes

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / 'scripts/experiments/centered_checks'))
from contrasts import load  # noqa: E402

OUT = ROOT / 'outputs/experiments/shape_tests/test1'
LABELS = ROOT / 'outputs/nbs/results/clinical_groups/sim_500/parcel_regions_degree.csv'
SHAPES = ['skew', 'kurt', 'bc', 'bowley']
N_PERM, N_SPLIT, T = 1000, 50, 3.0


def parcel_class():
    region = pd.read_csv(LABELS).region.str.lower()
    return np.where(region.str.startswith('cortex'), 'cortex',
                    np.where(region.str.startswith('cerebellum'), 'cerebellum', 'deep/other'))


def describe(S, cls):
    out = {}
    for name in SHAPES:
        x = S[NAMES.index(name)]
        q = np.percentile(x, [5, 25, 50, 75, 95])
        out[name] = {'pct_5_25_50_75_95': np.round(q, 3).tolist(),
                     'median_by_class': {c: round(float(np.median(x[:, cls == c])), 3) for c in np.unique(cls)}}
    out['bc']['share_above_0.555'] = round(float((S[NAMES.index('bc')] > 0.555).mean()), 3)
    out['iid_gaussian_se_n500'] = {'skew': round(np.sqrt(6 / 500), 3), 'kurt': round(np.sqrt(24 / 500), 3)}
    return out


def consistency(S, rng):
    """Correlation over parcels of the subject-averaged statistic, between two random halves."""
    half = rng.permutation(S.shape[1]) < S.shape[1] // 2
    return {n: round(float(np.corrcoef(S[NAMES.index(n)][half].mean(0), S[NAMES.index(n)][~half].mean(0))[0, 1]), 3)
            for n in NAMES}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    X, subjects, _ = load('demented')
    cache = OUT / 'shapes.npz'
    if cache.exists():
        S = np.load(cache)['S']
    else:
        S = subject_shapes(subjects)
        np.savez(cache, S=S, subjects=subjects)
    cls = parcel_class()
    Z, g = np.delete(X, 1, 1), X[:, 1]
    G = np.column_stack([g] + [rng.permutation(g) for _ in range(N_PERM)])
    C = np.stack([S[0], S[1]], 2).astype(np.float64)         # per-parcel mean and SD
    t_mean = group_t(S[0].astype(np.float64), g[:, None], Z)[0]

    report = {'n_subjects': len(subjects), 'n_demented': int(g.sum()),
              'describe': describe(S, cls), 'half_consistency_r': consistency(S, rng), 'group': {}}
    for name in ['mean', 'sd'] + SHAPES:
        Y = S[NAMES.index(name)].astype(np.float64)
        for label, cov in [('plain', None), ('adj_mean_sd', None if name in ('mean', 'sd') else C)]:
            if name in ('mean', 'sd') and label == 'adj_mean_sd':
                continue
            t = group_t(Y, G, Z, cov)
            count, peak = (np.abs(t) > T).sum(1), np.abs(t).max(1)
            hits = np.flatnonzero(np.abs(t[0]) > T)
            report['group'][f'{name}/{label}'] = {
                'n_abs_t_gt_3': int(count[0]), 'perm_count_95pct': float(np.percentile(count[1:], 95)),
                'p_count': float((count[1:] >= count[0]).mean()),
                'max_abs_t': round(float(peak[0]), 2), 'p_fwe_max': float((peak[1:] >= peak[0]).mean()),
                'n_fwe_sig': int((np.abs(t[0]) > np.percentile(peak[1:], 95)).sum()),
                'hits_by_class': pd.Series(cls[hits]).value_counts().to_dict(),
                'r_with_mean_t': round(float(np.corrcoef(t[0], t_mean)[0, 1]), 3)}
            np.save(OUT / f't_{name}_{label}.npy', t[0])

    # split halves of the adjusted shape maps (stratified by group)
    for name in SHAPES:
        Y = S[NAMES.index(name)].astype(np.float64)
        r = []
        for _ in range(N_SPLIT):
            half = np.zeros(len(g), bool)
            for v in (0, 1):
                idx = rng.permutation(np.flatnonzero(g == v))
                half[idx[:len(idx) // 2]] = True
            ta, tb = (group_t(Y[h], g[h, None], Z[h], C[h])[0] for h in (half, ~half))
            r.append(np.corrcoef(ta, tb)[0, 1])
        report['group'][f'{name}/adj_mean_sd']['split_half_r_median_iqr'] = np.round(
            np.percentile(r, [50, 25, 75]), 3).tolist()

    (OUT / 'report.json').write_text(json.dumps(report, indent=1))
    print(json.dumps(report, indent=1))


if __name__ == '__main__':
    main()
