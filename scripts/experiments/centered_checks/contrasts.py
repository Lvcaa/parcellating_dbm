"""EXPERIMENT, extended (docs/experiments/DECISIONS_experiments.md): the same checks for healthy vs each patient group, uncentred and centred.

For healthy (CDR 0 stable) vs demented, progressor and MCI, and for both similarity versions:
  1. ventricle distance : parcel d by distance to the lateral ventricles
  2. block averages     : mean edge d per anatomical block (parcels with purity >= 0.8)
  3. summary model      : are edges just the parcels' summaries? centred: spread only, exp(-c|SD_A - SD_B|);
                          uncentred: mean + spread, exp(-k E|dMean + dSD Z|), Z ~ N(0, 1) (same-shape W1)
  4. ventricle covariate: edge effects with a per-subject lateral-ventricle index
  5. split halves (200) : edge-effect correlation between halves, Dice of the top-95 NBS parcels
Sign everywhere: d = healthy - patients. Exploratory; secondary contrasts are descriptive.

Usage (CPU only, about 25 min):
    OMP_NUM_THREADS=16 OPENBLAS_NUM_THREADS=16 nice -n 19 .venv/bin/python scripts/experiments/centered_checks/contrasts.py
"""

import json
import time

import nibabel as nib
import numpy as np
import pandas as pd
from scipy.ndimage import distance_transform_edt
from scipy.special import ndtr
from scipy.stats import spearmanr

import edges
import subject_data
from common import LABELS, OUTPUT_DIR, ROOT, THRESHOLD, dice_top_k, resampling_weights, split_rows
from run import NBS, anatomy, validate

N_SPLIT = 200
OUT = OUTPUT_DIR / 'contrasts'
CLASSES = ['cortex', 'subcortical', 'brainstem', 'cerebellum', 'wm_csf']


def load(patients):
    """Design [1, patient, 3 scanner, age, male, education], subjects and stack rows (patients first)."""
    data = json.loads((ROOT / 'data/clinical_groups.json').read_text())
    subjects = data['groups'][patients] + data['groups']['cdr0_stable']
    stack = np.array([data['subjects'][s]['stack_index'] - 1 for s in subjects])
    design = np.loadtxt(NBS / 'sim_500/design_matrix.txt')[stack]
    y = np.r_[np.ones(len(data['groups'][patients])), np.zeros(len(data['groups']['cdr0_stable']))]
    X = np.column_stack([np.ones(len(y)), y, design[:, 2:]])
    return X, subjects, stack


def summary_model(mean, sd, k, centred):
    """Similarity two same-shape (Gaussian) parcels would have, from their means and SDs only."""
    def model(start, stop):
        s = np.abs(sd[:, start:stop, None] - sd[:, None, :]) + 1e-9
        if centred:
            w = s * np.sqrt(2 / np.pi)
        else:
            m = mean[:, start:stop, None] - mean[:, None, :]
            w = s * np.sqrt(2 / np.pi) * np.exp(-m ** 2 / (2 * s ** 2)) + m * (1 - 2 * ndtr(-m / s))
        return np.exp(-k * w).astype(np.float32)
    return model


def parcel_classes():
    labels = pd.read_csv(LABELS)
    cls = labels.region.map(anatomy).where(labels.region != 'Brain-stem', 'brainstem')
    cls = cls.replace({'deep': 'subcortical'})
    return cls.values, labels.purity.values >= 0.8


def ventricle_distance():
    """Shortest distance (mm) from any voxel of each parcel to the template lateral ventricles."""
    voxels, rows, shape = subject_data.kept_voxels()
    mask = np.isin(np.asarray(nib.load(subject_data.VENTRICLES).dataobj), subject_data.LATERAL_VENTRICLES)
    dist = distance_transform_edt(~mask).ravel()[voxels]
    out = np.full(1908, np.inf)
    np.minimum.at(out, rows, dist)
    return out


def summarise(full, X, cls, pure, distance, deep):
    n1, n2 = X[:, 1].sum(), len(X) - X[:, 1].sum()
    to_d = -np.sqrt(1 / n1 + 1 / n2)                                   # t (patients higher) -> healthy - patients
    iu = np.triu_indices(1908, 1)
    deep_edges = (deep[:, None] & deep[None, :])[iu]

    def block(t, a, b):
        sel = (cls == a) & pure, (cls == b) & pure
        d = (t * to_d)[np.ix_(*sel)]
        return float(d[~np.eye(*d.shape, dtype=bool)].mean() if a == b else d.mean())

    def effect(t):
        return {'deep_mean_d': float((t[iu] * to_d)[deep_edges].mean()),
                'edges_|t|>3.1': int((np.abs(t[iu]) > THRESHOLD).sum()),
                'deep_edges_|t|>3.1': int((np.abs(t[iu][deep_edges]) > THRESHOLD).sum())}

    parcel_d = full['t'].sum(1) / 1907 * to_d
    bins = {'<=2mm': distance <= 2, '2-10mm': (distance > 2) & (distance <= 10), '>10mm': distance > 10}
    v, g = full['ventricles'], X[:, 1]
    pooled = np.sqrt((v[g == 1].var(ddof=1) * (n1 - 1) + v[g == 0].var(ddof=1) * (n2 - 1)) / (n1 + n2 - 2))
    return {
        'ventricle_distance': {**{k: float(parcel_d[m].mean()) for k, m in bins.items()},
                               'spearman_distance_vs_d': float(spearmanr(distance, parcel_d)[0])},
        'blocks_purity_0.8': {f'{a}-{b}': block(full['t'], a, b) for a, b in
                              [('subcortical', 'subcortical'), ('subcortical', 'brainstem'),
                               ('subcortical', 'cortex'), ('subcortical', 'cerebellum'), ('cortex', 'cortex')]},
        'summary_model': {'subject_r_median_deep': float(np.median(full['r_spread'][iu][deep_edges])),
                          'edge_effect_corr_all': float(np.corrcoef(full['t'][iu], full['t_spread'][iu])[0, 1]),
                          'edge_effect_corr_deep': float(np.corrcoef(full['t'][iu][deep_edges],
                                                                     full['t_spread'][iu][deep_edges])[0, 1]),
                          'actual': effect(full['t']), 'controlled': effect(full['t_ctrl'])},
        'ventricles': {'ventricle_d_healthy_minus_patients': float((v[g == 0].mean() - v[g == 1].mean()) / pooled),
                       'base': effect(full['t']), 'with_ventricles': effect(full['t_vent'])},
    }


def main():
    tic = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    cls, pure = parcel_classes()
    deep = np.isin(cls, ['subcortical', 'brainstem']) & pure
    distance = ventricle_distance()
    report = {}
    for patients in ['demented', 'progressor', 'mci']:
        X, subjects, stack = load(patients)
        W = resampling_weights(X, n_boot=0, n_split=N_SPLIT)
        _, first, second = split_rows(0, N_SPLIT)
        mean, sd, ratio = subject_data.parcel_mean_sd(subjects)
        k = float(np.median(ratio)) / np.sqrt(2 / np.pi)               # calibrates the Gaussian shape (k = 1.02)
        ventricles = subject_data.ventricle_index(subjects, OUT)
        print(f'{patients}: {int(X[:, 1].sum())} vs {int((X[:, 1] == 0).sum())}, k = {k:.3f} '
              f'({time.time() - tic:.0f}s)', flush=True)
        for variant, centred in [('sim_500', False), ('sim_500_centered', True)]:
            out = edges.edge_pass(NBS / variant / 'similarities.mat', X, W, stack, ventricles,
                                  model=summary_model(mean, sd, k, centred),
                                  split_pairs=(first, second), deep=deep)
            check = validate(out['t'], variant, f'{patients}_vs_cdr0_stable')
            maps = edges.degree_maps(out, len(W))
            dice = [dice_top_k(maps[a], maps[b], seed=s) for s, (a, b) in enumerate(zip(first, second))]
            out['ventricles'] = ventricles
            result = summarise(out, X, cls, pure, distance, deep)
            result['split_halves'] = {'edge_corr_all_median': float(np.median(out['split_corr']['all'])),
                                      'edge_corr_deep_median': float(np.median(out['split_corr']['deep'])),
                                      'degree_dice_top95_median': float(np.median(dice))}
            result['validation'] = check
            report[f'healthy_vs_{patients}|{"centred" if centred else "uncentred"}'] = result
            (OUT / 'report.json').write_text(json.dumps(report, indent=2))
            print(f'  {variant} done ({time.time() - tic:.0f}s)', flush=True)
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
