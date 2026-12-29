"""EXPERIMENT (docs/experiments/DECISIONS_experiments.md, 2026-12-02): is the centred NBS signal more than spread or ventricles?

Demented vs CDR 0 stable, 776 subjects. Computes, with all heavy data in memory:
  1. spread  : spread-only edges (centred W1 = c*|SD_A - SD_B|), and the centred effect controlled for them
  2. ventricles: edge effects with a per-subject lateral-ventricle covariate
  3. split halves (200, group x scanner): reproducibility of every map
  4. frozen Test 1 maps and metrics (answer key, AUC, precision@95, 1000 bootstraps)
Small results go to outputs/experiments/centered_checks/ (maps.npz, full_sample.npz, report.json).

Usage (nice, at most 16 BLAS threads):
    OMP_NUM_THREADS=16 OPENBLAS_NUM_THREADS=16 nice -n 19 .venv/bin/python scripts/experiments/centered_checks/run.py
    ... run.py --evaluate-only      # reuse the saved maps
"""

import argparse
import json
import time

import h5py
import nibabel as nib
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

import comparators
import edges
import subject_data
from common import (OUTPUT_DIR, LABELS, ROOT, THRESHOLD, N_BOOT, N_SPLIT, auc, dice_top_k, largest_component,
                    load_design, precision_at_k, resampling_weights, split_rows)

NBS = ROOT / 'outputs/nbs'
STORED = NBS / 'results/clinical_groups/{variant}/{run}_dir{direction}_t3.1_500perms.mat'
PEAKS = np.array([[-30, -10, -28], [34, -8, -30], [-8, -48, 32], [4, 34, -12]])     # Wang 2015, frozen
DELTA = 0.05


def anatomy(region):
    if region.startswith('cortex:'):
        return 'cortex'
    if region.startswith('cerebellum'):
        return 'cerebellum'
    if region in ('white matter', 'CSF'):
        return 'wm_csf'
    return 'deep'                       # subcortical grey + brain-stem


def answer_key(voxels, voxel_rows, shape, radius=8.0):
    """Frozen key: parcels with at least one voxel centre within 8 mm of a peak."""
    affine = nib.load(ROOT / 'atlas_FSL.nii.gz').affine
    mm = nib.affines.apply_affine(affine, np.column_stack(np.unravel_index(voxels, shape)))
    near = np.zeros(len(voxels), bool)
    for peak in PEAKS:
        near |= np.linalg.norm(mm - peak, axis=1) <= radius
    return np.bincount(voxel_rows[near], minlength=1908) > 0


def validate(t, variant, run='demented_vs_cdr0_stable'):
    """Frozen rule: our largest-component edges must equal the stored MATLAB component,
    except edges with |t - 3.1| < 1e-4. Our t is 'first group higher' (= dir+1); dir-1 stores -t."""
    iu, ju = np.triu_indices(1908, 1)
    report = {}
    for direction, sign in [('+1', 1), ('-1', -1)]:
        with h5py.File(str(STORED).format(variant=variant, run=run, direction=direction), 'r') as file:
            nbs = file['result/NBS']
            stored_t = nbs['test_stat'][:][iu, ju]
            stored = np.zeros((1908, 1908), bool)
            has_component = bool(int(nbs['n'][0, 0]))                    # a direction may have none significant
            if has_component:
                s = file[nbs['con_mat'][0, 0]]
                jc = s['jc'][:].astype(int)
                rows, cols = s['ir'][:].astype(int), np.repeat(np.arange(len(jc) - 1), np.diff(jc))
                stored[np.minimum(rows, cols), np.maximum(rows, cols)] = True
        stored = stored[iu, ju]
        ours_t = sign * t[iu, ju]
        supra = np.flatnonzero(ours_t > THRESHOLD)
        ours = np.zeros(len(iu), bool)
        ours[supra[largest_component(iu[supra], ju[supra], 1908)]] = True
        near = np.abs(stored_t - THRESHOLD) < 1e-4
        mismatch = int(((ours != stored) & ~near).sum()) if has_component else 0   # none stored: t only
        report[direction] = {'max_abs_t_diff': float(np.abs(ours_t - stored_t).max()),
                             'edges_ours': int(ours.sum()) if has_component else None,
                             'edges_stored': int(stored.sum()), 'mismatch_not_near_threshold': mismatch}
        if mismatch or report[direction]['max_abs_t_diff'] > 1e-3:
            raise SystemExit(f'Validation failed for {variant} dir{direction}: {report[direction]}')
    return report


def compute():
    tic = time.time()
    X, subjects, stack = load_design()
    W = resampling_weights(X)
    labels = pd.read_csv(LABELS)
    deep = ((labels.region.map(anatomy) == 'deep') & (labels.purity >= 0.8)).values
    print(f'{len(subjects)} subjects, {len(W)} weightings, {deep.sum()} deep high-purity parcels', flush=True)

    mean, sd, ratio = subject_data.parcel_mean_sd(subjects)
    spread_c = float(np.median(ratio))
    print(f'parcel mean/SD done ({time.time() - tic:.0f}s); spread constant c = {spread_c:.3f}', flush=True)
    scratch = ROOT / 'outputs/experiments/centered_checks/tmp'
    scratch.mkdir(parents=True, exist_ok=True)
    ventricles = subject_data.ventricle_index(subjects, scratch)
    scratch.rmdir()
    print(f'ventricle index done ({time.time() - tic:.0f}s)', flush=True)

    voxels, voxel_rows, shape = subject_data.kept_voxels()
    V = subject_data.smoothed_voxels(subjects, voxels, shape)
    print(f'smoothed voxels {V.shape} ({time.time() - tic:.0f}s)', flush=True)
    maps = {'voxel': comparators.voxel_map(X, W, V, voxel_rows)}
    del V
    maps['parcel'] = comparators.parcel_map(X, W, mean, sd)
    print(f'comparator maps done ({time.time() - tic:.0f}s)', flush=True)

    boots, first, second = split_rows(N_BOOT, N_SPLIT)
    full = {'ventricles': ventricles, 'sd_full': sd, 'mean_full': mean, 'key': answer_key(voxels, voxel_rows, shape),
            'deep': deep, 'spread_c': spread_c}
    checks = {}
    for variant, short, use_sd in [('sim_500', 'U', False), ('sim_500_centered', 'C', True)]:
        print(f'edge pass {variant}', flush=True)
        out = edges.edge_pass(NBS / variant / 'similarities.mat', X, W, stack, ventricles,
                              sd=sd if use_sd else None, spread_c=spread_c,
                              split_pairs=(first, second), deep=deep)
        checks[variant] = validate(out['t'], variant)
        print(f'  validation: {checks[variant]}', flush=True)
        maps[f'degree_{short}'] = edges.degree_maps(out, len(W))
        maps[f'supra_sum_{short}'] = out['row_supra_sum']
        maps[f'row_mean_t_{short}'] = out['row_mean_t']
        for key in ['t', 't_vent', 't_spread', 't_ctrl', 'r_spread']:
            if key in out:
                full[f'{key}_{short}'] = out[key]
        full[f'split_corr_all_{short}'] = out['split_corr']['all']
        full[f'split_corr_deep_{short}'] = out['split_corr']['deep']
        print(f'  done ({time.time() - tic:.0f}s)', flush=True)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUTPUT_DIR / 'maps.npz', **maps)
    np.savez_compressed(OUTPUT_DIR / 'full_sample.npz', **full)
    (OUTPUT_DIR / 'validation.json').write_text(json.dumps(checks, indent=2))
    print(f'saved ({time.time() - tic:.0f}s)', flush=True)


def verdict(low, high):
    if low > 0:
        return 'NBS better'
    if high < 0:
        return 'comparator better'
    return 'practically equivalent' if (low > -DELTA and high < DELTA) else 'inconclusive'


def evaluate():
    maps = dict(np.load(OUTPUT_DIR / 'maps.npz'))
    full = dict(np.load(OUTPUT_DIR / 'full_sample.npz'))
    X, _, _ = load_design()
    n1, n2 = X[:, 1].sum(), len(X) - X[:, 1].sum()
    to_d = -np.sqrt(1 / n1 + 1 / n2)                     # t (demented higher) -> d (stable - demented)
    key, deep = full['key'], full['deep']
    boots, first, second = split_rows(N_BOOT, N_SPLIT)
    report = {'key_parcels': int(key.sum()), 'deep_parcels': int(deep.sum())}

    # ---- Test 4 (frozen Test 1): answer key
    names = ['degree_U', 'degree_C', 'voxel', 'parcel']
    test1 = {m: {'auc': auc(maps[m][0], key), 'precision95': precision_at_k(maps[m][0], key)} for m in names}
    boot_auc = {m: np.array([auc(maps[m][b], key) for b in boots]) for m in names}
    for nbs in ['degree_U', 'degree_C']:
        for comp in ['voxel', 'parcel']:
            diff = boot_auc[nbs] - boot_auc[comp]
            low, high = np.percentile(diff, [2.5, 97.5])
            test1[f'{nbs} - {comp}'] = {'diff': test1[nbs]['auc'] - test1[comp]['auc'], 'ci': [low, high],
                                        'verdict': verdict(low, high)}
    report['test4_answer_key'] = test1

    # ---- Test 3 (frozen Test 2): split halves
    test2 = {}
    for m in names + ['supra_sum_U', 'supra_sum_C', 'row_mean_t_U', 'row_mean_t_C']:
        dice = np.array([dice_top_k(maps[m][a], maps[m][b], seed=s) for s, (a, b) in enumerate(zip(first, second))])
        rho = np.array([spearmanr(maps[m][a], maps[m][b])[0] for a, b in zip(first, second)])
        test2[m] = {'dice_median': float(np.median(dice)), 'dice_95': np.percentile(dice, [2.5, 97.5]).tolist(),
                    'rho_median': float(np.nanmedian(rho)), '_dice': dice}
    for nbs in ['degree_U', 'degree_C']:
        diff = test2[nbs]['_dice'] - test2['voxel']['_dice']
        low, high = np.percentile(diff, [2.5, 97.5])
        test2[f'{nbs} - voxel'] = {'dice_diff_median': float(np.median(diff)), 'ci': [low, high],
                                   'not_clearly_less_reproducible': bool(low > -DELTA)}
    for short in 'UC':
        test2[f'edge_t_split_corr_{short}'] = {'all_median': float(np.median(full[f'split_corr_all_{short}'])),
                                               'deep_median': float(np.median(full[f'split_corr_deep_{short}']))}
    for m in list(test2):
        test2[m].pop('_dice', None)
    report['test3_split_halves'] = test2
    for nbs in ['degree_U', 'degree_C']:
        report[f'positive_claim_{nbs}'] = (test1[f'{nbs} - voxel']['verdict'] == 'NBS better'
                                           and test1[f'{nbs} - parcel']['verdict'] == 'NBS better'
                                           and test2[f'{nbs} - voxel']['not_clearly_less_reproducible'])

    # ---- Tests 1-2: spread and ventricles (full sample, centred; uncentred for reference)
    iu = np.triu_indices(1908, 1)
    deep_edges = (deep[:, None] & deep[None, :])[iu]
    def summary(t):
        d = t[iu] * to_d
        return {'deep_mean_d': float(d[deep_edges].mean()), 'all_mean_d': float(d.mean()),
                'edges_|t|>3.1': int((np.abs(t[iu]) > THRESHOLD).sum()),
                'deep_edges_|t|>3.1': int((np.abs(t[iu][deep_edges]) > THRESHOLD).sum())}
    spread = {'c': float(full['spread_c']),
              'actual_centred': summary(full['t_C']),
              'spread_only_model': summary(full['t_spread_C']),
              'centred_controlled_for_spread': summary(full['t_ctrl_C']),
              'edge_d_corr_actual_vs_spread_all': float(np.corrcoef(full['t_C'][iu], full['t_spread_C'][iu])[0, 1]),
              'edge_d_corr_actual_vs_spread_deep': float(np.corrcoef(full['t_C'][iu][deep_edges],
                                                                     full['t_spread_C'][iu][deep_edges])[0, 1]),
              'subject_level_r_median_all': float(np.median(full['r_spread_C'][iu])),
              'subject_level_r_median_deep': float(np.median(full['r_spread_C'][iu][deep_edges]))}
    report['test1_spread'] = spread
    v, g = full['ventricles'], X[:, 1]
    pooled = np.sqrt(((v[g == 1].var(ddof=1) * (n1 - 1)) + v[g == 0].var(ddof=1) * (n2 - 1)) / (n1 + n2 - 2))
    report['test2_ventricles'] = {
        'ventricle_d_stable_minus_demented': float((v[g == 0].mean() - v[g == 1].mean()) / pooled),
        'centred': {'base': summary(full['t_C']), 'with_ventricles': summary(full['t_vent_C'])},
        'uncentred': {'base': summary(full['t_U']), 'with_ventricles': summary(full['t_vent_U'])}}

    (OUTPUT_DIR / 'report.json').write_text(json.dumps(report, indent=2, default=float))
    print(json.dumps(report, indent=2, default=float))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--evaluate-only', action='store_true')
    args = parser.parse_args()
    if not args.evaluate_only:
        compute()
    evaluate()
