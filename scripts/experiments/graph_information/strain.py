"""Test B1 of decisions.md: direction of deformation, which log det J (our current input) throws away.

Per kept voxel, from the stored warp (read only; ITK displacement in LPS mm on the template grid):
J = I + du/dx (central differences, physical units), log-strain L = 1/2 log(J^T J). trace(L) = log det J.
Per parcel: mean of the 5 deviatoric components of L (orthonormal basis: shape change at fixed volume) and mean
log-anisotropy 1/2 log(largest / smallest eigenvalue of J^T J).

B0 gate (--check, always run first): our log det J must match the stored parcel log-J (CreateJacobianDeterminantImage,
log) with voxel r > 0.99 on each of 5 subjects, or the script stops.
Writes outputs/experiments/graph_information/strain/ (strain.npz: subjects x parcels x 6; report.json with claim_B1).

Usage (CPU, nice; gate about 1 min, full run about 15-30 min):
    nice -n 19 .venv/bin/python scripts/experiments/graph_information/strain.py --check
    OMP_NUM_THREADS=1 nice -n 19 .venv/bin/python scripts/experiments/graph_information/strain.py --workers 8
"""

import argparse
import json
from pathlib import Path

import nibabel as nib
import numpy as np
from joblib import Parallel, delayed

from shared import OUTPUT_DIR, evaluate, kept_voxels, load_cohort, load_values, normative, pca, reference_features

WARPS = Path('/home/lucagalli/Data/our-data/subjects-reg')        # read only
GATE_R = 0.99
S2, S6 = np.sqrt(2), np.sqrt(6)


def jacobians(subject, voxels):
    """(kept voxels, 3, 3) Jacobian of the subject's warp, in LPS physical coordinates."""
    image = nib.load(WARPS / subject / 'Reg_/_SyN1Warp.nii.gz')
    u = np.asarray(image.dataobj, np.float32)[:, :, :, 0, :]            # (x, y, z, component), LPS mm
    to_lps = np.diag([-1, -1, 1]) @ image.affine[:3, :3]                # voxel index -> LPS mm
    du_dv = np.stack([np.stack(np.gradient(u[..., c]), -1).reshape(-1, 3)[voxels] for c in range(3)], 1)
    return np.eye(3, dtype=np.float32) + du_dv @ np.linalg.inv(to_lps).astype(np.float32)


def voxel_strain(j):
    """(V, 3, 3) -> log det J (V,), deviatoric log-strain (V, 5), log-anisotropy (V,)."""
    eigenvalues, vectors = np.linalg.eigh(np.einsum('vki,vkj->vij', j, j).astype(np.float64))
    log_stretch = 0.5 * np.log(eigenvalues)
    L = np.einsum('vik,vk,vjk->vij', vectors, log_stretch, vectors)
    dev = np.column_stack([(L[:, 0, 0] - L[:, 1, 1]) / S2, (2 * L[:, 2, 2] - L[:, 0, 0] - L[:, 1, 1]) / S6,
                           S2 * L[:, 0, 1], S2 * L[:, 0, 2], S2 * L[:, 1, 2]])
    return log_stretch.sum(1), dev, log_stretch[:, 2] - log_stretch[:, 0]


def parcel_features(subject, voxels, rows):
    _, dev, anisotropy = voxel_strain(jacobians(subject, voxels))
    size = np.bincount(rows)
    per_voxel = np.column_stack([dev, anisotropy])
    return np.stack([np.bincount(rows, per_voxel[:, k]) / size for k in range(6)], 1).astype(np.float32)


def gate(subjects, voxels):
    result = {}
    for subject in subjects:
        j = jacobians(subject, voxels)
        log_det, _, _ = voxel_strain(j)
        stored = load_values(subject)[0]
        direct = np.log(np.linalg.det(j.astype(np.float64)))
        result[subject] = {'r_trace_L': float(np.corrcoef(log_det, stored)[0, 1]),
                           'r_log_det': float(np.corrcoef(direct, stored)[0, 1]),
                           'mean_abs_diff': float(np.abs(direct - stored).mean()),
                           'negative_det': int((np.linalg.det(j) <= 0).sum())}
        print(subject, result[subject], flush=True)
    return result, all(v['r_log_det'] > GATE_R for v in result.values())


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--check', action='store_true', help='B0 gate only')
    parser.add_argument('--workers', type=int, default=8)
    args = parser.parse_args()

    subjects, labels, covariates, _ = load_cohort()
    healthy = np.flatnonzero(labels == 0)
    voxels, rows, _ = kept_voxels()
    out = OUTPUT_DIR / 'strain'
    out.mkdir(parents=True, exist_ok=True)
    gate_result, passed = gate(list(np.random.default_rng(0).choice(subjects, 5, replace=False)), voxels)
    (out / 'gate.json').write_text(json.dumps({'passed': passed, 'subjects': gate_result}, indent=2))
    print('B0 gate passed' if passed else 'B0 gate FAILED: stopping', flush=True)
    if args.check or not passed:
        return

    features = np.array(Parallel(n_jobs=args.workers, verbose=5)(
        delayed(parcel_features)(s, voxels, rows) for s in subjects))       # (subjects, parcels, 6)
    np.savez_compressed(out / 'strain.npz', subjects=subjects, features=features)

    reps = {'mean_sd': reference_features(subjects, covariates, healthy)['mean_sd']}
    reps['strain'] = pca(normative(features, covariates, healthy), healthy)
    reps['mean_sd_plus_strain'] = np.hstack([reps['mean_sd'], reps['strain']])
    evaluate(reps, subjects, labels, covariates, out, [('mean_sd_plus_strain', 'mean_sd'), ('strain', 'mean_sd')])
    report = json.loads((out / 'report.json').read_text())
    report.pop('positive_claim')                                     # the gae rule, not this test's
    primary = report['paired_auc']['mean_sd_plus_strain_vs_mean_sd']
    report['claim_B1'] = primary['mean_diff'] > 0 and primary['p'] < 0.05
    (out / 'report.json').write_text(json.dumps(report, indent=2, default=float))
    print('AUC', {k: v['auc_macro'] for k, v in report['mean'].items()})
    print(json.dumps(report['paired_auc'], indent=1), '\nclaim_B1', report['claim_B1'])


if __name__ == '__main__':
    main()
