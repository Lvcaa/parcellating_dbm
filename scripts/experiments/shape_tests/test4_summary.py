"""Test 4 readouts: per registration variant, sanity + smoothness + within-parcel shape on the pilot subjects.

Usage:  .venv/bin/python scripts/experiments/shape_tests/test4_summary.py
"""

import json
import sys
from pathlib import Path

import nibabel as nib
import numpy as np

from shape_stats import NAMES, parcel_shape
from test2_smoothness import neighbour_pairs
from test4_compare import parcel_log_jacobian

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / 'scripts/experiments/centered_checks'))
from subject_data import kept_voxels, load_values  # noqa: E402

BASE = ROOT / 'outputs/experiments/shape_tests/test4'
VARIANTS = ['original', 'quick_brain', 'antspy_syn', 'full_brain', 'full_brain_lowreg']
TEMPLATE = '/usr/local/fsl/data/standard/MNI152_T1_1mm_brain.nii.gz'
MASK = '/usr/local/fsl/data/standard/MNI152_T1_1mm_brain_mask.nii.gz'
ORIGINAL = Path('/home/lucagalli/Data/our-data/subjects-reg')       # read only


def pilot_subjects():
    groups = json.loads((ROOT / 'data/clinical_groups.json').read_text())['groups']
    return groups['demented'][:8] + groups['cdr0_stable'][:8]


def fwhm(fields, voxels, shape):
    u = fields - fields.mean(0)
    u /= u.std(0) + 1e-12
    lam = [((u[:, a] - u[:, b]) ** 2).mean() for a, b in neighbour_pairs(voxels, shape)]
    return np.sqrt(4 * np.log(2) / np.array(lam))


def main():
    voxels, rows, shape = kept_voxels()
    offsets = np.r_[0, np.cumsum(np.bincount(rows))]
    T = np.asarray(nib.load(TEMPLATE).dataobj, float).ravel()
    B = np.asarray(nib.load(MASK).dataobj).ravel() > 0
    report = {}
    for v in VARIANTS:
        fields, corr = [], []
        for s in pilot_subjects():
            if v == 'original':
                fields.append(load_values(s)[0])
                warped = ORIGINAL / s / 'Reg_/_SyN_warped.nii.gz'
            else:
                fields.append(parcel_log_jacobian(BASE / v / s / '_SyN1Warp.nii.gz'))
                warped = BASE / v / s / '_SyNWarped.nii.gz'
            w = np.asarray(nib.load(warped).dataobj, float).ravel()
            corr.append(np.corrcoef(w[B], T[B])[0, 1])
        F = np.array(fields)
        finite = np.isfinite(F)
        F = np.where(finite, F, 0)
        S = np.array([parcel_shape(f, offsets) for f in F])            # (subjects, 6, parcels)
        f3 = fwhm(F, voxels, shape)
        sizes = np.diff(offsets)
        report[v] = {'warped_template_r': round(float(np.median(corr)), 3),
                     'nonfinite_logjac_share': float(1 - finite.mean()),
                     'fwhm_mm_geomean': round(float(np.prod(f3) ** (1 / 3)), 2),
                     'median_resels_per_parcel': round(float(np.median(sizes) / np.prod(f3)), 2),
                     'median_within_parcel_sd': round(float(np.median(S[:, NAMES.index('sd')])), 4),
                     'median_abs_skew': round(float(np.median(np.abs(S[:, NAMES.index('skew')]))), 3),
                     'median_kurt': round(float(np.median(S[:, NAMES.index('kurt')])), 3),
                     'share_bc_gt_0.555': round(float((S[:, NAMES.index('bc')] > 0.555).mean()), 3)}
        print(v, report[v], flush=True)
    (BASE / 'summary.json').write_text(json.dumps(report, indent=1))


if __name__ == '__main__':
    main()
