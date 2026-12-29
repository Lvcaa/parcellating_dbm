"""Test 4b readouts: SyN smoothing dose-response (design: docs/experiments/TEMP_shape_tests_decisions.md).

Usage:  .venv/bin/python scripts/experiments/shape_tests/test4b_summary.py
"""

import json
import sys
from pathlib import Path

import nibabel as nib
import numpy as np

from shape_stats import NAMES, parcel_shape
from test4_compare import parcel_log_jacobian
from test4_summary import fwhm

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / 'scripts/experiments/centered_checks'))
from subject_data import kept_voxels, load_values  # noqa: E402

BASE = ROOT / 'outputs/experiments/shape_tests/test4b'
VARIANTS = ['original', 'su0.5_st0', 'su3_st0', 'su6_st0']
TEMPLATE = '/home/lucagalli/Data/our-data/MNI152_T1_1mm.nii.gz'
MASK = '/usr/local/fsl/data/standard/MNI152_T1_1mm_brain_mask.nii.gz'
ORIGINAL = Path('/home/lucagalli/Data/our-data/subjects-reg')       # read only


def skew_agreement(skew):
    """Mean pairwise correlation between subjects of their parcel-skew vectors."""
    r = np.corrcoef(skew)
    return float(r[np.triu_indices(len(r), 1)].mean())


def main():
    subjects = (BASE / 'subjects.txt').read_text().split()
    voxels, rows, shape = kept_voxels()
    offsets = np.r_[0, np.cumsum(np.bincount(rows))]
    T = np.asarray(nib.load(TEMPLATE).dataobj, float).ravel()
    B = np.asarray(nib.load(MASK).dataobj).ravel() > 0
    report = {}
    for v in VARIANTS:
        fields, corr = [], []
        for s in subjects:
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
        skew = S[:, NAMES.index('skew')]
        report[v] = {'warped_template_r': round(float(np.median(corr)), 3),
                     'folding_share': float(1 - finite.mean()),
                     'logjac_sd': round(float(F.std()), 4),
                     'fwhm_mm': round(float(np.prod(f3) ** (1 / 3)), 2),
                     'resels_per_parcel': round(float(np.median(np.diff(offsets)) / np.prod(f3)), 2),
                     'within_parcel_sd': round(float(np.median(S[:, NAMES.index('sd')])), 4),
                     'abs_skew': round(float(np.median(np.abs(skew))), 3),
                     'kurt': round(float(np.median(S[:, NAMES.index('kurt')])), 3),
                     'bc_gt_0.555': round(float((S[:, NAMES.index('bc')] > 0.555).mean()), 3),
                     'skew_agreement_r': round(skew_agreement(skew), 3)}
        print(v, report[v], flush=True)
    (BASE / 'summary.json').write_text(json.dumps(report, indent=1))


if __name__ == '__main__':
    main()
