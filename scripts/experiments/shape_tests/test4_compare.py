"""Test 4 helper: log-Jacobian of a warp -> kept parcel voxels (npz order), compared with the stored npz values.

Usage:  .venv/bin/python scripts/experiments/shape_tests/test4_compare.py <warp.nii.gz> <subject>
"""

import subprocess
import sys
import tempfile
from pathlib import Path

import nibabel as nib
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / 'scripts/experiments/centered_checks'))
from subject_data import kept_voxels, load_values  # noqa: E402

_KEPT = None


def parcel_log_jacobian(warp):
    """Log-Jacobian (CreateJacobianDeterminantImage 3 warp out 1 0) at the kept voxels, in npz order."""
    global _KEPT
    if _KEPT is None:
        _KEPT = kept_voxels()
    voxels = _KEPT[0]
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp) / 'logjac.nii.gz'
        subprocess.run(['CreateJacobianDeterminantImage', '3', str(warp), str(out), '1', '0'],
                       check=True, capture_output=True)
        return np.asarray(nib.load(out).dataobj, dtype=np.float32).ravel()[voxels]


if __name__ == '__main__':
    new = parcel_log_jacobian(sys.argv[1])
    old = load_values(sys.argv[2])[0]
    print(f'r = {np.corrcoef(new, old)[0, 1]:.4f}  sd new/old = {new.std() / old.std():.3f}  '
          f'max |diff| = {np.abs(new - old).max():.4f}')
