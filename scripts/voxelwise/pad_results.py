"""Pad cropped randomise outputs back to the full atlas grid (182 x 218 x 182).

The inputs were cropped with fslroi 18 144 19 181 5 148. Each map is checked to sit
exactly at that offset (from its header) and to have no values outside the atlas mask.

Usage:
    python scripts/voxelwise/pad_results.py outputs/voxelwise/irbio_run/results \
        outputs/voxelwise/irbio_run/results_full
"""
import sys
from pathlib import Path

import nibabel as nib
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OFFSET = (18, 19, 5)


def main(in_dir, out_dir):
    atlas = nib.load(ROOT / 'atlas_FSL.nii.gz')
    mask = np.asarray(atlas.dataobj) > 0
    out_dir.mkdir(parents=True, exist_ok=True)
    for path in sorted(in_dir.glob('*.nii.gz')):
        image = nib.load(path)
        assert np.allclose(image.affine[:3, 3], (atlas.affine @ [*OFFSET, 1])[:3]), f'{path}: wrong offset'
        data = np.asarray(image.dataobj, dtype=np.float32)
        full = np.zeros(atlas.shape, np.float32)
        x, y, z = OFFSET
        full[x:x + data.shape[0], y:y + data.shape[1], z:z + data.shape[2]] = data
        assert not full[~mask].any(), f'{path}: values outside the atlas mask'
        padded = nib.Nifti1Image(full, atlas.affine)
        padded.header.set_xyzt_units('mm')
        nib.save(padded, out_dir / path.name)
        print(path.name)


if __name__ == '__main__':
    main(Path(sys.argv[1]), Path(sys.argv[2]))
