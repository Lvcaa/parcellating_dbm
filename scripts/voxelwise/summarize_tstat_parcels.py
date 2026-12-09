"""Cohen's d of voxel-wise t-maps (ours or Dimitri's, --voxelwise), averaged within each atlas parcel.

For each comparison <group>_vs_<reference>, the "less volume" t-map has positive t = <group>
has less volume. That is already reference - group, the same direction as the NBS summary
(column <reference>_vs_<group>; d > 0 = reference has MORE volume, i.e. atrophy in the group):

    voxel d  = t * sqrt(1/n_group + 1/n_reference)    approximate, ignores the covariates
    parcel d = mean voxel d over the parcel's voxels

Group sizes are those of the voxel-wise run used (voxel_maps.group_sizes).
Rows follow parcel_order.txt, so they line up with the NBS matrices.

Usage:
    python3 scripts/voxelwise/summarize_tstat_parcels.py                       # ours
    python3 scripts/voxelwise/summarize_tstat_parcels.py --voxelwise dimitri
"""

import argparse
from pathlib import Path

import nibabel as nib
import numpy as np
import pandas as pd

from voxel_maps import SOURCES, comparisons, group_sizes, maps

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--voxelwise', choices=SOURCES, default='ours')
    parser.add_argument('--atlas', type=Path, default=PROJECT_ROOT / 'atlas_FSL.nii.gz')
    parser.add_argument('--labels', type=Path,
                        default=PROJECT_ROOT / 'outputs/nbs/results/clinical_groups/sim_500/'
                                               'parcel_regions_degree.csv',
                        help='Per-parcel labels, rows in parcel_order.txt order.')
    parser.add_argument('--output', type=Path, help='Default: outputs/voxelwise/parcel_d_<voxelwise>.csv')
    args = parser.parse_args()
    output = args.output or PROJECT_ROOT / f'outputs/voxelwise/parcel_d_{args.voxelwise}.csv'

    atlas_image = nib.load(args.atlas)
    atlas = np.asarray(atlas_image.dataobj).astype(int)
    parcels = pd.read_csv(args.labels)[['atlas_label', 'side', 'region', 'purity']]

    # Row index of every voxel's parcel; -1 for background and parcels NBS dropped.
    row_of_label = np.full(atlas.max() + 1, -1)
    row_of_label[parcels.atlas_label.values] = np.arange(len(parcels))
    rows = row_of_label[atlas]
    inside = rows >= 0
    voxels_per_parcel = np.bincount(rows[inside], minlength=len(parcels))

    for comparison in comparisons(args.voxelwise):
        group, reference = comparison.split('_vs_')
        n_group, n_reference = group_sizes(args.voxelwise, comparison)
        image = nib.load(maps(args.voxelwise, comparison)['tstat_less'])
        assert np.allclose(image.affine, atlas_image.affine), 'atlas and t-map grids differ'
        t = np.asarray(image.dataobj, dtype=np.float64)
        d = t * np.sqrt(1 / n_group + 1 / n_reference)
        parcels[f'{reference}_vs_{group}'] = np.bincount(rows[inside], d[inside], len(parcels)) / voxels_per_parcel
        print(f'{reference}_vs_{group} (n {n_reference} vs {n_group}): parcel d from {d[inside].size} voxels, '
              f'{(t[inside] == 0).mean():.2%} of them outside the t-map mask')

    parcels.to_csv(output, index=False)
    print(f'wrote {output}')


if __name__ == '__main__':
    main()
