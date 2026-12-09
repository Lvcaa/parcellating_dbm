"""Voxel-level Dice between thresholded NBS degree maps and significant voxel-wise voxels (ours or Dimitri's, --voxelwise).

Every voxel gets the degree of its parcel (dir -1, healthy > patients).  For each degree
value d:  NBS map = voxels with degree >= d,  voxel-wise map = less-volume voxels with corrp > 0.95.
Domain: voxels in kept atlas parcels where the t-map is non-zero.
chance = expected Dice of a random voxel set of the same size.

Writes curve.csv (every threshold) and summary.csv (top fractions, max Dice, and the
threshold whose map is closest in size to the voxel-wise map).

Usage:
    python3 scripts/analysis/voxel_dice_thresholds.py
    python3 scripts/analysis/voxel_dice_thresholds.py \\
        --results-dir outputs/nbs/results/clinical_groups/sim_500_centered
"""

import argparse
from pathlib import Path

import nibabel as nib
import numpy as np
import pandas as pd

from compare_nbs_tfce import NBS, PROJECT_ROOT, nbs_degree
from voxel_maps import SOURCES, comparisons, maps

FRACTIONS = [1.0, 0.75, 0.5, 0.3, 0.2, 0.1, 0.05, 0.02, 0.01]


def load(path):
    return np.asarray(nib.load(path).dataobj)


def dice_curve(degree, significant):
    """One row per distinct degree value d > 0, from the highest d to the lowest."""
    values, index = np.unique(degree, return_inverse=True)
    n = np.cumsum(np.bincount(index)[::-1])                      # voxels with degree >= d
    both = np.cumsum(np.bincount(index, significant)[::-1])
    total, positives = len(degree), significant.sum()
    curve = pd.DataFrame({'degree_min': values[::-1], 'fraction': n / total,
                          'dice': 2 * both / (n + positives),
                          'chance': 2 * n * positives / total / (n + positives),
                          'precision': both / n, 'recall': both / positives})
    return curve[curve.degree_min > 0]


def pick_rows(curve, significant_fraction):
    """The rows worth reading: top fractions, best Dice, same size as the voxel-wise map."""
    rows = {f'top {f:.0%}': min(np.searchsorted(curve.fraction, f), len(curve) - 1)
            for f in FRACTIONS}
    rows['max dice'] = curve.dice.values.argmax()
    rows['volume matched'] = np.abs(curve.fraction - significant_fraction).values.argmin()
    return curve.iloc[list(rows.values())].assign(rule=list(rows))


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--results-dir', type=Path, default=NBS / 'sim_500')
    parser.add_argument('--voxelwise', choices=SOURCES, default='ours')
    args = parser.parse_args()
    output = PROJECT_ROOT / 'outputs/analysis/voxel_dice' / args.results_dir.name / args.voxelwise
    output.mkdir(parents=True, exist_ok=True)

    atlas = load(PROJECT_ROOT / 'atlas_FSL.nii.gz').astype(int)
    labels = np.loadtxt(PROJECT_ROOT / 'outputs/nbs/sim_500/parcel_order.txt', dtype=int)
    in_parcels = np.isin(atlas, labels)

    curves, summary = [], []
    for comparison in comparisons(args.voxelwise):
        voxel = maps(args.voxelwise, comparison)
        value_of_label = np.zeros(atlas.max() + 1)
        value_of_label[labels] = nbs_degree(
            args.results_dir / f'{comparison}_dir-1_t3.1_500perms.mat', len(labels))

        if not value_of_label.any():
            print(f'{comparison}: no significant NBS dir -1 component, skipped')
            continue
        domain = in_parcels & (load(voxel['tstat_less']) != 0)
        corrp = load(voxel['corrp_less'])
        significant = corrp[domain] > 0.95

        curve = dice_curve(value_of_label[atlas[domain]], significant)
        curves.append(curve.assign(contrast=comparison))
        summary.append(pick_rows(curve, significant.mean()).assign(contrast=comparison))

    pd.concat(curves).to_csv(output / 'curve.csv', index=False)
    summary = pd.concat(summary)
    summary = summary[['contrast', 'rule', 'degree_min', 'fraction', 'dice', 'chance',
                       'precision', 'recall']]
    summary.to_csv(output / 'summary.csv', index=False)
    print(summary.round(3).to_string(index=False))
    print(f'wrote {output}')


if __name__ == '__main__':
    main()
