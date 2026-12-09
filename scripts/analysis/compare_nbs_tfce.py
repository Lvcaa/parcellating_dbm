"""Parcel-level comparison of NBS (our edges) with voxel-wise TFCE (ours or Dimitri's, --voxelwise).

Per parcel:
    NBS       = edges in the significant NBS component(s) / possible edges   (both directions summed)
    Voxelwise = significant voxels / voxels inside the t-map mask            (lt or gt)

NBS_dir+1: similarity higher in the first group of the comparison than in the second; NBS_dir-1: lower.
Voxelwise_lt: first group has less volume than the second; Voxelwise_gt: more.

--dice-score standard (default): "on" parcels by TFCE are Voxelwise > cut (k of them); "on" by NBS
    are the k parcels with the highest NBS.  Dice = 2 |both| / (k + k),  chance = k / N
--dice-score weighted: no cut. NBS and Voxelwise are each rescaled to sum to 1,
    Dice = sum(min(NBS, Voxelwise)),  chance = its mean over all random pairings of parcels

Usage:
    python3 scripts/analysis/compare_nbs_tfce.py
    python3 scripts/analysis/compare_nbs_tfce.py --dice-score weighted \\
        --results-dir outputs/nbs/results/clinical_groups/sim_500_centered
"""

import argparse
import sys
from pathlib import Path

import nibabel as nib
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT / 'scripts/nbs'))
sys.path.insert(0, str(PROJECT_ROOT / 'scripts/voxelwise'))
from component_to_nifti import edges_per_parcel, load_components
from voxel_maps import SOURCES, comparisons, maps

NBS = PROJECT_ROOT / 'outputs/nbs/results/clinical_groups'
CUTS = [0.0, 0.5]   # standard Dice: a parcel is TFCE-on if Voxelwise > cut


def nbs_degree(path, n_parcels):
    """Edges of each parcel, summed over the significant components of one run."""
    degree = np.zeros(n_parcels)
    for _, matrix in load_components(path):
        degree += edges_per_parcel(matrix)
    return degree


def voxel_share(voxels, mask, rows, n_parcels):
    """Per parcel: share of its voxels inside mask where `voxels` is True."""
    inside = (rows >= 0) & mask
    return (np.bincount(rows[inside], voxels[inside], n_parcels)
            / np.bincount(rows[inside], minlength=n_parcels))


def standard_dice(a, b, cut):
    tfce_on = b > cut
    k = tfce_on.sum()
    order = np.argsort(-a, kind='stable')      # ties at k: atlas order
    nbs_on = np.zeros(len(a), dtype=bool)
    nbs_on[order[:k]] = a[order[:k]] > 0       # never switch on a parcel with no edge
    return {'cut': cut, 'k': k, 'dice': 2 * (nbs_on & tfce_on).sum() / (k + nbs_on.sum()),
            'chance': k / len(a), 'tied_at_k': (a == a[order[k - 1]]).sum()}


def weighted_dice(a, b):
    a, b = a / a.sum(), b / b.sum()
    return {'dice': np.minimum(a, b).sum(),
            'chance': np.minimum.outer(a, b).sum() / len(a)}


def overlap_stats(a, b):
    """On = above zero. Counts, then Spearman on all parcels and on the overlap only."""
    x, y = a > 0, b > 0
    both = x & y
    return {'both': both.sum(), 'nbs_only': (x & ~y).sum(), 'tfce_only': (~x & y).sum(),
            'neither': (~x & ~y).sum(),
            'rho_all': spearmanr(a, b).statistic,
            'rho_overlap': spearmanr(a[both], b[both]).statistic}


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--results-dir', type=Path, default=NBS / 'sim_500')
    parser.add_argument('--voxelwise', choices=SOURCES, default='ours',
                        help='ours = matched cohort (5 comparisons); dimitri = his run (3)')
    parser.add_argument('--output-dir', type=Path,
                        help='Default: outputs/analysis/nbs_vs_tfce/<results dir name>/<voxelwise>')
    parser.add_argument('--dice-score', choices=['standard', 'weighted'], default='standard')
    parser.add_argument('--corrp-threshold', type=float, default=0.95)
    args = parser.parse_args()
    output = (args.output_dir or
              PROJECT_ROOT / 'outputs/analysis/nbs_vs_tfce' / args.results_dir.name / args.voxelwise)
    output.mkdir(parents=True, exist_ok=True)

    atlas = np.asarray(nib.load(PROJECT_ROOT / 'atlas_FSL.nii.gz').dataobj).astype(int)
    parcels = pd.read_csv(NBS / 'sim_500/parcel_regions_degree.csv')[['atlas_label', 'side', 'region']]
    n = len(parcels)
    row_of_label = np.full(atlas.max() + 1, -1)       # -1: background or dropped parcel
    row_of_label[parcels.atlas_label] = np.arange(n)
    rows = row_of_label[atlas]

    tables, summary = [], []
    for comparison in comparisons(args.voxelwise):
        table = parcels.assign(contrast=comparison)
        voxel = maps(args.voxelwise, comparison)

        for direction in ['+1', '-1']:
            path = args.results_dir / f'{comparison}_dir{direction}_t3.1_500perms.mat'
            table[f'NBS_dir{direction}'] = nbs_degree(path, n) / (n - 1)
        table['NBS'] = table['NBS_dir+1'] + table['NBS_dir-1']

        t = np.asarray(nib.load(voxel['tstat_less']).dataobj)
        mask = t != 0
        significant = {}
        for side, key in [('lt', 'corrp_less'), ('gt', 'corrp_more')]:
            significant[side] = np.asarray(nib.load(voxel[key]).dataobj) > args.corrp_threshold
            table[f'Voxelwise_{side}'] = voxel_share(significant[side], mask, rows, n)
        table['Voxelwise'] = voxel_share(significant['lt'] | significant['gt'], mask, rows, n)
        table['coverage'] = voxel_share(mask, rows >= 0, rows, n)
        tables.append(table)

        a, b = table['NBS'].values, table['Voxelwise'].values
        if args.dice_score == 'standard':
            scores = [standard_dice(a, b, cut) for cut in CUTS]
        else:
            scores = [weighted_dice(a, b)]
        summary += [{'contrast': comparison, **score, **overlap_stats(a, b)} for score in scores]

    pd.concat(tables).to_csv(output / 'parcels.csv', index=False)
    summary = pd.DataFrame(summary)
    summary.to_csv(output / f'summary_{args.dice_score}.csv', index=False)
    print(summary.round(3).to_string(index=False))
    print(f'wrote {output}')


if __name__ == '__main__':
    main()
