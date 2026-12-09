"""Do NBS edges (healthy > patients) connect voxel-wise "on" and "off" parcels?

A parcel is on if Voxelwise_lt > cut (read from parcels.csv of compare_nbs_tfce.py).
Each edge of the significant dir -1 component(s) gets a type from its two ends:
    on_on, on_off (mixed), off_off
Edges have no direction: in the edge list parcel 1 is always the end with the larger
Voxelwise_lt, so in an on_off edge parcel 1 is the "on" one.
Chance: shuffle the on/off labels across parcels, keeping the edges fixed.

Usage:
    python3 scripts/analysis/edges_vs_voxelwise.py
    python3 scripts/analysis/edges_vs_voxelwise.py \\
        --results-dir outputs/nbs/results/clinical_groups/sim_500_centered
"""

import argparse
from pathlib import Path

import h5py
import numpy as np
import pandas as pd

from compare_nbs_tfce import NBS, PROJECT_ROOT, load_components
from voxel_maps import SOURCES, comparisons

CUTS = [0.0, 0.5]
T_MIN = [3.1, 4.0, 5.0]
TYPES = ['off_off', 'on_off', 'on_on']   # position = number of "on" ends


def load_edges(path):
    """Both ends and the t-value of every edge in the significant component(s)."""
    ends = [matrix.nonzero() for _, matrix in load_components(path)]
    i = np.concatenate([e[0] for e in ends])
    j = np.concatenate([e[1] for e in ends])
    with h5py.File(path, 'r') as file:
        t = file['result/NBS/test_stat'][:][i, j]
    assert (t > T_MIN[0]).all(), 't-values do not match the component edges'
    return i, j, t


def type_shares(on, i, j):
    """Share of edges of each type, in TYPES order."""
    return np.bincount(on[i].astype(int) + on[j], minlength=3) / len(i)


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--results-dir', type=Path, default=NBS / 'sim_500')
    parser.add_argument('--voxelwise', choices=SOURCES, default='ours')
    parser.add_argument('--contrast', default='demented_vs_cdr0_stable', help='NBS comparison name')
    parser.add_argument('--permutations', type=int, default=1000)
    args = parser.parse_args()
    assert args.contrast in comparisons(args.voxelwise), f'no {args.voxelwise} voxel-wise map for {args.contrast}'
    version = f'{args.results_dir.name}/{args.voxelwise}'
    output = PROJECT_ROOT / 'outputs/analysis/edges_vs_voxelwise' / version
    output.mkdir(parents=True, exist_ok=True)

    parcels = pd.read_csv(PROJECT_ROOT / 'outputs/analysis/nbs_vs_tfce' / version / 'parcels.csv')
    parcels = parcels[parcels.contrast == args.contrast].reset_index(drop=True)  # NBS row order
    volume = parcels['Voxelwise_lt'].values

    path = args.results_dir / f'{args.contrast}_dir-1_t3.1_500perms.mat'
    if not list(load_components(path)):
        print(f'{args.contrast}: no significant NBS dir -1 component, nothing to do')
        return
    i, j, t = load_edges(path)
    swap = volume[j] > volume[i]                     # parcel 1 = more volume loss
    i, j = np.where(swap, j, i), np.where(swap, i, j)

    edges = pd.DataFrame({
        'label_1': parcels.atlas_label.values[i], 'region_1': parcels.region.values[i],
        'label_2': parcels.atlas_label.values[j], 'region_2': parcels.region.values[j],
        't': t, 'lt_1': volume[i], 'lt_2': volume[j],
        'gt_2': parcels['Voxelwise_gt'].values[j],   # is the other end a volume increase?
    })
    rng = np.random.default_rng(1)
    summary = []
    for cut in CUTS:
        on = volume > cut
        edges[f'type_cut{cut:g}'] = np.array(TYPES)[on[i].astype(int) + on[j]]
        shuffled = [rng.permutation(on) for _ in range(args.permutations)]
        for t_min in T_MIN:
            keep = t > t_min
            if not keep.any():
                continue
            observed = type_shares(on, i[keep], j[keep])
            chance = np.array([type_shares(s, i[keep], j[keep]) for s in shuffled])
            low, high = np.percentile(chance, [2.5, 97.5], axis=0)
            for k, name in enumerate(TYPES):
                summary.append({'cut': cut, 't_min': t_min, 'edges': keep.sum(),
                                'parcels_on': on.sum(), 'type': name,
                                'observed': observed[k], 'chance': chance[:, k].mean(),
                                'chance_low': low[k], 'chance_high': high[k]})

    summary = pd.DataFrame(summary)
    summary.to_csv(output / f'summary_{args.contrast}.csv', index=False)
    edges.to_csv(output / f'edges_{args.contrast}.csv', index=False)
    print(summary.round(3).to_string(index=False))
    print(f'wrote {output}')


if __name__ == '__main__':
    main()
