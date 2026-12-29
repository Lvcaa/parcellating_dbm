"""Hub check of the kNN graphs: how often is each parcel picked as one of another parcel's k neighbours?

With k = 16 a parcel is picked 16 times on average; a hub is picked by hundreds. Reports, per graph file,
the largest in-degree per subject and the parcels that are hubs in most subjects, with their voxel count.

Usage (CPU, about a minute):
    nice -n 19 .venv/bin/python scripts/experiments/gae/hubs.py
    nice -n 19 .venv/bin/python scripts/experiments/gae/hubs.py --graphs-file outputs/experiments/gae/graphs_healthyfit.npz
"""

import argparse
from pathlib import Path

import numpy as np

from data import N_PARCELS, OUTPUT_DIR, ROOT, SIMILARITIES

HUB = 100                                          # in-degree above which a parcel counts as a hub


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--graphs-file', type=Path, default=OUTPUT_DIR / 'graphs.npz')
    args = parser.parse_args()
    saved = np.load(args.graphs_file)
    neighbours, subjects = saved['neighbours'], saved['subjects']
    in_degree = np.array([np.bincount(nb.ravel(), minlength=N_PARCELS) for nb in neighbours])   # (subjects, parcels)

    largest = in_degree.max(1)
    print(f'{args.graphs_file.name}: largest in-degree per subject: median {np.median(largest):.0f}, '
          f'range {largest.min()}-{largest.max()}; hubs (> {HUB}) per subject: '
          f'median {np.median((in_degree > HUB).sum(1)):.0f}')

    parcel_ids = (SIMILARITIES / 'parcel_order.txt').read_text().split()
    offsets = np.load(ROOT / 'outputs/subjects_parcels' / subjects[0] / f'{subjects[0]}.npz')['offsets']
    size = np.diff(offsets)
    share_hub = (in_degree > HUB).mean(0)
    print(f'parcels that are hubs in > 50% of subjects: {(share_hub > .5).sum()}')
    print('top 10 parcels by median in-degree:')
    for p in np.argsort(-np.median(in_degree, 0))[:10]:
        print(f'  parcel {parcel_ids[p]:>6} (row {p:4d}): median in-degree {np.median(in_degree[:, p]):6.0f}, '
              f'hub in {100 * share_hub[p]:3.0f}% of subjects, {size[p]} voxels (median parcel {np.median(size):.0f})')


if __name__ == '__main__':
    main()
