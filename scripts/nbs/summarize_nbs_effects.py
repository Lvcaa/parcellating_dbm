"""Cohen's d of every NBS edge, and its mean per parcel.

Direction: reference minus patient group (healthy/less impaired first), so
d > 0 means the reference group has the HIGHER similarity.

For each NBS run <group>_vs_<reference>, reads the dir+1 result .mat (test_stat: t of
every edge, positive = <group> higher) and the design NBS used (group sizes), then

    edge d   = -t * sqrt(1/n1 + 1/n2)       flipped to reference - group; ignores covariates
    parcel d = mean edge d over the parcel's 1907 edges

Writes to --output-dir, named <reference>_vs_<group>:
    edge_d_<reference>_vs_<group>.npy   float32, parcels x parcels, parcel_order.txt order
    parcel_d.csv                        atlas_label, side, region, purity, one column each

Usage:
    python3 scripts/nbs/summarize_nbs_effects.py
    python3 scripts/nbs/summarize_nbs_effects.py \\
        --results-dir outputs/nbs/results/clinical_groups/sim_500_centered \\
        --output-dir outputs/nbs/effects_centered
"""

import argparse
from pathlib import Path

import h5py
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
RESULTS = PROJECT_ROOT / 'outputs/nbs/results/clinical_groups/sim_500'
COMPARISONS = ['demented_vs_cdr0_stable', 'demented_vs_progressor', 'demented_vs_mci',
               'progressor_vs_cdr0_stable', 'mci_vs_cdr0_stable']   # NBS run names: group_vs_reference


def edge_d(result_path):
    """Edge t-values and group sizes from one NBS result -> edge d matrix."""
    with h5py.File(result_path, 'r') as file:
        t = file['result/NBS/test_stat'][:]
        design = file['result/design'][:]
    design = design if design.shape[0] > design.shape[1] else design.T   # subjects x columns
    n1 = int(design[:, 1].sum())                                          # column 2: 1 = first group
    n2 = len(design) - n1
    print(f'{result_path.name}: n1={n1}, n2={n2}')
    return (-t * np.sqrt(1 / n1 + 1 / n2)).astype(np.float32)   # minus: reference - group


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--results-dir', type=Path, default=RESULTS)
    parser.add_argument('--labels', type=Path, default=RESULTS / 'parcel_regions_degree.csv',
                        help='Per-parcel labels, rows in parcel_order.txt order.')
    parser.add_argument('--output-dir', type=Path, default=PROJECT_ROOT / 'outputs/nbs/effects')
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    parcels = pd.read_csv(args.labels)[['atlas_label', 'side', 'region', 'purity']]
    for run in COMPARISONS:
        group, reference = run.split('_vs_')
        name = f'{reference}_vs_{group}'
        d = edge_d(args.results_dir / f'{run}_dir+1_t3.1_500perms.mat')
        assert d.shape == (len(parcels), len(parcels))
        np.save(args.output_dir / f'edge_d_{name}.npy', d)
        parcels[name] = d.sum(axis=1) / (len(d) - 1)   # diagonal is 0

    parcels.to_csv(args.output_dir / 'parcel_d.csv', index=False)
    print(f'wrote {args.output_dir}')


if __name__ == '__main__':
    main()
