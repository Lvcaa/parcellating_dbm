"""Voxel-wise TFCE maps for each NBS comparison: Dimitri's run or ours (matched cohort).

NBS comparisons are named <group>_vs_<reference>. For each one, maps() gives
    tstat_less   t-map, positive = <group> has LESS volume than <reference>
    corrp_less   1 - FWE p (TFCE) for less volume
    corrp_more   1 - FWE p (TFCE) for more volume
all on the full 182 x 218 x 182 atlas grid.

    dimitri  his run n1000_gm: only group vs healthy, his groups (state at first visit)
    ours     outputs/voxelwise/irbio_run: the exact NBS subjects and design, all 5 comparisons
"""
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
DIMITRI = ROOT / 'outputs/voxel-wise-dimitri'
OURS = ROOT / 'outputs/voxelwise'
SOURCES = ('ours', 'dimitri')

# NBS comparison -> Dimitri's group name, and his group sizes (RESULTS.txt; healthy = 684)
DIMITRI_GROUP = {'demented_vs_cdr0_stable': 'dementia', 'progressor_vs_cdr0_stable': 'converter',
                 'mci_vs_cdr0_stable': 'mci'}
DIMITRI_N = {'dementia': (222, 684), 'converter': (156, 684), 'mci': (37, 684)}
OUR_COMPARISONS = ['demented_vs_cdr0_stable', 'progressor_vs_cdr0_stable', 'mci_vs_cdr0_stable',
                   'demented_vs_progressor', 'demented_vs_mci']


def comparisons(source):
    return list(DIMITRI_GROUP) if source == 'dimitri' else OUR_COMPARISONS


def maps(source, comparison):
    if source == 'dimitri':
        group = DIMITRI_GROUP[comparison]
        return {'tstat_less': DIMITRI / f'tstat/tstat_{group}_lt_healthy.nii.gz',
                'corrp_less': DIMITRI / f'tfce_corrp_gm/tfce_corrp_{group}_lt_healthy.nii.gz',
                'corrp_more': DIMITRI / f'tfce_corrp_gm/tfce_corrp_{group}_gt_healthy.nii.gz'}
    results = OURS / 'irbio_run/results_full'
    # c2 = <group> < <reference> (less volume), c1 = <group> > <reference>
    return {'tstat_less': results / f'{comparison}_c2_tstat2.nii.gz',
            'corrp_less': results / f'{comparison}_c2_tfce_corrp_tstat2.nii.gz',
            'corrp_more': results / f'{comparison}_c1_tfce_corrp_tstat1.nii.gz'}


def group_sizes(source, comparison):
    """(n_group, n_reference) of the voxel-wise run."""
    if source == 'dimitri':
        return DIMITRI_N[DIMITRI_GROUP[comparison]]
    first = np.loadtxt(OURS / comparison / 'design.txt')[:, 1]   # 1 = <group>
    return int(first.sum()), int((first == 0).sum())
