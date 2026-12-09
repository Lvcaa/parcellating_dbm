"""Validate the voxel-wise inputs against the CSV, the groups file and the warps.

A. Cohort: every subject is in the CSV, not excluded, has a warp, belongs to the right group.
B. Design: every row is rebuilt from the CSV (age, sex, education, scanner) and must match.
C. 4D: volume k is exactly the compact log-Jacobian of subject k.
D. Provenance: a few log-Jacobians recomputed from scratch from their warp must match.
E. Sanity: finite values, no empty volumes, no duplicate volumes (would mean a mix-up).

Usage: python validate_inputs.py
"""
import hashlib
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import nibabel as nib
import numpy as np
import pandas as pd

R = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(R / 'scripts/graph_building'))
from prepare_nbs_inputs import SCANNER_COLUMNS, scanner_group  # noqa: E402

V = R / 'outputs/voxelwise'
WARPS = Path.home() / 'Data/our-data/subjects-reg'
COMPARISONS = ['demented_vs_cdr0_stable', 'mci_vs_cdr0_stable', 'progressor_vs_cdr0_stable',
               'demented_vs_mci', 'demented_vs_progressor']
BOX = (18, 144, 19, 181, 5, 148)

table = pd.read_csv(R / 'data/database_finale_verified.csv').set_index('subject_id')
raw_scans = pd.read_csv(R / 'data/scan_match.csv').set_index('sub').paths
groups = json.loads((R / 'data/clinical_groups.json').read_text())['groups']
mask = np.asarray(nib.load(V / 'mask.nii.gz').dataobj) > 0
failures = []


def check(ok, message):
    if not ok:
        failures.append(message)
        print('  FAIL', message)


def expected_design(subjects, first_group):
    t = table.loc[subjects]
    scanners = np.array([scanner_group(raw_scans[s].split('|')[0]) for s in subjects])
    columns = {'intercept': np.ones(len(t)), 'unhealthy': np.isin(subjects, groups[first_group]),
               **{f'scanner_{n}': scanners == n for n in SCANNER_COLUMNS},
               'age': t['age at visit'], 'male': t.GENDER == 'Male', 'education': t.EDUC}
    return {name: np.asarray(values, float) for name, values in columns.items()}


volume_hash = {}
for cmp in COMPARISONS:
    first, second = cmp.split('_vs_')
    out = V / cmp
    subjects = (out / f'{cmp}_subjects.txt').read_text().split()
    header = (out / f'{cmp}_design.txt').read_text().splitlines()[0].lstrip('# ').split()
    design = np.loadtxt(out / 'design.txt')
    print(f'{cmp}: {len(subjects)} subjects, columns {header}')

    # A. cohort
    check(len(set(subjects)) == len(subjects), f'{cmp}: duplicate subjects')
    check(set(subjects) <= set(table.index), f'{cmp}: subjects missing from CSV')
    t = table.loc[subjects]
    check(t.excluded.isna().all(), f'{cmp}: excluded subjects present {list(t.index[t.excluded.notna()])}')
    check(t.has_warp.astype(bool).all(), f'{cmp}: subjects without warp')
    check(set(subjects) == set(groups[first]) | set(groups[second]), f'{cmp}: not exactly the two groups')
    check(not set(groups[first]) & set(groups[second]), f'{cmp}: groups overlap')

    # B. design rebuilt from CSV
    rebuilt = expected_design(subjects, first)
    for j, name in enumerate(header):
        check(np.allclose(design[:, j], rebuilt[name]), f'{cmp}: column {name} differs from CSV')
    vest = [l for l in (out / 'design.mat').read_text().splitlines() if l and not l.startswith('/')]
    check(np.allclose(np.loadtxt(vest), design), f'{cmp}: design.mat differs from design.txt')

    # C + E. 4D volumes vs per-subject compact files
    image = nib.load(out / 'logjac4d_f32.nii.gz')
    check(image.shape == (BOX[1], BOX[3], BOX[5], len(subjects)), f'{cmp}: 4D shape {image.shape}')
    check(image.get_data_dtype() == np.float32, f'{cmp}: 4D dtype {image.get_data_dtype()}')
    data = np.asarray(image.dataobj)
    for k, s in enumerate(subjects):
        volume = data[..., k]
        single = np.asarray(nib.load(V / 'logjac_compact' / f'{s}.nii.gz').dataobj)
        check(np.array_equal(volume, single), f'{cmp}: volume {k} is not {s}')
        inside = volume[mask]
        check(np.isfinite(inside).all() and np.count_nonzero(inside) > 0.99 * inside.size,
              f'{cmp}: {s} has non-finite or zero values in the mask')
        check(not volume[~mask].any(), f'{cmp}: {s} has values outside the mask')
        volume_hash.setdefault(hashlib.md5(volume.tobytes()).hexdigest(), set()).add(s)
    del data
    print('  done')

dups = [v for v in volume_hash.values() if len(v) > 1]
check(not dups, f'different subjects with identical volumes: {dups}')

# D. provenance: recompute a few log-Jacobians from scratch
rng = np.random.default_rng(0)
all_subjects = sorted({s for v in volume_hash.values() for s in v})
for s in rng.choice(all_subjects, 5, replace=False):
    with tempfile.TemporaryDirectory() as tmp:
        subprocess.run(['CreateJacobianDeterminantImage', '3', str(WARPS / s / 'Reg_/_SyN1Warp.nii.gz'),
                        f'{tmp}/lj.nii.gz', '1', '0'], check=True, capture_output=True)
        fresh = np.asarray(nib.load(f'{tmp}/lj.nii.gz').dataobj)
    x0, xs, y0, ys, z0, zs = BOX
    fresh = fresh[x0:x0 + xs, y0:y0 + ys, z0:z0 + zs].astype(np.float32) * mask
    stored = np.asarray(nib.load(V / 'logjac_compact' / f'{s}.nii.gz').dataobj)
    check(np.array_equal(fresh, stored), f'{s}: stored log-Jacobian differs from its warp')
    print(f'provenance {s}: recomputed from warp, identical = {np.array_equal(fresh, stored)}')

print(f'\n{len(all_subjects)} unique subjects across {len(COMPARISONS)} comparisons')
print('ALL CHECKS PASSED' if not failures else f'{len(failures)} FAILURES')
