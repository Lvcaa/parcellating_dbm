"""Step 3: stack the similarity matrices and write the matching design matrix.

Both come from ONE subject list, so slice k of the stack is row k of the design.
Subjects: every step 2 matrix whose CSV row is not excluded and has no missing
covariate. Matrices are written one at a time, so RAM use stays small.

Outputs in <output-dir>:
    similarities.mat   similarity_matrices, parcels x parcels x subjects (v7.3)
    design_matrix.txt  one row per subject
    subjects.txt, parcel_order.txt, info.json

Usage:
    python3 scripts/graph_building/prepare_nbs_inputs.py
    python3 scripts/graph_building/prepare_nbs_inputs.py \
        --similarity-dir outputs/wasserstein_similarities/sim_500_centered
"""

import argparse
import json
from pathlib import Path

import h5py
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
RAW_SCANS = Path('/nilab-nexus/datasets/OASIS/data/parkinson_model/Parkinson_Population_Model/OASIS_3_T1w')

# TrioTim (the largest group) is the reference, so it has no column of its own.
# The two 1.5T models are too small to model separately and share one column.
SCANNER_GROUP = {'TrioTim': 'TrioTim', 'Biograph_mMR': 'Biograph', 'MAGNETOM_Vida': 'Vida',
                 'Sonata': '1.5T', 'Avanto': '1.5T'}
SCANNER_COLUMNS = ['Biograph', 'Vida', '1.5T']
COLUMNS = ['intercept', 'unhealthy', *[f'scanner_{name}' for name in SCANNER_COLUMNS],
           'age', 'male', 'education']


def scanner_group(raw_scan):
    """Read the scanner model from the JSON stored next to the raw T1w."""
    scan = RAW_SCANS / raw_scan
    sidecar = scan.parent.parent / 'BIDS' / scan.name.replace('.nii.gz', '.json')
    return SCANNER_GROUP[json.loads(sidecar.read_text())['ManufacturersModelName']]


def select_subjects(csv_path, similarity_dir):
    table = pd.read_csv(csv_path).set_index('subject_id')
    available = sorted(path.parent.name for path in similarity_dir.glob('sub-*/sub-????.npz'))
    table = table.loc[available]
    usable = table.excluded.isna() & table[['HStatus', 'age at visit', 'GENDER', 'EDUC']].notna().all(axis=1)
    print(f'{len(available)} matrices, {usable.sum()} subjects used; left out: {list(table.index[~usable])}')
    return table[usable]


def design_matrix(table, scan_match_path):
    raw_scans = pd.read_csv(scan_match_path).set_index('sub').paths
    scanners = np.array([scanner_group(raw_scans[subject].split('|')[0]) for subject in table.index])
    return np.column_stack([
        np.ones(len(table)),
        table.HStatus == 'Unhealthy',
        *[scanners == name for name in SCANNER_COLUMNS],
        table['age at visit'],
        table.GENDER == 'Male',
        table.EDUC,
    ]).astype(float)


def write_stack(path, subjects, similarity_dir):
    """Write a MATLAB v7.3 file (an HDF5 file with a MATLAB header) slice by slice."""
    with np.load(similarity_dir / subjects[0] / f'{subjects[0]}.npz') as first:
        parcel_ids = first['parcel_ids']
    size = len(parcel_ids)

    with h5py.File(path, 'w', userblock_size=512) as file:
        # HDF5 lists dimensions in the reverse order of MATLAB.
        stack = file.create_dataset('similarity_matrices', (len(subjects), size, size), 'float32')
        stack.attrs['MATLAB_class'] = np.bytes_('single')
        for index, subject in enumerate(subjects):
            with np.load(similarity_dir / subject / f'{subject}.npz') as data:
                if not np.array_equal(data['parcel_ids'], parcel_ids):
                    raise ValueError(f'{subject}: parcel order differs')
                stack[index] = data['similarity']
            print(f'[{index + 1}/{len(subjects)}] {subject}', flush=True)

    with path.open('r+b') as file:
        file.write(b'MATLAB 7.3 MAT-file'.ljust(116) + bytes(8) + b'\x00\x02IM')
    return parcel_ids


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--similarity-dir', type=Path,
                        default=PROJECT_ROOT / 'outputs/wasserstein_similarities/sim_500')
    parser.add_argument('--csv', type=Path, default=PROJECT_ROOT / 'data/database_finale_verified.csv')
    parser.add_argument('--scan-match', type=Path, default=PROJECT_ROOT / 'data/scan_match.csv')
    parser.add_argument('--output-dir', type=Path,
                        help='Default: outputs/nbs/<name of the similarity folder>.')
    parser.add_argument('--limit', type=int, help='Only the first N subjects (for testing).')
    args = parser.parse_args()
    # Named after the input, so different similarity versions never overwrite each other.
    args.output_dir = args.output_dir or PROJECT_ROOT / 'outputs/nbs' / args.similarity_dir.resolve().name

    table = select_subjects(args.csv, args.similarity_dir).iloc[:args.limit]
    # The design is built first: it fails fast, before the long stacking.
    design = design_matrix(table, args.scan_match)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    # Rename at the end, so an interrupted run never looks finished.
    partial = args.output_dir / 'similarities.partial.mat'
    parcel_ids = write_stack(partial, list(table.index), args.similarity_dir)
    partial.replace(args.output_dir / 'similarities.mat')

    np.savetxt(args.output_dir / 'design_matrix.txt', design, fmt='%.10g')
    (args.output_dir / 'subjects.txt').write_text('\n'.join(table.index) + '\n')
    (args.output_dir / 'parcel_order.txt').write_text(''.join(f'{i}\n' for i in parcel_ids))
    contrast = [0] * len(COLUMNS)
    contrast[1] = 1
    (args.output_dir / 'info.json').write_text(json.dumps({
        'columns': COLUMNS,
        'column_sums': dict(zip(COLUMNS[1:5], design[:, 1:5].sum(axis=0).tolist())),
        'contrast_unhealthy_greater': contrast,
        'contrast_healthy_greater': [-value for value in contrast],
        'subjects': len(table),
        'parcels': len(parcel_ids),
        'parameters': {name: str(value) for name, value in vars(args).items()},
    }, indent=2) + '\n')
    print(f'Saved {args.output_dir}')


if __name__ == '__main__':
    main()
