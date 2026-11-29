"""Find which raw OASIS-3 scan each processed T1w came from, by checksum.

The raw tree is only read. Writes one row per subject to data/scan_match.csv.

Usage:
    python scripts/preprocessing/verify_scan_dates.py
    python scripts/preprocessing/verify_scan_dates.py --subjects sub-0001 sub-0002 --output /tmp/check.csv
"""

import argparse
import csv
import hashlib
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
RAW_SCANS = Path('/nilab-nexus/datasets/OASIS/data/parkinson_model/Parkinson_Population_Model/OASIS_3_T1w')
USED_SUBJECTS = Path.home() / 'Data/our-data/subjects'


def sha256(path):
    digest = hashlib.sha256()
    with path.open('rb') as file:
        while block := file.read(1 << 22):
            digest.update(block)
    return digest.hexdigest()


def match_subject(folder):
    """Return the raw scans that are byte-identical to this subject's T1w."""
    used = folder / 'ses-V01/anat' / f'{folder.name}_ses-V01_T1w.nii.gz'
    candidates = RAW_SCANS.glob(f'OAS3{folder.name[4:]}_MR_*/*/NIFTI/*T1w*.nii.gz')
    # Comparing sizes first avoids hashing scans that cannot possibly match.
    same_size = [path for path in candidates if path.stat().st_size == used.stat().st_size]
    if not same_size:
        return []
    wanted = sha256(used)
    return [path for path in same_size if sha256(path) == wanted]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--subjects', nargs='*', help='Subject folder names (default: all).')
    parser.add_argument('--output', type=Path, default=PROJECT_ROOT / 'data/scan_match.csv')
    args = parser.parse_args()
    if args.output.resolve().is_relative_to('/nilab-nexus'):
        raise ValueError('Refusing to write inside /nilab-nexus')

    if args.subjects:
        folders = [USED_SUBJECTS / name for name in args.subjects]
    else:
        folders = sorted(USED_SUBJECTS.glob('sub-*'))

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('w', newline='') as file:
        writer = csv.writer(file)
        writer.writerow(['sub', 'n_matches', 'days', 'paths'])
        for folder in folders:
            matches = match_subject(folder)
            days = sorted({path.parts[-4].split('_')[-1] for path in matches})
            paths = [str(path.relative_to(RAW_SCANS)) for path in matches]
            writer.writerow([folder.name, len(matches), '|'.join(days), '|'.join(paths)])
    print(f'Saved {args.output}: {len(folders)} subjects')


if __name__ == '__main__':
    main()
