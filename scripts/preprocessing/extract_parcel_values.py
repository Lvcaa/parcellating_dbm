"""Step 1: save each subject's raw log-Jacobian values, grouped by atlas parcel.

For every subject in the CSV: warp -> log-Jacobian (ANTs, temporary file) ->
voxel values of every parcel -> <output>/<subject>/<subject>.npz with

    values      float32, all parcels one after another
    offsets     parcel i is values[offsets[i]:offsets[i + 1]]
    parcel_ids  atlas label of each parcel

No quantiles here. Rows with something in the `excluded` column, or without a
warp, are skipped. Finished subjects are skipped on a rerun.

Usage:
    python3 scripts/preprocessing/extract_parcel_values.py --limit 3
    python3 scripts/preprocessing/extract_parcel_values.py
"""

import argparse
import csv
import getpass
import hashlib
import json
import os
import platform
import shlex
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import nibabel as nib
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
WARP_FILE = 'Reg_/_SyN1Warp.nii.gz'

# Same Jacobian convention as the earlier runs (ANTs useGeometric = 0).
USE_GEOMETRIC = '0'


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--csv', type=Path, default=PROJECT_ROOT / 'data/database_finale_verified.csv')
    parser.add_argument('--id-column', default='subject_id', help='CSV column holding sub-XXXX.')
    parser.add_argument('--atlas', type=Path, default=PROJECT_ROOT / 'atlas_FSL.nii.gz')
    parser.add_argument('--warps-root', type=Path, default=Path.home() / 'Data/our-data/subjects-reg')
    parser.add_argument('--output-dir', type=Path, default=PROJECT_ROOT / 'outputs/subjects_parcels')
    parser.add_argument('--min-voxels', type=int, default=15, help='Drop parcels smaller than this.')
    parser.add_argument('--limit', type=int, help='Only the first N eligible subjects (for testing).')
    parser.add_argument('--num-workers', type=int, default=1,
                        help='Subjects processed at once; each needs about 1.2 GB RAM.')
    return parser.parse_args()


def read_subjects(csv_path, id_column, warps_root):
    """Return the subjects to process, and {subject: reason} for skipped rows."""
    with csv_path.open(newline='') as file:
        rows = list(csv.DictReader(file))
    if not rows or id_column not in rows[0]:
        raise ValueError(f'Column {id_column!r} not found in {csv_path}')

    subjects, skipped = [], {}

    # Loop over every row of the CSV subjects file
    for row in rows:

        # subject is the sub-XXXX string, stripped of whitespace
        subject = row[id_column].strip()
        if row.get('excluded', '').strip():
            skipped[subject] = f"excluded: {row['excluded']}"
        elif not (warps_root / subject / WARP_FILE).is_file():
            skipped[subject] = 'no warp'
        else:
            subjects.append(subject)
    if len(set(subjects)) != len(subjects):
        raise ValueError(f'Duplicate subject IDs in {csv_path}')

    # Return the list of subjects to process, and a dict of skipped subjects with reasons.
    return subjects, skipped


def select_parcels(atlas_path, min_voxels):
    """Find, once for everybody, which voxels belong to each kept parcel."""
    atlas = nib.load(atlas_path)

    # Get the labels of the atlas as a 1D array, and count the number of voxels for each label.
    labels = np.asanyarray(atlas.dataobj).ravel()
        
    # Extract the unique parcel IDs and their corresponding sizes (number of voxels) from the labels array, filtering out any labels that are less than or equal to 0.
    parcel_ids, sizes = np.unique(labels[labels > 0], return_counts=True)

    # Boolean to mask out parcels that have fewer voxels than the specified minimum threshold (min_voxels).
    keep = sizes >= min_voxels

    parcel_ids, sizes = parcel_ids[keep], sizes[keep]
    return {
        'shape': atlas.shape,
        'affine': atlas.affine,
        'parcel_ids': parcel_ids.astype(np.int32),
        # Positions of parcel 1's voxels, then parcel 2's, and so on.
        'voxels': np.concatenate([np.flatnonzero(labels == parcel) for parcel in parcel_ids]),
        'offsets': np.concatenate([[0], np.cumsum(sizes)]).astype(np.int64),
    }


def extract_subject(subject, warps_root, parcels, output_dir):
    """Warp -> temporary log-Jacobian -> parcel values -> npz."""
    folder = output_dir / subject
    folder.mkdir(parents=True, exist_ok=True)

    # Create the log-Jacobian image in a temporary file using ANTS, then read it and extract the values of the kept parcels.
    with tempfile.TemporaryDirectory(dir=folder) as temporary:
        log_path = Path(temporary) / 'logJacobian.nii.gz'
        subprocess.run(
            ['CreateJacobianDeterminantImage', '3', str(warps_root / subject / WARP_FILE),
             str(log_path), '1', USE_GEOMETRIC],
            env=dict(os.environ, ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS='1'),
            check=True, capture_output=True,
        )
        image = nib.load(log_path)
        if image.shape != parcels['shape'] or not np.allclose(image.affine, parcels['affine']):
            raise ValueError('Jacobian and atlas are not on the same grid')
        values = image.get_fdata(dtype=np.float32).ravel()[parcels['voxels']]

    if not np.isfinite(values).all():
        raise ValueError('Non-finite log-Jacobian values inside the atlas')

    (folder / 'parcel_order.txt').write_text(''.join(f'{i}\n' for i in parcels['parcel_ids']))
    # Write under another name first: an interrupted run never looks finished.
    partial = folder / f'{subject}.partial.npz'
    np.savez(partial, values=values, offsets=parcels['offsets'], parcel_ids=parcels['parcel_ids'])
    partial.replace(folder / f'{subject}.npz')


def process_subjects(subjects, warps_root, parcels, output_dir, num_workers):
    """Process several subjects at once; one failure does not stop the rest."""
    results = {'done': [], 'already_done': [], 'failed': {}}
    pending = []
    for subject in subjects:
        finished = (output_dir / subject / f'{subject}.npz').is_file()
        (results['already_done'] if finished else pending).append(subject)
    count = len(results['already_done'])
    print(f'{count} already done, {len(pending)} to process', flush=True)

    # Threads are enough: the heavy work is the ANTs subprocess and disk reads.
    pool = ThreadPoolExecutor(max_workers=num_workers)
    try:
        futures = {pool.submit(extract_subject, subject, warps_root, parcels, output_dir): subject
                   for subject in pending}
        # Subjects finish in any order, so count them as they arrive.
        for count, future in enumerate(as_completed(futures), start=count + 1):
            subject = futures[future]
            try:
                future.result()
                results['done'].append(subject)
                print(f'[{count}/{len(subjects)}] {subject} done', flush=True)
            except Exception as error:
                results['failed'][subject] = str(error)
                print(f'[{count}/{len(subjects)}] {subject} FAILED: {error}', flush=True)
    finally:
        # On Ctrl+C, drop the queued subjects instead of working through them.
        pool.shutdown(cancel_futures=True)
    results['done'].sort()
    return results


def main():
    args = parse_args()
    subjects, skipped = read_subjects(args.csv, args.id_column, args.warps_root)
    if args.limit is not None:
        subjects = subjects[:args.limit]
    parcels = select_parcels(args.atlas, args.min_voxels)
    print(f"{len(subjects)} subjects, {len(skipped)} rows skipped, "
          f"{len(parcels['parcel_ids'])} parcels", flush=True)

    # Written before the work starts, so an interrupted run still leaves a trace.
    manifest, run = start_manifest(args, parcels)
    run['skipped'] = skipped
    save_manifest(args.output_dir, manifest)
    print_settings(run)

    run.update(process_subjects(subjects, args.warps_root, parcels, args.output_dir,
                                args.num_workers))
    run['finished'] = rome_time()
    save_manifest(args.output_dir, manifest)

    print(f"done {len(run['done'])}, already done {len(run['already_done'])}, "
          f"failed {len(run['failed'])}")
    if run['failed']:
        sys.exit(1)


# ---------------------------------------------------------------------------
# Tracing: manifest.json at the root of the output folder
# ---------------------------------------------------------------------------

def rome_time():
    return datetime.now(ZoneInfo('Europe/Rome')).isoformat(timespec='seconds')


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def first_line(command):
    result = subprocess.run(command, capture_output=True, text=True, cwd=PROJECT_ROOT)
    return result.stdout.splitlines()[0] if result.stdout else 'unknown'


def start_manifest(args, parcels):
    """Load or create the manifest, refuse mixed settings, and add this run."""
    settings = {
        'atlas_sha256': sha256(args.atlas),
        'min_voxels': args.min_voxels,
        'parcel_count': len(parcels['parcel_ids']),
        'jacobian_use_geometric': USE_GEOMETRIC,
        'warps_root': str(args.warps_root.resolve()),
    }
    path = args.output_dir / 'manifest.json'
    manifest = json.loads(path.read_text()) if path.is_file() else {'settings': settings, 'runs': []}
    if manifest['settings'] != settings:
        raise ValueError(f'Settings differ from {path}; use a new --output-dir')

    run = {
        'started': rome_time(),
        'user': getpass.getuser(),
        'machine': platform.node(),
        'command': shlex.join([sys.executable, *sys.argv]),
        'parameters': {name: str(value) if isinstance(value, Path) else value
                       for name, value in vars(args).items()},
        'csv': str(args.csv.resolve()),
        'csv_sha256': sha256(args.csv),
        'output_dir': str(args.output_dir.resolve()),
        'script_sha256': sha256(__file__),
        'git_commit': first_line(['git', 'rev-parse', 'HEAD']),
        'ants_version': first_line(['antsRegistration', '--version']),
    }
    manifest['runs'].append(run)
    return manifest, run


def print_settings(run):
    """Show the command and every parameter, including the ones left at default."""
    print(f"Started {run['started']} by {run['user']} on {run['machine']}")
    print(f"Command: {run['command']}")
    for name, value in run['parameters'].items():
        print(f"  --{name.replace('_', '-')} {value}")
    print(flush=True)


def save_manifest(output_dir, manifest):
    output_dir.mkdir(parents=True, exist_ok=True)
    partial = output_dir / 'manifest.partial.json'
    partial.write_text(json.dumps(manifest, indent=2) + '\n')
    partial.replace(output_dir / 'manifest.json')


if __name__ == '__main__':
    main()
