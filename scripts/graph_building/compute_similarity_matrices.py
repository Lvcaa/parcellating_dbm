"""Step 2: full parcel-by-parcel exp(-W) similarity matrix for every subject.

A wrapper only: quantiles, distances and similarities all come from
WassersteinDistanceComputer. Reads the step 1 folder and writes
<output-root>/sim_<quantiles>/<subject>/<subject>.npz with

    similarity  float32 (parcels x parcels), diagonal 1
    parcel_ids  atlas label of each row and column

With --center-parcels each parcel's mean is subtracted from its values before
the distances, so only the shape of the distributions is compared. The folder
is then sim_<quantiles>_centered.

Finished subjects are skipped on a rerun.

Usage:
    python3 scripts/graph_building/compute_similarity_matrices.py --limit 3
    python3 scripts/graph_building/compute_similarity_matrices.py --num-workers 4
    python3 scripts/graph_building/compute_similarity_matrices.py --center-parcels
"""

import argparse
import getpass
import json
import platform
import shlex
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

from wasserstein_distance import SIM_FORMULA_EXP, SIM_FORMULA_LABELS, WassersteinDistanceComputer

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'preprocessing'))
from extract_parcel_values import (PROJECT_ROOT, first_line, print_settings, rome_time,
                                   save_manifest, sha256)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--input-dir', type=Path, default=PROJECT_ROOT / 'outputs/subjects_parcels')
    parser.add_argument('--output-root', type=Path,
                        default=PROJECT_ROOT / 'outputs/wasserstein_similarities')
    parser.add_argument('--quantiles', type=int, default=500)
    parser.add_argument('--center-parcels', action='store_true',
                        help="Subtract each parcel's mean before computing distances.")
    parser.add_argument('--num-workers', type=int, default=1, help='Subjects computed at once.')
    parser.add_argument('--limit', type=int, help='Only the first N subjects (for testing).')
    return parser.parse_args()


def load_subjects(input_dir, subjects):
    """Read the step 1 files into {subject: (values, offsets, parcel_ids)}."""
    data = {}
    first_ids = None
    for subject in subjects:
        with np.load(input_dir / subject / f'{subject}.npz') as file:
            values, offsets, parcel_ids = file['values'], file['offsets'], file['parcel_ids']
        first_ids = parcel_ids if first_ids is None else first_ids
        # Matrices are only comparable if row i is the same parcel in everyone.
        if not np.array_equal(parcel_ids, first_ids):
            raise ValueError(f'{subject}: parcel order differs from the other subjects')
        data[subject] = (values, offsets, parcel_ids)
    return data


def compute_subject(subject, values, offsets, parcel_ids, quantiles, center_parcels, output_dir):
    """Hand one subject's parcels to the computer and save the full matrix."""
    computer = WassersteinDistanceComputer(similarity_formula=SIM_FORMULA_EXP,
                                           quantile_count=quantiles)
    parcels = [values[start:stop] for start, stop in zip(offsets[:-1], offsets[1:])]
    if center_parcels:
        parcels = [parcel - parcel.mean() for parcel in parcels]
    result = computer.compute(computer.prepare_features(parcels),
                              compute_weighted_degree=False, return_similarity_matrix=True)

    folder = output_dir / subject
    folder.mkdir(parents=True, exist_ok=True)
    (folder / 'parcel_order.txt').write_text(''.join(f'{i}\n' for i in parcel_ids))
    # Write under another name first: an interrupted run never looks finished.
    partial = folder / f'{subject}.partial.npz'
    np.savez(partial, similarity=result.similarity_matrix, parcel_ids=parcel_ids)
    partial.replace(folder / f'{subject}.npz')


def process_subjects(data, quantiles, center_parcels, output_dir, num_workers, already_done,
                     total):
    """Compute the loaded subjects; one failure does not stop the rest."""
    results = {'done': [], 'already_done': already_done, 'failed': {}}
    pool = ProcessPoolExecutor(max_workers=num_workers)
    try:
        futures = {pool.submit(compute_subject, subject, *arrays, quantiles, center_parcels,
                               output_dir): subject
                   for subject, arrays in data.items()}
        for count, future in enumerate(as_completed(futures), start=len(already_done) + 1):
            subject = futures[future]
            try:
                future.result()
                results['done'].append(subject)
                print(f'[{count}/{total}] {subject} done', flush=True)
            except Exception as error:
                results['failed'][subject] = str(error)
                print(f'[{count}/{total}] {subject} FAILED: {error}', flush=True)
    finally:
        # On Ctrl+C, drop the queued subjects instead of working through them.
        pool.shutdown(cancel_futures=True)
    results['done'].sort()
    return results


def start_manifest(args, output_dir):
    """Load or create the manifest, refuse mixed settings, and add this run."""
    input_manifest = args.input_dir / 'manifest.json'
    step1 = json.loads(input_manifest.read_text())['settings']
    settings = {
        'method': 'was',
        'similarity': SIM_FORMULA_LABELS[SIM_FORMULA_EXP],
        'quantile_count': args.quantiles,
        'input_dir': str(args.input_dir.resolve()),
        'atlas_sha256': step1['atlas_sha256'],
        'parcel_count': step1['parcel_count'],
    }
    # Only recorded when on, so manifests written before this flag still match.
    if args.center_parcels:
        settings['center_parcels'] = True
    path = output_dir / 'manifest.json'
    manifest = json.loads(path.read_text()) if path.is_file() else {'settings': settings, 'runs': []}
    if manifest['settings'] != settings:
        raise ValueError(f'Settings differ from {path}; use a new --output-root')

    run = {
        'started': rome_time(),
        'user': getpass.getuser(),
        'machine': platform.node(),
        'command': shlex.join([sys.executable, *sys.argv]),
        'parameters': {name: str(value) if isinstance(value, Path) else value
                       for name, value in vars(args).items()},
        'input_manifest_sha256': sha256(input_manifest),
        'output_dir': str(output_dir.resolve()),
        'script_sha256': sha256(__file__),
        'computer_sha256': sha256(Path(__file__).with_name('wasserstein_distance.py')),
        'git_commit': first_line(['git', 'rev-parse', 'HEAD']),
        'numpy_version': np.__version__,
    }
    manifest['runs'].append(run)
    return manifest, run


def main():
    args = parse_args()
    suffix = '_centered' if args.center_parcels else ''
    output_dir = args.output_root / f'sim_{args.quantiles}{suffix}'
    subjects = sorted(path.parent.name for path in args.input_dir.glob('sub-*/sub-????.npz'))
    if not subjects:
        raise ValueError(f'No step 1 files under {args.input_dir}')
    subjects = subjects[:args.limit]
    already_done = [s for s in subjects if (output_dir / s / f'{s}.npz').is_file()]
    pending = [s for s in subjects if s not in already_done]

    manifest, run = start_manifest(args, output_dir)
    save_manifest(output_dir, manifest)
    print_settings(run)
    print(f'{len(already_done)} already done, loading {len(pending)} subjects', flush=True)

    data = load_subjects(args.input_dir, pending)
    run.update(process_subjects(data, args.quantiles, args.center_parcels, output_dir,
                                args.num_workers, already_done, len(subjects)))
    run['finished'] = rome_time()
    save_manifest(output_dir, manifest)

    print(f"done {len(run['done'])}, already done {len(already_done)}, failed {len(run['failed'])}")
    if run['failed']:
        sys.exit(1)


if __name__ == '__main__':
    main()
