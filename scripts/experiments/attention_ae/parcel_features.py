"""Distribution summaries of each parcel's raw voxel log-Jacobians, for every subject of the cohort.

Per parcel: the 10th, 20th, ..., 90th percentiles and the SD (not centred: the median carries the parcel's
expansion or shrinkage, the rest its shape). Writes outputs/experiments/attention_ae/parcel_features.npz with
    subjects   (subjects,)
    features   float32 (subjects, parcels, 10): 9 quantiles then SD

Usage (CPU, about 2 min):
    nice -n 19 .venv/bin/python scripts/experiments/attention_ae/parcel_features.py
"""

from concurrent.futures import ThreadPoolExecutor

import numpy as np

from common import FEATURES_FILE, N_PARCELS, OUTPUT_DIR, QUANTILES, ROOT, load_cohort

PARCELS_DIR = ROOT / 'outputs/subjects_parcels'


def one(subject):
    data = np.load(PARCELS_DIR / subject / f'{subject}.npz')
    values, offsets = data['values'], data['offsets']
    assert len(offsets) == N_PARCELS + 1, f'{subject}: {len(offsets) - 1} parcels'
    out = np.empty((N_PARCELS, len(QUANTILES) + 1), np.float32)
    for p, (start, stop) in enumerate(zip(offsets[:-1], offsets[1:])):
        v = values[start:stop]
        out[p, :-1] = np.percentile(v, QUANTILES)
        out[p, -1] = v.std()
    return out


def main():
    subjects, _, _, _ = load_cohort()
    with ThreadPoolExecutor(8) as pool:
        features = np.stack(list(pool.map(one, subjects)))
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(FEATURES_FILE, subjects=subjects, features=features)
    print(f'saved {FEATURES_FILE.name}: {features.shape}, finite {np.isfinite(features).all()}', flush=True)


if __name__ == '__main__':
    main()
