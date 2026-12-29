"""Per-subject inputs, kept in memory: parcel mean/SD, smoothed voxel values, ventricle index.

All log-Jacobian values come from outputs/subjects_parcels/<subject>/<subject>.npz
(values of every kept parcel voxel, parcel by parcel; same order as np.flatnonzero(atlas == label)).
"""

import os
import subprocess
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import nibabel as nib
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.ndimage import gaussian_filter

from common import OUTPUT_DIR, ROOT

PARCELS_DIR = ROOT / 'outputs/subjects_parcels'
WARPS = Path('/home/lucagalli/Data/our-data/subjects-reg')        # read only
VENTRICLES = Path('/usr/local/fsl/data/atlases/HarvardOxford/HarvardOxford-sub-maxprob-thr25-1mm.nii.gz')
LATERAL_VENTRICLES = [3, 14]                                       # image values (XML index + 1)
SMOOTH_FWHM_MM = 8


def load_values(subject):
    data = np.load(PARCELS_DIR / subject / f'{subject}.npz')
    return data['values'], data['offsets']


def parcel_mean_sd(subjects):
    """(subjects x parcels) mean and SD of the raw log-Jacobian, and the mean-abs-deviation / SD ratio."""
    def one(subject):
        values, offsets = load_values(subject)
        size = np.diff(offsets)
        mean = np.add.reduceat(values, offsets[:-1]) / size
        centred = values - np.repeat(mean, size)
        sd = np.sqrt(np.add.reduceat(centred ** 2, offsets[:-1]) / size)
        mad = np.add.reduceat(np.abs(centred), offsets[:-1]) / size
        return mean, sd, mad / sd
    with ThreadPoolExecutor(8) as pool:
        mean, sd, ratio = map(np.array, zip(*pool.map(one, subjects)))
    return mean, sd, ratio


def kept_voxels():
    """Flat atlas positions of the kept voxels, parcel by parcel (the npz order), and their parcel row."""
    atlas = np.asarray(nib.load(ROOT / 'atlas_FSL.nii.gz').dataobj).astype(int)
    parcel_ids = np.load(PARCELS_DIR / 'sub-0001/sub-0001.npz')['parcel_ids']
    flat = atlas.ravel()
    voxels = [np.flatnonzero(flat == label) for label in parcel_ids]
    rows = np.repeat(np.arange(len(parcel_ids)), [len(v) for v in voxels])
    return np.concatenate(voxels), rows, atlas.shape


def _smooth_one(subject, voxels, shape, smoothed_mask, sigma):
    volume = np.zeros(np.prod(shape), np.float32)
    volume[voxels] = load_values(subject)[0]
    out = gaussian_filter(volume.reshape(shape), sigma).ravel()[voxels]
    return (out / smoothed_mask).astype(np.float32)


def smoothed_voxels(subjects, voxels, shape, workers=12):
    """Frozen voxel map input: smooth(values x mask) / smooth(mask), 8 mm FWHM, inside the parcel mask."""
    sigma = SMOOTH_FWHM_MM / (2 * np.sqrt(2 * np.log(2)))
    mask = np.zeros(np.prod(shape), np.float32)
    mask[voxels] = 1
    smoothed_mask = gaussian_filter(mask.reshape(shape), sigma).ravel()[voxels]
    rows = Parallel(n_jobs=workers)(delayed(_smooth_one)(s, voxels, shape, smoothed_mask, sigma)
                                    for s in subjects)
    return np.array(rows)


def ventricle_index(subjects, scratch, workers=12):
    """Mean log-Jacobian inside the template lateral ventricles (cached as a small CSV)."""
    cache = OUTPUT_DIR / 'ventricle_index.csv'
    table = pd.read_csv(cache).set_index('subject') if cache.exists() else pd.DataFrame(
        columns=['ventricle_log_jacobian'], index=pd.Index([], name='subject'))
    missing = [s for s in subjects if s not in table.index]
    if not missing:
        return table.loc[subjects, 'ventricle_log_jacobian'].values.astype(float)
    mask = np.isin(np.asarray(nib.load(VENTRICLES).dataobj), LATERAL_VENTRICLES)

    def one(subject):
        with tempfile.TemporaryDirectory(dir=scratch) as folder:
            out = Path(folder) / 'logJ.nii.gz'
            subprocess.run(['CreateJacobianDeterminantImage', '3', str(WARPS / subject / 'Reg_/_SyN1Warp.nii.gz'),
                            str(out), '1', '0'],                     # log, not geometric (as the pipeline)
                           env=dict(os.environ, ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS='1'),
                           check=True, capture_output=True)
            return float(np.asarray(nib.load(out).dataobj)[mask].mean())
    with ThreadPoolExecutor(workers) as pool:                    # only subjects not cached yet
        values = list(pool.map(one, missing))
    new = pd.DataFrame({'ventricle_log_jacobian': values}, index=pd.Index(missing, name='subject'))
    table = pd.concat([table, new])
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    table.reset_index().to_csv(cache, index=False)
    return table.loc[subjects, 'ventricle_log_jacobian'].values.astype(float)
