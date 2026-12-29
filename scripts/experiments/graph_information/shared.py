"""Paths, normative preprocessing and reference features of the graph-information experiment (decisions.md).
Reuses the cohort and classifier of ../gae (put on the import path; file names here do not clash with it)."""

import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(1, str(Path(__file__).resolve().parents[1] / 'gae'))
from classify import evaluate  # noqa: E402,F401
from data import ROOT, load_cohort  # noqa: E402,F401
import features as gae_features  # noqa: E402

OUTPUT_DIR = ROOT / 'outputs/experiments/graph_information'
PARCELS_DIR = ROOT / 'outputs/subjects_parcels'
LABELS = ROOT / 'outputs/nbs/results/clinical_groups/sim_500/parcel_regions_degree.csv'
QUANTILES_FILE = ROOT / 'outputs/experiments/attention_ae/parcel_features.npz'
N_COMPONENTS = 20


def load_values(subject):
    data = np.load(PARCELS_DIR / subject / f'{subject}.npz')
    return data['values'], data['offsets']


def per_subject(function, subjects, workers=8):
    with ThreadPoolExecutor(workers) as pool:
        return np.array(list(pool.map(function, subjects)))


def kept_voxels():
    """Flat atlas positions of every kept voxel in the order of the voxel files (parcel by parcel, as
    np.flatnonzero(atlas == label)), each voxel's parcel row, and the atlas image."""
    import nibabel as nib
    image = nib.load(ROOT / 'atlas_FSL.nii.gz')
    flat = np.asarray(image.dataobj).astype(int).ravel()
    ids = np.load(PARCELS_DIR / 'sub-0001/sub-0001.npz')['parcel_ids']
    voxels = [np.flatnonzero(flat == label) for label in ids]
    return np.concatenate(voxels), np.repeat(np.arange(len(ids)), list(map(len, voxels))), image


def parcel_table():
    """Label table in the row order of the voxel files (parcel_ids of sub-0001)."""
    ids = np.load(PARCELS_DIR / 'sub-0001/sub-0001.npz')['parcel_ids']
    return pd.read_csv(LABELS).set_index('atlas_label').loc[ids].reset_index()


def normative(x, covariates, healthy):
    """(subjects, features): covariates regressed out and z-scored, both fitted on healthy only."""
    x = np.asarray(x, np.float64).reshape(len(x), -1)
    Z = np.column_stack([np.ones(len(x)), covariates])
    x = x - Z @ np.linalg.lstsq(Z[healthy], x[healthy], rcond=None)[0]
    sd = x[healthy].std(0)
    sd[sd == 0] = 1
    return (x - x[healthy].mean(0)) / sd


def pca(x, healthy):
    return gae_features.pca(x, N_COMPONENTS, healthy)


def reference_features(subjects, covariates, healthy):
    """mean_sd (0.632 in ../gae) and quantiles (0.646 in ../attention_ae), both PCA 20 fitted on healthy."""
    saved = np.load(QUANTILES_FILE)
    assert list(saved['subjects']) == list(subjects), 'parcel_features.npz: subjects differ from the cohort order'
    return {'mean_sd': pca(gae_features.mean_sd(subjects, covariates, healthy), healthy),
            'quantiles': pca(normative(saved['features'][:, :, :9], covariates, healthy), healthy)}
