"""Subject vectors for the clustering test (decisions_exp.md). All unsupervised, fitted on every subject."""

from concurrent.futures import ThreadPoolExecutor

import numpy as np
from sklearn.decomposition import PCA

from data import OUTPUT_DIR, ROOT

PARCELS_DIR = ROOT / 'outputs/subjects_parcels'


def zscore(x):
    sd = x.std(0)
    sd[sd == 0] = 1
    return (x - x.mean(0)) / sd


def load_latents(run, subjects):
    """Node latents (subjects, parcels, latent) of one training run, checked against the cohort order."""
    saved = np.load(OUTPUT_DIR / run / 'embeddings.npz')
    assert list(saved['subjects']) == list(subjects), f'{run}: subjects differ from the cohort order'
    return saved['z']


def deviation_pca(z, n_components, reference=None):
    """Each subject's latents minus the reference subjects' average, flattened (parcels x latent), then PCA
    fitted on the reference subjects and applied to everyone. reference: indices, default all subjects."""
    reference = np.arange(len(z)) if reference is None else reference
    flat = (z - z[reference].mean(0)).reshape(len(z), -1)
    return PCA(n_components, random_state=0).fit(flat[reference]).transform(flat)


def parcel_average(z):
    """Latents averaged over parcels: the simple readout, kept as a reference."""
    return zscore(z.mean(1))


def parcel_mean_sd(subjects):
    """(subjects x parcels) mean and SD of the raw log-Jacobian values (as in ../gcn/data.py)."""
    def one(subject):
        data = np.load(PARCELS_DIR / subject / f'{subject}.npz')
        values, offsets = data['values'], data['offsets']
        size = np.diff(offsets)
        mean = np.add.reduceat(values, offsets[:-1]) / size
        sd = np.sqrt(np.add.reduceat((values - np.repeat(mean, size)) ** 2, offsets[:-1]) / size)
        return mean, sd
    with ThreadPoolExecutor(8) as pool:
        mean, sd = map(np.array, zip(*pool.map(one, subjects)))
    return mean, sd


def mean_sd(subjects, covariates, reference=None):
    """Parcel mean + SD (subjects x 2 parcels), residualised on the graphs' covariates and z-scored, both fitted
    on the reference subjects (indices, default all) and applied to everyone."""
    x = np.hstack(parcel_mean_sd(subjects))
    reference = np.arange(len(x)) if reference is None else reference
    Z = np.column_stack([np.ones(len(x)), covariates])
    x = x - Z @ np.linalg.lstsq(Z[reference], x[reference], rcond=None)[0]
    sd = x[reference].std(0)
    sd[sd == 0] = 1
    return (x - x[reference].mean(0)) / sd


def pca(x, n_components, reference=None):
    """PCA fitted on the reference subjects (default all), applied to everyone."""
    reference = np.arange(len(x)) if reference is None else reference
    return PCA(n_components, random_state=0).fit(x[reference]).transform(x)
