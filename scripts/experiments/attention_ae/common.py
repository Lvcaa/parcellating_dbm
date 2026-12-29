"""Paths, feature sets and normative preprocessing of the attention-autoencoder experiment. Reuses the cohort,
classification and figure code of ../gae (put on the import path here; no file names clash)."""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(1, str(Path(__file__).resolve().parents[1] / 'gae'))
from data import GROUPS, N_PARCELS, ROOT, healthy_split, load_cohort  # noqa: E402,F401

OUTPUT_DIR = ROOT / 'outputs/experiments/attention_ae'
FEATURES_FILE = OUTPUT_DIR / 'parcel_features.npz'
QUANTILES = [10, 20, 30, 40, 50, 60, 70, 80, 90]
# columns of the stored array: the 9 quantiles, then the SD
FEATURE_SETS = {'median_sd': [4, 9],                 # q50 and SD
                'quantiles': list(range(9))}         # q10 ... q90 (shape included)
CODE_SIZE = 20


def normative(features, covariates, healthy):
    """(subjects, parcels, q) -> covariates regressed out and z-scored, both fitted on healthy only."""
    n, p, q = features.shape
    x = features.reshape(n, -1).astype(np.float64)
    Z = np.column_stack([np.ones(n), covariates])
    x = x - Z @ np.linalg.lstsq(Z[healthy], x[healthy], rcond=None)[0]
    sd = x[healthy].std(0)
    sd[sd == 0] = 1
    return ((x - x[healthy].mean(0)) / sd).reshape(n, p, q).astype(np.float32)


def load_features(feature_set, subjects, covariates, healthy):
    saved = np.load(FEATURES_FILE)
    assert list(saved['subjects']) == list(subjects), 'parcel_features.npz: subjects differ from the cohort order'
    return normative(saved['features'][:, :, FEATURE_SETS[feature_set]], covariates, healthy)


def run_name(feature_set, shuffled, linear_path=True, seed=0):
    """linear_path=True is the primary (hybrid) model, False the pure attention model (decisions.md)."""
    return f'{feature_set}_{"hybrid" if linear_path else "pure"}_{"shuffled" if shuffled else "own"}_seed{seed}'
