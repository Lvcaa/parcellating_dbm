"""Subjects, labels, covariates and parcel features of one healthy-vs-patient contrast.

Label 1 = patient group, 0 = healthy (CDR 0 stable). See decisions_exp.md.
"""

import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from sklearn.model_selection import StratifiedKFold

ROOT = Path(__file__).resolve().parents[3]
NBS_INPUT = ROOT / 'outputs/nbs/sim_500_centered'
PARCELS_DIR = ROOT / 'outputs/subjects_parcels'
OUTPUT_DIR = ROOT / 'outputs/experiments/gcn'
HEALTHY = 'cdr0_stable'
CONTRASTS = ['demented', 'progressor', 'mci']
N_FOLDS, N_REPEATS = 5, 5


def load_contrast(patients):
    """Subjects (patients first), labels, covariates and their row in the NBS similarity stack."""
    groups = json.loads((ROOT / 'data/clinical_groups.json').read_text())['groups']
    subjects = groups[patients] + groups[HEALTHY]
    y = np.r_[np.ones(len(groups[patients])), np.zeros(len(groups[HEALTHY]))].astype(int)
    stack_order = (NBS_INPUT / 'subjects.txt').read_text().split()
    stack = np.array([stack_order.index(s) for s in subjects])
    design = np.loadtxt(NBS_INPUT / 'design_matrix.txt')          # intercept, unhealthy, 3 scanner, age, male, edu
    covariates = design[stack][:, 2:]
    return subjects, y, covariates, stack


def scanner_code(covariates):
    """0 = reference scanner, 1 = Biograph, 2 = Vida, 3 = 1.5T."""
    return (covariates[:, :3] @ [1, 2, 3]).astype(int)


def parcel_mean_sd(subjects):
    """(subjects x parcels) mean and SD of the raw log-Jacobian values."""
    def one(subject):
        data = np.load(PARCELS_DIR / subject / f'{subject}.npz')
        values, offsets = data['values'], data['offsets']
        size = np.diff(offsets)
        mean = np.add.reduceat(values, offsets[:-1]) / size
        sd = np.sqrt(np.add.reduceat((values - np.repeat(mean, size)) ** 2, offsets[:-1]) / size)
        return mean, sd
    with ThreadPoolExecutor(8) as pool:
        mean, sd = map(np.array, zip(*pool.map(one, subjects)))
    return mean.astype(np.float32), sd.astype(np.float32)


def folds(y, covariates):
    """The 25 (repeat, fold, train, test) splits, stratified by group x scanner; the same for every model."""
    strata = y * 4 + scanner_code(covariates)
    for repeat in range(N_REPEATS):
        splitter = StratifiedKFold(N_FOLDS, shuffle=True, random_state=repeat)
        for fold, (train, test) in enumerate(splitter.split(y, strata)):
            yield repeat, fold, train, test


def residualise(train_x, test_x, train_cov, test_cov):
    """Remove covariate effects fitted on the training subjects only; then z-score with training statistics."""
    Z_train = np.column_stack([np.ones(len(train_cov)), train_cov])
    Z_test = np.column_stack([np.ones(len(test_cov)), test_cov])
    beta = np.linalg.lstsq(Z_train, train_x, rcond=None)[0]
    train_r, test_r = train_x - Z_train @ beta, test_x - Z_test @ beta
    mean, sd = train_r.mean(0), train_r.std(0)
    sd[sd == 0] = 1
    return (train_r - mean) / sd, (test_r - mean) / sd
