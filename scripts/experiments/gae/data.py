"""Cohort of the graph autoencoder: the four clinical groups, their covariates and rows in the similarity stack."""

import json
from pathlib import Path

import numpy as np
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[3]
SIMILARITIES = ROOT / 'outputs/nbs/sim_500_centered'
OUTPUT_DIR = ROOT / 'outputs/experiments/gae'
GROUPS = ['cdr0_stable', 'progressor', 'mci', 'demented']        # label = position in this list
N_PARCELS = 1908


def load_cohort():
    """Subjects, group labels, covariates (3 scanner, age, male, education) and row in the similarity stack."""
    groups = json.loads((ROOT / 'data/clinical_groups.json').read_text())['groups']
    subjects = [s for g in GROUPS for s in groups[g]]
    labels = np.concatenate([np.full(len(groups[g]), i) for i, g in enumerate(GROUPS)])
    stack_row = {s: i for i, s in enumerate((SIMILARITIES / 'subjects.txt').read_text().split())}
    stack = np.array([stack_row[s] for s in subjects])
    design = np.loadtxt(SIMILARITIES / 'design_matrix.txt')    # intercept, unhealthy, 3 scanner, age, male, edu
    return subjects, labels, design[stack][:, 2:], stack


def scanner_code(covariates):
    """0 = reference scanner, 1 = Biograph, 2 = Vida, 3 = 1.5T."""
    return (covariates[:, :3] @ [1, 2, 3]).astype(int)


def healthy_split(labels, covariates, held_out=0.2, seed=0):
    """Healthy subjects that train the autoencoder and those held out for early stopping (stratified by scanner)."""
    healthy = np.flatnonzero(labels == 0)
    train, held = train_test_split(healthy, test_size=held_out, random_state=seed,
                                   stratify=scanner_code(covariates)[healthy])
    return np.sort(train), np.sort(held)
