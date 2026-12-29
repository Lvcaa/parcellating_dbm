"""Paths and settings of the sharpened-graph experiment. Reuses the cohort, feature, classification and figure
code of ../gae (put on the import path here; no file names clash)."""

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(1, str(Path(__file__).resolve().parents[1] / 'gae'))
from data import GROUPS, N_PARCELS, ROOT, SIMILARITIES, healthy_split, load_cohort  # noqa: E402,F401

OUTPUT_DIR = ROOT / 'outputs/experiments/gae_sharpened'
RESIDUALS = OUTPUT_DIR / 'w1_residuals.npy'
TAU_FACTORS = [1.0, 0.5, 0.25]          # tau = factor x SD of the healthy residuals (decisions.md)
PRIMARY_TAU = 0.5


def load_residuals():
    """Covariate-adjusted W1, (subjects, parcels, parcels) float16 memmap, and the healthy residual SD."""
    sigma = json.loads((OUTPUT_DIR / 'w1_residuals.json').read_text())['sigma_healthy']
    return np.load(RESIDUALS, mmap_mode='r'), sigma


def run_name(graph, tau_factor, seed=0):
    return f'{graph}_tau{tau_factor}_seed{seed}'
