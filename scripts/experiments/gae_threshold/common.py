"""Paths of the thresholded-graph experiment. Reuses ../gae (cohort, features, classification, figure) and the dense
GCN autoencoder of ../gae_sharpened; both are put on the import path here. sharp_model imports N_PARCELS from
'common', which then resolves to this module (same value)."""

import os
import sys
from pathlib import Path

EXPERIMENTS = Path(__file__).resolve().parents[1]
sys.path.insert(1, str(EXPERIMENTS / 'gae'))
sys.path.insert(2, str(EXPERIMENTS / 'gae_sharpened'))
from data import GROUPS, N_PARCELS, ROOT, SIMILARITIES, healthy_split, load_cohort  # noqa: E402,F401

KEEP = float(os.environ.get('KEEP', '0.5'))       # share of the strongest connections kept per subject (env KEEP)
PERCENT = round(100 * KEEP)
TAG = os.environ.get('RUN_TAG', '')                # e.g. e500: a separate folder per training setting
OUTPUT_DIR = ROOT / ('outputs/experiments/gae_threshold' if PERCENT == 50 and not TAG else
                     f'outputs/experiments/gae_threshold_keep{PERCENT}' + (f'_{TAG}' if TAG else ''))
ADJACENCY = OUTPUT_DIR / 'adjacency.npy'


def run_name(shuffled, layers, seed=0):
    return f'{"shuffled" if shuffled else "own"}_{layers}layer_seed{seed}'
