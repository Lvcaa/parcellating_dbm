"""Deviation, classification and figure for the thresholded-graph runs (decisions.md).

1. Deviation: each subject's reconstruction error (BCE of its own graph under the healthy-trained model); held-out
   healthy (111) vs progressor, MCI, demented: mean ± SD and AUC (error higher in the patient group). Descriptive.
2. Classification exactly as ../gae/decisions_normative.md: latents minus the healthy average, PCA 20 fitted on
   healthy, demented vs MCI vs progressor, 5 x 5 CV, macro AUC, corrected t-test. Baselines: parcel mean + SD
   (covariate-adjusted, the usual bar) and mean + SD without covariate adjustment (like-for-like with these graphs).
3. Figure: K-means k = 4, as before.
Writes outputs/experiments/gae_threshold/deviation.json, classification/, clustering/.

Usage (CPU, a few minutes):
    OMP_NUM_THREADS=4 nice -n 19 .venv/bin/python scripts/experiments/gae_threshold/thr_evaluate.py
"""

import json

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

from common import GROUPS, OUTPUT_DIR, PERCENT, healthy_split, load_cohort, run_name
import classify  # noqa: E402  (../gae)
import features  # noqa: E402  (../gae)
import plot_clusters  # noqa: E402  (../gae)

N_COMPONENTS = 20


def load(run, subjects):
    saved = np.load(OUTPUT_DIR / run / 'embeddings.npz')
    assert list(saved['subjects']) == list(subjects), f'{run}: subjects differ from the cohort order'
    return saved['z'], saved['error']


def deviation(error, labels, held_out):
    out = {'held_out_healthy': {'n': len(held_out), 'mean': float(error[held_out].mean()),
                                'sd': float(error[held_out].std())}}
    for g in [1, 2, 3]:
        group = np.flatnonzero(labels == g)
        y = np.r_[np.zeros(len(held_out)), np.ones(len(group))]
        out[GROUPS[g]] = {'n': len(group), 'mean': float(error[group].mean()), 'sd': float(error[group].std()),
                          'auc_vs_held_out_healthy': float(roc_auc_score(y, np.r_[error[held_out], error[group]]))}
    return out


def main():
    subjects, labels, covariates, _ = load_cohort()
    healthy = np.flatnonzero(labels == 0)
    _, held_out = healthy_split(labels, covariates)
    runs = {name: load(run_name(shuffled, layers), subjects)
            for name, shuffled, layers in [('gae', False, 1), ('gae_shuffled', True, 1), ('gae_2layer', False, 2)]}
    report = {name: deviation(error, labels, held_out) for name, (_, error) in runs.items()}
    primary = np.load(OUTPUT_DIR / run_name(False, 1) / 'embeddings.npz')
    if 'error_edges' in primary:                               # diagnostics: where does the deviation come from?
        report['gae_edges_only'] = deviation(primary['error_edges'], labels, held_out)
        report['gae_nonedges_only'] = deviation(primary['error_nonedges'], labels, held_out)
    tree = pd.read_csv(OUTPUT_DIR / 'graph_stats.csv').tree_edges_added.values
    report['gae_error_vs_tree_edges_spearman'] = {
        'all': round(float(spearmanr(runs['gae'][1], tree)[0]), 3),
        'held_out_healthy': round(float(spearmanr(runs['gae'][1][held_out], tree[held_out])[0]), 3)}
    (OUTPUT_DIR / 'deviation.json').write_text(json.dumps(report, indent=1))
    print(json.dumps(report, indent=1))

    reps = {name: features.deviation_pca(z, N_COMPONENTS, healthy) for name, (z, _) in runs.items()}
    reps['mean_sd'] = features.pca(features.mean_sd(subjects, covariates, healthy), N_COMPONENTS, healthy)
    no_covariates = np.zeros((len(subjects), 0))
    reps['mean_sd_unadjusted'] = features.pca(features.mean_sd(subjects, no_covariates, healthy), N_COMPONENTS, healthy)
    classify.evaluate(reps, subjects, labels, covariates, OUTPUT_DIR / 'classification')
    plot_clusters.plot({k: reps[k] for k in ['gae', 'mean_sd', 'gae_shuffled']}, labels, OUTPUT_DIR / 'clustering', '',
                       f'Graph autoencoder, {PERCENT}% strongest connections + spanning tree (healthy-trained, 1 layer, PCA 20)')


if __name__ == '__main__':
    main()
