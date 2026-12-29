"""Classification, cluster figure and reconstruction comparison for the attention autoencoder (decisions.md).

For each feature set: the 20-number code of the hybrid attention autoencoder (primary; pure attention reported
as secondary) vs PCA 20 of the same normative features (the best linear
autoencoder, fitted on healthy) vs the shuffled control; parcel mean + SD (PCA 20) kept as the reference from
../gae. Same classifier, folds, AUC and corrected t-test as ../gae/decisions_normative.md. Writes
outputs/experiments/attention_ae/classification_<features>/, clustering/clusters_<features>.png and
reconstruction.json (held-out healthy: attention autoencoder vs PCA 20 fitted on the same 440).

Usage (CPU, a few minutes):
    OMP_NUM_THREADS=4 nice -n 19 .venv/bin/python scripts/experiments/attention_ae/ae_evaluate.py
"""

import json

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA

from common import CODE_SIZE, FEATURE_SETS, OUTPUT_DIR, healthy_split, load_cohort, load_features, run_name
import classify  # noqa: E402  (../gae, path set by common)
import features as gae_features  # noqa: E402  (../gae)
import plot_clusters  # noqa: E402  (../gae)

STYLE = {'attention': ('Attention AE (hybrid)', '#257de0'), 'pca': ('PCA, same features', '#f47230'),
         'attention_shuffled': ('Shuffled control', '#8c8c8c')}
COMPARISONS = [('attention', 'pca'), ('attention', 'attention_shuffled')]


def codes(run, subjects):
    saved = np.load(OUTPUT_DIR / run / 'codes.npz')
    assert list(saved['subjects']) == list(subjects), f'{run}: subjects differ from the cohort order'
    return saved['code']


def pca_heldout_loss(x, fit, val):
    """Mean squared reconstruction error on held-out healthy of PCA 20 fitted on the training healthy."""
    flat = x.reshape(len(x), -1)
    pca = PCA(CODE_SIZE, random_state=0).fit(flat[fit])
    return float(((pca.inverse_transform(pca.transform(flat[val])) - flat[val]) ** 2).mean())


def main():
    subjects, labels, covariates, _ = load_cohort()
    healthy = np.flatnonzero(labels == 0)
    fit, val = healthy_split(labels, covariates)
    mean_sd = gae_features.pca(gae_features.mean_sd(subjects, covariates, healthy), CODE_SIZE, healthy)
    reconstruction = {}
    for feature_set in FEATURE_SETS:
        x = load_features(feature_set, subjects, covariates, healthy)
        reps = {'attention': codes(run_name(feature_set, False), subjects),               # hybrid, primary
                'attention_shuffled': codes(run_name(feature_set, True), subjects),
                'attention_pure': codes(run_name(feature_set, False, linear_path=False), subjects),
                'pca': gae_features.pca(x.reshape(len(x), -1), CODE_SIZE, healthy),
                'mean_sd': mean_sd}
        classify.evaluate(reps, subjects, labels, covariates, OUTPUT_DIR / f'classification_{feature_set}', COMPARISONS)
        plot_clusters.plot({k: reps[k] for k in STYLE}, labels, OUTPUT_DIR / 'clustering', f'_{feature_set}',
                           f'Attention autoencoder ({feature_set}, trained on healthy, 20-number code)',
                           style=STYLE, main='attention')
        best = lambda run: round(float(pd.read_csv(OUTPUT_DIR / run / 'history.csv').val_loss.min()), 4)
        reconstruction[feature_set] = {'hybrid_val_loss': best(run_name(feature_set, False)),
                                       'pure_val_loss': best(run_name(feature_set, False, linear_path=False)),
                                       'pca20_val_loss': round(pca_heldout_loss(x, fit, val), 4)}
    (OUTPUT_DIR / 'reconstruction.json').write_text(json.dumps(reconstruction, indent=1))
    print(json.dumps(reconstruction, indent=1))


if __name__ == '__main__':
    main()
