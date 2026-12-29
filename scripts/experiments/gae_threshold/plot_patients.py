"""Cluster figure for the thresholded-graph run restricted to the patients, K-means k = 3 (post hoc).

In the normative design the healthy only define the space (autoencoder trained on them, PCA axes fitted on them);
the three patient groups (progressor, MCI, demented) are what is clustered, as in the classification. Writes
outputs/experiments/gae_threshold/clustering/clusters_patients_k3.png and internal_quality_patients_k3.csv.

Usage (CPU, about a minute):
    OMP_NUM_THREADS=4 nice -n 19 .venv/bin/python scripts/experiments/gae_threshold/plot_patients.py
"""

import numpy as np

from common import OUTPUT_DIR, PERCENT, load_cohort, run_name
import features  # noqa: E402  (../gae)
import plot_clusters  # noqa: E402  (../gae)

N_COMPONENTS = 20


def main():
    subjects, labels, covariates, _ = load_cohort()
    healthy, patients = np.flatnonzero(labels == 0), np.flatnonzero(labels > 0)
    space = lambda shuffled: features.deviation_pca(
        np.load(OUTPUT_DIR / run_name(shuffled, 1) / 'embeddings.npz')['z'], N_COMPONENTS, healthy)
    reps = {'gae': space(False), 'gae_shuffled': space(True),
            'mean_sd': features.pca(features.mean_sd(subjects, covariates, healthy), N_COMPONENTS, healthy)}
    plot_clusters.plot({name: x[patients] for name, x in reps.items()}, labels[patients], OUTPUT_DIR / 'clustering',
                       '_patients_k3', f'GAE, {PERCENT}% threshold + tree (healthy-trained, 1 layer, PCA 20)'
                       , k=3, cohort='patients only')


if __name__ == '__main__':
    main()
