"""Features, patient classification and cluster figure for the sharpened runs, exactly as ../gae (decisions.md).

Features: latents minus the healthy average, flattened, PCA 20 fitted on the 551 healthy. Compared with parcel
mean + SD (healthy-fitted) and the shuffled-graph run at the primary tau; the other taus are sensitivity only.
Writes outputs/experiments/gae_sharpened/classification/ and clustering/.

Usage (CPU, a few minutes):
    OMP_NUM_THREADS=4 nice -n 19 .venv/bin/python scripts/experiments/gae_sharpened/sharp_evaluate.py
"""

import numpy as np

from common import OUTPUT_DIR, PRIMARY_TAU, TAU_FACTORS, load_cohort, run_name   # first: puts ../gae on the path
import classify  # noqa: E402  (../gae)
import features  # noqa: E402  (../gae)
import plot_clusters  # noqa: E402  (../gae)

N_COMPONENTS = 20


def latents(run, subjects):
    saved = np.load(OUTPUT_DIR / run / 'embeddings.npz')
    assert list(saved['subjects']) == list(subjects), f'{run}: subjects differ from the cohort order'
    return saved['z']


def main():
    subjects, labels, covariates, _ = load_cohort()
    healthy = np.flatnonzero(labels == 0)
    space = lambda run: features.deviation_pca(latents(run, subjects), N_COMPONENTS, healthy)
    reps = {'gae': space(run_name('own', PRIMARY_TAU)), 'gae_shuffled': space(run_name('shuffled', PRIMARY_TAU)),
            'mean_sd': features.pca(features.mean_sd(subjects, covariates, healthy), N_COMPONENTS, healthy)}
    for factor in TAU_FACTORS:
        if factor != PRIMARY_TAU:
            reps[f'gae_tau{factor}'] = space(run_name('own', factor))
    classify.evaluate(reps, subjects, labels, covariates, OUTPUT_DIR / 'classification')
    plot_clusters.plot({k: reps[k] for k in ['gae', 'mean_sd', 'gae_shuffled']}, labels, OUTPUT_DIR / 'clustering', '',
                       f'Sharpened dense graph autoencoder (trained on healthy, tau = {PRIMARY_TAU} sigma, PCA 20)')


if __name__ == '__main__':
    main()
