"""Clustering test of decisions_exp.md: K-means (k = 4) on each subject representation, scored against diagnosis.

Writes outputs/experiments/gae/clustering/report.json (balanced draws, decision, full-cohort tables).

Usage (CPU, a few minutes; needs embeddings from train.py for own_2layer_seed0 and shuffled_2layer_seed0):
    nice -n 19 .venv/bin/python scripts/experiments/gae/cluster.py
"""

import json

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score as ari

import features
from data import GROUPS, OUTPUT_DIR, load_cohort

K, N_DRAWS, PER_GROUP, COMPONENTS = len(GROUPS), 100, 73, [20, 50]
SCANNERS = ['reference', 'Biograph', 'Vida', '1.5T']


def balanced_draws(y):
    """The same 100 subsamples (73 per group) for every representation."""
    draws = []
    for d in range(N_DRAWS):
        rng = np.random.default_rng(d)
        draws.append(np.concatenate([rng.choice(np.flatnonzero(y == g), PER_GROUP, replace=False)
                                     for g in range(K)]))
    return draws


def recovery(y, clusters):
    """Share of each group in the cluster matched to it (one-to-one, Hungarian method)."""
    table = pd.crosstab(y, clusters).reindex(index=range(K), columns=range(K), fill_value=0).values
    rows, cols = linear_sum_assignment(-table)
    return table[rows, cols] / table.sum(1)[rows]


def evaluate(x, y, scanner, draws):
    rows = []
    for d, idx in enumerate(draws):
        clusters = KMeans(K, n_init=10, random_state=d).fit_predict(x[idx])
        permuted = np.random.default_rng(1000 + d).permutation(y[idx])
        rows.append({'ari': ari(y[idx], clusters), 'ari_permuted': ari(permuted, clusters),
                     'ari_scanner': ari(scanner[idx], clusters),
                     **dict(zip(GROUPS, recovery(y[idx], clusters)))})
    return pd.DataFrame(rows)


def table(clusters, names):
    """{name: {cluster: count}} with plain keys, for JSON."""
    counts = pd.crosstab(clusters, names)
    return {str(c): {str(k): int(v) for k, v in counts[c].items()} for c in counts.columns}


def full_cohort(x, y, scanner):
    clusters = KMeans(K, n_init=10, random_state=0).fit_predict(x)
    return {'ari': round(ari(y, clusters), 3), 'ari_scanner': round(ari(scanner, clusters), 3),
            'clusters_x_diagnosis': table(clusters, np.array(GROUPS)[y]),
            'clusters_x_scanner': table(clusters, np.array(SCANNERS)[scanner])}


def summary(scores):
    out = {'ari_mean': scores.ari.mean(), 'ari_2.5%': scores.ari.quantile(.025),
           'ari_97.5%': scores.ari.quantile(.975), 'ari_permuted_95%': scores.ari_permuted.quantile(.95),
           'ari_scanner_mean': scores.ari_scanner.mean()}
    out.update({f'recovery_{g}': scores[g].mean() for g in GROUPS})
    return {k: round(float(v), 3) for k, v in out.items()}


def main():
    subjects, y, covariates, _ = load_cohort()
    scanner = (covariates[:, :3] @ [1, 2, 3]).astype(int)
    own = features.load_latents('own_2layer_seed0', subjects)
    shuffled = features.load_latents('shuffled_2layer_seed0', subjects)
    mean_sd = features.mean_sd(subjects, covariates)
    draws = balanced_draws(y)
    report = {}
    for n in COMPONENTS:
        reps = {'gae': features.deviation_pca(own, n), 'gae_shuffled': features.deviation_pca(shuffled, n),
                'mean_sd': features.pca(mean_sd, n), 'gae_avg': features.parcel_average(own)}
        scores = {name: evaluate(x, y, scanner, draws) for name, x in reps.items()}
        wins = {f'gae_beats_{other}': int((scores['gae'].ari > scores[other].ari).sum())
                for other in ['mean_sd', 'gae_shuffled']}
        decision = (min(wins.values()) >= 95
                    and scores['gae'].ari.mean() > scores['gae'].ari_permuted.quantile(.95))
        report[f'pca_{n}'] = {'balanced': {name: summary(s) for name, s in scores.items()},
                              'paired_wins_of_100': wins, 'clusters_effectively': bool(decision),
                              'full_cohort': {name: full_cohort(x, y, scanner) for name, x in reps.items()}}
        print(f'PCA {n}:', json.dumps(report[f'pca_{n}']['balanced'], indent=1), wins,
              'clusters effectively:', decision, flush=True)
    out = OUTPUT_DIR / 'clustering'
    out.mkdir(exist_ok=True)
    (out / 'report.json').write_text(json.dumps(report, indent=2, default=int))
    print(f'saved {out / "report.json"}')


if __name__ == '__main__':
    main()
