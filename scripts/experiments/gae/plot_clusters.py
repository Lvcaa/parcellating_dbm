"""How well separated are the K-means clusters (no labels), and how do they line up with diagnosis? Post hoc, descriptive.

Internal quality on the full cohort (PCA 20): silhouette (-1..1; about 0 = no real clusters), Calinski-Harabasz
(higher = better), Davies-Bouldin (lower = better), for k = 2..8. Saves
outputs/experiments/gae/clustering/clusters.png and internal_quality.csv (with --prefix healthy_:
clusters_healthy.png, internal_quality_healthy.csv).

Usage:
    OMP_NUM_THREADS=4 nice -n 19 .venv/bin/python scripts/experiments/gae/plot_clusters.py
    OMP_NUM_THREADS=4 nice -n 19 .venv/bin/python scripts/experiments/gae/plot_clusters.py --prefix healthy_
"""

import argparse

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import calinski_harabasz_score, davies_bouldin_score, silhouette_score

import features
from data import GROUPS, OUTPUT_DIR, load_cohort

N_COMPONENTS, KS = 20, range(2, 9)
CLUSTER_COLOURS = ['#257de0', '#f47230', '#00b894', '#f2a600']      # validated categorical slots 1-4
GROUP_NAMES = ['Healthy', 'Progressor', 'MCI', 'Demented']
REP_STYLE = {'gae': ('Autoencoder', '#257de0'), 'mean_sd': ('Mean+SD', '#f47230'),
             'gae_shuffled': ('Shuffled control', '#8c8c8c')}


def internal_quality(reps):
    rows = []
    for name, x in reps.items():
        for k in KS:
            clusters = KMeans(k, n_init=10, random_state=0).fit_predict(x)
            rows.append({'representation': name, 'k': k, 'silhouette': silhouette_score(x, clusters),
                         'calinski_harabasz': calinski_harabasz_score(x, clusters),
                         'davies_bouldin': davies_bouldin_score(x, clusters)})
    return pd.DataFrame(rows)


def ordered_clusters(x, y, k=4):
    """K-means, clusters renumbered by their share of demented subjects (C1 = most demented-like)."""
    clusters = KMeans(k, n_init=10, random_state=0).fit_predict(x)
    demented_share = [np.mean(y[clusters == c] == 3) for c in range(k)]
    rank = np.argsort(np.argsort(demented_share)[::-1])
    return rank[clusters]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--prefix', default='', help="'healthy_': healthy-trained runs, PCA axes fitted on healthy")
    args = parser.parse_args()
    subjects, y, covariates, _ = load_cohort()
    reference = np.flatnonzero(y == 0) if args.prefix else None
    load = lambda graph: features.load_latents(f'{args.prefix}{graph}_2layer_seed0', subjects)
    gae = features.deviation_pca(load('own'), N_COMPONENTS, reference)
    reps = {'gae': gae,
            'mean_sd': features.pca(features.mean_sd(subjects, covariates, reference), N_COMPONENTS, reference),
            'gae_shuffled': features.deviation_pca(load('shuffled'), N_COMPONENTS, reference)}
    suffix = f'_{args.prefix.rstrip("_")}' if args.prefix else ''
    trained = 'trained on healthy only, PCA axes from healthy' if args.prefix else 'trained on everyone'
    plot(reps, y, OUTPUT_DIR / 'clustering', suffix, f'Autoencoder ({trained}; centred kNN, PCA {N_COMPONENTS})')


def plot(reps, y, out, suffix, description, style=REP_STYLE, main='gae', k=4, cohort='full cohort'):
    """reps: {name: (subjects x components)} for the names in style ({name: (label, colour)}); the K-means panels
    use reps[main] with k clusters; y may hold any subset of the groups (e.g. patients only). Writes
    clusters<suffix>.png and internal_quality<suffix>.csv in out."""
    quality = internal_quality(reps)
    out.mkdir(parents=True, exist_ok=True)
    quality.round(4).to_csv(out / f'internal_quality{suffix}.csv', index=False)
    print(quality[quality.k == k].round(3).to_string(index=False))

    gae = reps[main]
    clusters = ordered_clusters(gae, y, k)
    groups = sorted(set(y.tolist()))
    plt.rcParams.update({'font.size': 9, 'axes.spines.top': False, 'axes.spines.right': False,
                         'axes.edgecolor': '#9c9c9c', 'axes.grid': True, 'grid.color': '#eeeeee'})
    fig, ax = plt.subplots(2, 2, figsize=(11, 9))

    # A: silhouette vs k
    a = ax[0, 0]
    ends = quality[quality.k == max(KS)].set_index('representation').silhouette
    offset = {name: 10 * (rank - 1) for rank, name in enumerate(ends.sort_values().index)}   # labels 10 pt apart
    for name, (label, colour) in style.items():
        q = quality[quality.representation == name]
        a.plot(q.k, q.silhouette, color=colour, lw=2, marker='o', ms=5)
        a.annotate(label, (q.k.iloc[-1], q.silhouette.iloc[-1]), xytext=(6, offset[name]), textcoords='offset points',
                   va='center', color='#333333')
    a.axhline(0, color='#9c9c9c', lw=1)
    a.set(xlabel='k (number of clusters)', ylabel='Silhouette (no labels used)', xlim=(1.7, 9.6),
          title='A  How well K-means separates its own clusters')

    # B, C: first two principal components of the autoencoder space
    for panel, colours, labels, title in [
            (ax[0, 1], [CLUSTER_COLOURS[c] for c in clusters], clusters, 'B  Autoencoder space, by K-means cluster'),
            (ax[1, 0], [plt.cm.Purples(.35 + .2 * g) for g in y], y, 'C  Same space, by diagnosis')]:
        panel.scatter(gae[:, 0], gae[:, 1], c=colours, s=12, alpha=.75, edgecolors='white', linewidths=.4)
        panel.set(xlabel='PC1', ylabel='PC2', title=title)
    ax[0, 1].legend(handles=[plt.Line2D([], [], ls='', marker='o', color=c, label=f'C{i + 1} (n={np.sum(clusters == i)})')
                             for i, c in enumerate(CLUSTER_COLOURS[:k])], frameon=False, title='C1 = most demented-like')
    ax[1, 0].legend(handles=[plt.Line2D([], [], ls='', marker='o', color=plt.cm.Purples(.35 + .2 * g),
                                        label=f'{GROUP_NAMES[g]} (n={np.sum(y == g)})') for g in groups],
                    frameon=False)

    # D: share of each diagnosis in each cluster
    share = pd.crosstab(y, clusters, normalize='index').values * 100
    d = ax[1, 1]
    d.imshow(share, cmap='Blues', vmin=0, vmax=60)
    for i in range(share.shape[0]):
        for j in range(share.shape[1]):
            d.text(j, i, f'{share[i, j]:.0f}%', ha='center', va='center',
                   color='white' if share[i, j] > 35 else '#222222')
    d.set(xticks=range(k), xticklabels=[f'C{j + 1}' for j in range(k)], yticks=range(len(groups)),
          yticklabels=[GROUP_NAMES[g] for g in groups],
          title='D  Share of each group in each cluster (rows sum to 100%)')
    d.grid(False)

    sil = quality[(quality.representation == main) & (quality.k == k)].silhouette.item()
    fig.suptitle(f'{description}, {cohort}, K-means k = {k}: '
                 f'silhouette {sil:.3f}. Post hoc, descriptive', fontsize=10)
    fig.tight_layout()
    fig.savefig(out / f'clusters{suffix}.png', dpi=150)
    print(f'saved {out / f"clusters{suffix}.png"}')


if __name__ == '__main__':
    main()
