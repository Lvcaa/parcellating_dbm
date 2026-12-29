"""Test A of decisions.md: does averaging each parcel with its anatomical neighbours help classification?

x' = S^h x with S = D^-1/2 (A + I) D^-1/2 applied over parcels to the normative parcel features, then PCA 20
(fitted on healthy). No learning: any GNN on this graph contains this operation.
    mean_sd, mean_sd_adj1 (primary), mean_sd_rewired1 (control), mean_sd_adj2, quantiles, quantiles_adj1 (secondary)
Writes outputs/experiments/graph_information/propagation/ (report.json with claim_A, folds.csv, predictions.csv).

Usage (CPU, a few minutes; needs adjacency.py first):
    OMP_NUM_THREADS=4 nice -n 19 .venv/bin/python scripts/experiments/graph_information/propagate.py
"""

import json

import numpy as np
import scipy.sparse as sp

import shared
from adjacency import ADJACENCY_FILE
from shared import OUTPUT_DIR, evaluate, load_cohort, normative, pca

COMPARISONS = [('mean_sd_adj1', 'mean_sd'), ('mean_sd_adj1', 'mean_sd_rewired1'),
               ('mean_sd_adj2', 'mean_sd'), ('quantiles_adj1', 'quantiles')]
PRIMARY = COMPARISONS[:2]


def operator(edges, n):
    """D^-1/2 (A + I) D^-1/2, sparse (n, n)."""
    a = sp.coo_matrix((np.ones(len(edges)), (edges[:, 0], edges[:, 1])), shape=(n, n))
    a = (a + a.T + sp.identity(n)).tocsr()
    d = 1 / np.sqrt(np.asarray(a.sum(1)).ravel())
    return sp.diags(d) @ a @ sp.diags(d)


def propagate(x, s, hops):
    """x (subjects, parcels, q) -> S^hops applied over the parcel axis."""
    n, p, q = x.shape
    flat = x.transpose(1, 0, 2).reshape(p, -1)
    for _ in range(hops):
        flat = s @ flat
    return flat.reshape(p, n, q).transpose(1, 0, 2)


def main():
    subjects, labels, covariates, _ = load_cohort()
    healthy = np.flatnonzero(labels == 0)
    graph = np.load(ADJACENCY_FILE)
    n_parcels = 1908
    adj, rewired = operator(graph['edges'], n_parcels), operator(graph['rewired_edges'], n_parcels)

    mean_sd = shared.gae_features.mean_sd(subjects, covariates, healthy)          # (n, 2 * parcels): means, SDs
    mean_sd = mean_sd.reshape(len(subjects), 2, n_parcels).transpose(0, 2, 1)       # (n, parcels, 2)
    saved = np.load(shared.QUANTILES_FILE)
    assert list(saved['subjects']) == list(subjects)
    quantiles = normative(saved['features'][:, :, :9], covariates, healthy).reshape(len(subjects), n_parcels, 9)

    def rep(x):
        return pca(x.reshape(len(x), -1), healthy)
    reps = {'mean_sd': rep(mean_sd), 'mean_sd_adj1': rep(propagate(mean_sd, adj, 1)),
            'mean_sd_rewired1': rep(propagate(mean_sd, rewired, 1)), 'mean_sd_adj2': rep(propagate(mean_sd, adj, 2)),
            'quantiles': rep(quantiles), 'quantiles_adj1': rep(propagate(quantiles, adj, 1))}
    out = OUTPUT_DIR / 'propagation'
    evaluate(reps, subjects, labels, covariates, out, COMPARISONS)

    report = json.loads((out / 'report.json').read_text())
    report.pop('positive_claim')                                     # the gae rule, not this test's
    paired = report['paired_auc']
    report['claim_A'] = all(paired[f'{a}_vs_{b}']['mean_diff'] > 0 and paired[f'{a}_vs_{b}']['p'] < 0.05
                            for a, b in PRIMARY)
    (out / 'report.json').write_text(json.dumps(report, indent=2, default=float))
    print('AUC', {k: v['auc_macro'] for k, v in report['mean'].items()})
    print(json.dumps(paired, indent=1), '\nclaim_A', report['claim_A'])


if __name__ == '__main__':
    main()
