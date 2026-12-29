"""Test B2 of decisions.md: boundary edges, information the two parcel distributions do not contain.

For every touching parcel pair: mean |log-J(voxel in a) - log-J(voxel in b)| over face-adjacent voxel pairs across
their shared boundary (pairs of the 26-neighbour graph with no face contact are dropped, same for every subject).
Control boundary_from_nodes: |mean_a - mean_b| on the same edges. Edges normative (fitted on healthy), PCA 20.
Writes outputs/experiments/graph_information/boundary/ (edges.npz, report.json with claim_B2, folds, predictions).

Usage (CPU, about 5-10 min; needs adjacency.py first):
    OMP_NUM_THREADS=4 nice -n 19 .venv/bin/python scripts/experiments/graph_information/boundary.py
"""

import json

import numpy as np

from adjacency import ADJACENCY_FILE
from shared import (OUTPUT_DIR, evaluate, kept_voxels, load_cohort, load_values, normative, pca, per_subject,
                    reference_features)

COMPARISONS = [('mean_sd_plus_boundary', 'mean_sd'), ('mean_sd_plus_boundary', 'mean_sd_plus_boundary_from_nodes'),
               ('boundary', 'boundary_from_nodes')]
PRIMARY = COMPARISONS[:2]


def face_pairs(edges):
    """Face-adjacent voxel pairs in different kept parcels: indices into the values vector of the voxel files
    (a, b) and the row of `edges` each pair belongs to. Returns a, b, edge, and the edges that have any pair."""
    voxels, rows, image = kept_voxels()
    position = np.full(np.prod(image.shape), -1)
    position[voxels] = np.arange(len(voxels))
    row = np.full(np.prod(image.shape), -1)
    row[voxels] = rows
    position, row = position.reshape(image.shape), row.reshape(image.shape)

    edge_index = {tuple(e): k for k, e in enumerate(edges)}
    a_all, b_all, e_all = [], [], []
    for axis in range(3):
        lo = tuple(slice(0, -1) if k == axis else slice(None) for k in range(3))
        hi = tuple(slice(1, None) if k == axis else slice(None) for k in range(3))
        ra, rb = row[lo], row[hi]
        keep = (ra >= 0) & (rb >= 0) & (ra != rb)
        i, j = np.minimum(ra[keep], rb[keep]), np.maximum(ra[keep], rb[keep])
        a_all.append(position[lo][keep])
        b_all.append(position[hi][keep])
        e_all.append(np.array([edge_index[p] for p in zip(i, j)]))
    a, b, e = map(np.concatenate, (a_all, b_all, e_all))
    used = np.unique(e)
    return a, b, np.searchsorted(used, e), used


def main():
    subjects, labels, covariates, _ = load_cohort()
    healthy = np.flatnonzero(labels == 0)
    edges = np.load(ADJACENCY_FILE)['edges']
    a, b, e, used = face_pairs(edges)
    kept_edges = edges[used]
    pairs_per_edge = np.bincount(e)
    print(f'{len(a)} face-adjacent voxel pairs; {len(used)} of {len(edges)} edges have face contact '
          f'(pairs per edge median {np.median(pairs_per_edge):.0f}, min {pairs_per_edge.min()})', flush=True)

    def one(subject):
        values, offsets = load_values(subject)
        jump = np.bincount(e, np.abs(values[a] - values[b])) / pairs_per_edge
        mean = np.add.reduceat(values, offsets[:-1]) / np.diff(offsets)
        return np.stack([jump, np.abs(mean[kept_edges[:, 0]] - mean[kept_edges[:, 1]])])
    raw = per_subject(one, subjects).astype(np.float32)                 # (subjects, 2, edges)
    out = OUTPUT_DIR / 'boundary'
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / 'edges.npz', subjects=subjects, edges=kept_edges, boundary=raw[:, 0],
                        from_nodes=raw[:, 1])
    r = [np.corrcoef(raw[:, 0, k], raw[:, 1, k])[0, 1] for k in range(raw.shape[2])]
    print(f'per edge, across subjects: corr(boundary, from_nodes) median {np.median(r):.2f}', flush=True)

    reps = {'mean_sd': reference_features(subjects, covariates, healthy)['mean_sd']}
    reps['boundary'] = pca(normative(raw[:, 0], covariates, healthy), healthy)
    reps['boundary_from_nodes'] = pca(normative(raw[:, 1], covariates, healthy), healthy)
    reps['mean_sd_plus_boundary'] = np.hstack([reps['mean_sd'], reps['boundary']])
    reps['mean_sd_plus_boundary_from_nodes'] = np.hstack([reps['mean_sd'], reps['boundary_from_nodes']])
    evaluate(reps, subjects, labels, covariates, out, COMPARISONS)

    report = json.loads((out / 'report.json').read_text())
    report.pop('positive_claim')                                     # the gae rule, not this test's
    paired = report['paired_auc']
    report['claim_B2'] = all(paired[f'{x}_vs_{y}']['mean_diff'] > 0 and paired[f'{x}_vs_{y}']['p'] < 0.05
                             for x, y in PRIMARY)
    (out / 'report.json').write_text(json.dumps(report, indent=2, default=float))
    print('AUC', {k: v['auc_macro'] for k, v in report['mean'].items()})
    print(json.dumps(paired, indent=1), '\nclaim_B2', report['claim_B2'])


if __name__ == '__main__':
    main()
