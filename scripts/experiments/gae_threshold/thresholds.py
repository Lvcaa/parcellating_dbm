"""Per subject: binary graph of the KEEP (env, default 50%) strongest connections, kept as one connected component.

Input: each subject's raw centred similarity exp(-W1) (no covariate adjustment). Edges: pairs at or above the
subject's own (1 - KEEP) quantile of similarity (proportional threshold: same density for everyone), united with the maximum
spanning tree of the similarity (minimum spanning tree of W1), which guarantees a single connected component.
Writes outputs/experiments/gae_threshold/
    adjacency.npy     bool (subjects, parcels, parcels), symmetric, diagonal False
    graph_stats.csv   per subject: components and isolated parcels before the tree, tree edges added, density

Usage (CPU, 8 worker processes, about 5 min):
    nice -n 19 ionice -c3 .venv/bin/python scripts/experiments/gae_threshold/thresholds.py
"""

import time
from concurrent.futures import ProcessPoolExecutor

import h5py
import numpy as np
import pandas as pd
from scipy.sparse.csgraph import connected_components, minimum_spanning_tree

from common import ADJACENCY, KEEP, N_PARCELS, OUTPUT_DIR, SIMILARITIES, load_cohort


def graph(similarity):
    s = similarity.astype(np.float64)
    upper = np.triu_indices(N_PARCELS, 1)
    cut = np.quantile(s[upper], 1 - KEEP)
    a = s >= cut
    np.fill_diagonal(a, False)
    components, _ = connected_components(a, directed=False)
    isolated = int((a.sum(1) == 0).sum())
    w1 = -np.log(np.clip(s, 1e-12, 1))                 # distance; strongest similarity = shortest edge
    np.fill_diagonal(w1, 0)
    tree = minimum_spanning_tree(np.maximum(w1, 1e-9) * ~np.eye(N_PARCELS, dtype=bool)).toarray() > 0
    tree |= tree.T
    added = int((tree & ~a).sum() // 2)
    a |= tree
    assert connected_components(a, directed=False)[0] == 1
    return a, {'components_before': components, 'isolated_before': isolated, 'tree_edges_added': added,
               'density': float(a[upper].mean())}


def main():
    subjects, _, _, stack = load_cohort()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    out = np.lib.format.open_memmap(ADJACENCY, mode='w+', dtype=bool, shape=(len(subjects), N_PARCELS, N_PARCELS))
    stats, tic = [], time.time()
    with h5py.File(SIMILARITIES / 'similarities.mat', 'r') as file, ProcessPoolExecutor(8) as pool:
        data = file['similarity_matrices']
        for start in range(0, len(subjects), 16):
            rows = range(start, min(start + 16, len(subjects)))
            for i, (a, info) in zip(rows, pool.map(graph, [data[stack[i]] for i in rows])):
                out[i] = a
                stats.append({'subject': subjects[i], **info})
            print(f'{rows[-1] + 1}/{len(subjects)} subjects ({time.time() - tic:.0f}s)', flush=True)
    out.flush()
    stats = pd.DataFrame(stats)
    stats.to_csv(OUTPUT_DIR / 'graph_stats.csv', index=False)
    print(stats.describe().round(4).to_string(), flush=True)


if __name__ == '__main__':
    main()
