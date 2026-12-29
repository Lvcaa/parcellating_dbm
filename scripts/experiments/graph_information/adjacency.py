"""Anatomical graph of decisions.md (test A, also used by B2): parcels that touch.

Two kept parcels are adjacent if any of their atlas voxels are 26-neighbours. Same graph for every subject.
Also writes the degree-preserving rewired control (double edge swaps, seed 0).
Writes outputs/experiments/graph_information/adjacency.npz with
    edges          (E, 2) parcel rows (order of the voxel files), i < j
    contacts       (E,)   number of touching voxel pairs (26-neighbourhood)
    rewired_edges  (E, 2)

Usage (CPU, about 1 min):
    nice -n 19 .venv/bin/python scripts/experiments/graph_information/adjacency.py
"""

import itertools

import networkx as nx
import nibabel as nib
import numpy as np

from shared import OUTPUT_DIR, PARCELS_DIR, ROOT

ADJACENCY_FILE = OUTPUT_DIR / 'adjacency.npz'


def touching_pairs(rows):
    """rows: atlas volume of parcel rows (-1 outside kept parcels) -> {(i, j): contacts}, i < j."""
    pairs = {}
    # 13 of the 26 offsets: each unordered voxel pair is visited once
    offsets = [o for o in itertools.product((-1, 0, 1), repeat=3) if o > (0, 0, 0)]
    for o in offsets:
        a = rows[tuple(slice(max(0, -d), rows.shape[k] - max(0, d)) for k, d in enumerate(o))]
        b = rows[tuple(slice(max(0, d), rows.shape[k] - max(0, -d)) for k, d in enumerate(o))]
        keep = (a >= 0) & (b >= 0) & (a != b)
        i, j = np.minimum(a[keep], b[keep]), np.maximum(a[keep], b[keep])
        for (p, q), n in zip(*np.unique(np.column_stack([i, j]), axis=0, return_counts=True)):
            pairs[(p, q)] = pairs.get((p, q), 0) + n
    return pairs


def main():
    atlas = np.asarray(nib.load(ROOT / 'atlas_FSL.nii.gz').dataobj).astype(int)
    ids = np.load(PARCELS_DIR / 'sub-0001/sub-0001.npz')['parcel_ids']
    lookup = np.full(atlas.max() + 1, -1)
    lookup[ids] = np.arange(len(ids))
    pairs = touching_pairs(lookup[atlas])
    edges = np.array(sorted(pairs))
    contacts = np.array([pairs[tuple(e)] for e in edges])

    graph = nx.Graph(edges.tolist())
    graph.add_nodes_from(range(len(ids)))
    degree = np.array([graph.degree(n) for n in range(len(ids))])
    nx.double_edge_swap(graph, nswap=10 * len(edges), max_tries=100 * len(edges), seed=0)
    rewired = np.sort(np.array(graph.edges()), axis=1)
    assert (np.array([graph.degree(n) for n in range(len(ids))]) == degree).all()

    np.savez_compressed(ADJACENCY_FILE, edges=edges, contacts=contacts, rewired_edges=rewired)
    overlap = len(set(map(tuple, edges)) & set(map(tuple, rewired))) / len(edges)
    print(f'{len(ids)} parcels, {len(edges)} edges, degree median {np.median(degree):.0f} '
          f'(min {degree.min()}, max {degree.max()}), isolated {int((degree == 0).sum())}, '
          f'connected components {nx.number_connected_components(nx.Graph(edges.tolist()))}; '
          f'rewired keeps {overlap:.1%} of edges')


if __name__ == '__main__':
    main()
