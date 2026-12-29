"""A small graph convolutional network in plain PyTorch, and the four graph variants of decisions_exp.md.

A graph is an edge list (src, dst) plus GCN weights norm = 1 / sqrt(deg_src * deg_dst), with self-loops,
i.e. the entries of D^-1/2 (A + I) D^-1/2. Graphs of a batch are stacked by offsetting node indices.
"""

import numpy as np
import torch
from torch import nn

N_PARCELS = 1908


def normalised_edges(neighbours):
    """kNN lists (parcels, k) -> symmetric (union) edge list with self-loops and GCN weights."""
    n, k = neighbours.shape
    src = np.repeat(np.arange(n), k)
    dst = neighbours.ravel().astype(np.int64)
    pairs = np.unique(np.r_[src * n + dst, dst * n + src, np.arange(n) * (n + 1)])   # union + self-loops
    src, dst = pairs // n, pairs % n
    degree = np.bincount(src, minlength=n).astype(np.float32)
    return src, dst, 1 / np.sqrt(degree[src] * degree[dst])


def identity_edges(n=N_PARCELS):
    nodes = np.arange(n)
    return nodes, nodes, np.ones(n, np.float32)


def shuffled(neighbours, rng):
    """Same graph, node identities permuted: edge (i, j) becomes (p[i], p[j])."""
    p = rng.permutation(len(neighbours))
    out = np.empty_like(neighbours)
    out[p] = p[neighbours]
    return out


def population(neighbours, k):
    """One graph: for each parcel, the k partners chosen most often across the given subjects."""
    n = neighbours.shape[1]
    flat = (np.arange(n)[None, :, None] * n + neighbours.astype(np.int64)).ravel()
    counts = np.bincount(flat, minlength=n * n).reshape(n, n)
    np.fill_diagonal(counts, -1)
    return np.argpartition(-counts, k, axis=1)[:, :k]


class GCNLayer(nn.Module):
    def __init__(self, n_in, n_out):
        super().__init__()
        self.linear = nn.Linear(n_in, n_out)

    def forward(self, x, src, dst, norm):
        h = self.linear.weight @ x.T                                     # (out, nodes), bias added after
        out = torch.zeros_like(h).index_add_(1, dst, h[:, src] * norm)
        return out.T + self.linear.bias


class GCN(nn.Module):
    """GCNConv(1->16) -> ReLU -> dropout -> GCNConv(16->16) -> ReLU -> mean+max readout -> Linear(32->1)."""

    def __init__(self, n_features=1, hidden=16, dropout=0.5):
        super().__init__()
        self.conv1, self.conv2 = GCNLayer(n_features, hidden), GCNLayer(hidden, hidden)
        self.dropout = nn.Dropout(dropout)
        self.head = nn.Linear(2 * hidden, 1)

    def forward(self, x, src, dst, norm, n_graphs):
        h = self.dropout(torch.relu(self.conv1(x, src, dst, norm)))
        h = torch.relu(self.conv2(h, src, dst, norm)).reshape(n_graphs, -1, h.shape[1])
        return self.head(torch.cat([h.mean(1), h.amax(1)], 1)).squeeze(1)


def batch_graphs(graphs, index, device):
    """Stack the graphs of the given subjects into one big graph (node offsets n * position)."""
    src, dst, norm = [], [], []
    for position, s in enumerate(index):
        g_src, g_dst, g_norm = graphs[s]
        src.append(g_src + position * N_PARCELS)
        dst.append(g_dst + position * N_PARCELS)
        norm.append(g_norm)
    return torch.cat(src), torch.cat(dst), torch.cat(norm)


def to_device(edges, device):
    src, dst, norm = edges
    return (torch.as_tensor(src, device=device), torch.as_tensor(dst, device=device),
            torch.as_tensor(norm, dtype=torch.float32, device=device))
