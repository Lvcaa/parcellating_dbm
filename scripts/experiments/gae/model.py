"""Graph autoencoder (Kipf & Welling, 2016) on per-subject parcel graphs, in plain PyTorch.

Encoder: a learned parcel embedding, the same for every subject (so subjects differ only through their graph)
-> GCN layers, ReLU + dropout between them, last layer linear -> node latents Z (parcels x latent).
Decoder: logit of edge (i, j) = z_i . z_j.

GCNLayer, normalised_edges and shuffled are copied from scripts/experiments/gcn/model.py, so the frozen GCN
experiment stays untouched.
"""

import numpy as np
import torch
from torch import nn

from data import N_PARCELS


def normalised_edges(neighbours):
    """kNN lists (parcels, k) -> symmetric (union) edge list with self-loops and GCN weights."""
    n, k = neighbours.shape
    src = np.repeat(np.arange(n), k)
    dst = neighbours.ravel().astype(np.int64)
    pairs = np.unique(np.r_[src * n + dst, dst * n + src, np.arange(n) * (n + 1)])   # union + self-loops
    src, dst = pairs // n, pairs % n
    degree = np.bincount(src, minlength=n).astype(np.float32)
    return src, dst, 1 / np.sqrt(degree[src] * degree[dst])


def shuffled(neighbours, rng):
    """Same graph, node identities permuted: edge (i, j) becomes (p[i], p[j])."""
    p = rng.permutation(len(neighbours))
    out = np.empty_like(neighbours)
    out[p] = p[neighbours]
    return out


def prepare(neighbours, device):
    """One subject's graph on device: message-passing edges (src, dst, norm) and target edges (i < j)."""
    src, dst, norm = normalised_edges(neighbours)
    target = src < dst                                              # each undirected edge once, no self-loops
    as_long = lambda a: torch.as_tensor(a, dtype=torch.long, device=device)
    return (as_long(src), as_long(dst), torch.as_tensor(norm, device=device),
            as_long(src[target]), as_long(dst[target]))


def batch(graphs, index):
    """Stack the given subjects' graphs into one big graph (node indices offset by N_PARCELS per position)."""
    src, dst, norm, pos_a, pos_b = [], [], [], [], []
    for position, s in enumerate(index):
        g_src, g_dst, g_norm, g_a, g_b = graphs[s]
        offset = position * N_PARCELS
        src.append(g_src + offset)
        dst.append(g_dst + offset)
        norm.append(g_norm)
        pos_a.append(g_a + offset)
        pos_b.append(g_b + offset)
    return [torch.cat(x) for x in (src, dst, norm, pos_a, pos_b)]


class GCNLayer(nn.Module):
    def __init__(self, n_in, n_out):
        super().__init__()
        self.linear = nn.Linear(n_in, n_out)

    def forward(self, x, src, dst, norm):
        h = self.linear.weight @ x.T                                     # (out, nodes), bias added after
        out = torch.zeros_like(h).index_add_(1, dst, h[:, src] * norm)
        return out.T + self.linear.bias


class GAE(nn.Module):
    """layers=2: GCN(16->32) -> ReLU -> dropout -> GCN(32->16). layers=1: GCN(16->16), a linear encoder."""

    def __init__(self, layers=2, n_features=16, hidden=32, latent=16, dropout=0.3):
        super().__init__()
        self.parcels = nn.Embedding(N_PARCELS, n_features)
        sizes = [n_features] + [hidden] * (layers - 1) + [latent]
        self.convs = nn.ModuleList(GCNLayer(a, b) for a, b in zip(sizes[:-1], sizes[1:]))
        self.dropout = nn.Dropout(dropout)

    def encode(self, src, dst, norm, n_graphs):
        h = self.parcels.weight.repeat(n_graphs, 1)
        for i, conv in enumerate(self.convs):
            if i > 0:
                h = self.dropout(torch.relu(h))
            h = conv(h, src, dst, norm)
        return h                    # last layer linear: latents may point in opposite directions (negative logits)

    @staticmethod
    def decode(z, a, b):
        return (z[a] * z[b]).sum(1)
