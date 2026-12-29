"""Graph autoencoder on dense sharpened graphs (one 1908 x 1908 weighted graph per subject), in plain PyTorch.

Graph: w_ij = exp(-r_ij / tau), r = covariate-adjusted W1 (residuals.py). Every weight is positive, the graph is
fully connected, and a small tau concentrates each parcel's weight on its most unusually-alike partners
(a soft kNN). The diagonal, exp(0) = 1, is the self-loop. GCN normalisation D^-1/2 W D^-1/2.
Encoder and decoder as in ../gae/model.py: shared learned parcel embedding -> GCN layers (ReLU + dropout between,
last layer linear) -> latents Z; decoder Z Z^T, here a regression target (standardised residuals), not edges.
"""

import torch
from torch import nn

from common import N_PARCELS


def normalised_adjacency(r, tau):
    """r: (batch, parcels, parcels) residual W1 -> D^-1/2 exp(-r / tau) D^-1/2. No gradient needed."""
    w = torch.exp(-r / tau)
    scale = torch.rsqrt(w.sum(-1))
    return w * scale[:, :, None] * scale[:, None, :]


def effective_neighbours(r, tau):
    """Per parcel, 1 / sum(p^2) of its row-normalised weights to other parcels: about k for a k-neighbour graph."""
    w = torch.exp(-r / tau)
    w = w - torch.diag_embed(torch.diagonal(w, dim1=1, dim2=2))
    p = w / w.sum(-1, keepdim=True)
    return 1 / (p ** 2).sum(-1)


class DenseGCNLayer(nn.Module):
    def __init__(self, n_in, n_out):
        super().__init__()
        self.weight = nn.Linear(n_in, n_out, bias=False)
        self.bias = nn.Parameter(torch.zeros(n_out))

    def forward(self, h, adjacency):
        return adjacency @ self.weight(h) + self.bias                 # average transformed neighbours


class DenseGAE(nn.Module):
    """layers=2: GCN(16->32) -> ReLU -> dropout -> GCN(32->16); layers=1: GCN(16->16)."""

    def __init__(self, layers=2, n_features=16, hidden=32, latent=16, dropout=0.3, decoder_bias=False):
        super().__init__()
        self.parcels = nn.Embedding(N_PARCELS, n_features)              # same input for every subject
        # decoder_bias: one learned number added to every logit, so a sparse graph's base rate (e.g. 10% edges) can be
        # represented; a plain dot product of many vectors averages about 0, i.e. about 50% (../gae_threshold).
        self.offset = nn.Parameter(torch.zeros(())) if decoder_bias else None
        sizes = [n_features] + [hidden] * (layers - 1) + [latent]
        self.convs = nn.ModuleList(DenseGCNLayer(a, b) for a, b in zip(sizes[:-1], sizes[1:]))
        self.dropout = nn.Dropout(dropout)

    def encode(self, adjacency):
        h = self.parcels.weight.expand(len(adjacency), -1, -1)
        for i, conv in enumerate(self.convs):
            if i > 0:
                h = self.dropout(torch.relu(h))
            h = conv(h, adjacency)
        return h

    def decode(self, z):
        logits = z @ z.transpose(1, 2)
        return logits if self.offset is None else logits + self.offset
