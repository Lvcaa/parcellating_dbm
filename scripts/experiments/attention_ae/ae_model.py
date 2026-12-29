"""Perceiver-style attention autoencoder: 1908 parcel tokens -> 4 latent tokens -> a 20-number subject code -> back.

Encoder: token_i = Linear(features_i) + parcel embedding_i. Four learned latent tokens read the parcels through
cross-attention (weights depend on the subject's own values), then one self-attention block among the latents;
flattened and projected to the code c (20). Decoder: c -> four latent tokens; each parcel, queried by its embedding
alone, reads them through cross-attention, and an MLP outputs its features. Pre-norm, residual connections.
The only route from input to output is the 20-number code, so the code must summarise the subject.
linear_path=True adds a linear encoder and decoder alongside (code = attention + linear; output likewise), so the
best linear autoencoder (PCA) is a special case and the attention part can only add to it.
"""

import torch
from torch import nn

from common import CODE_SIZE, N_PARCELS


def mlp(d, dropout):
    return nn.Sequential(nn.Linear(d, 2 * d), nn.GELU(), nn.Dropout(dropout), nn.Linear(2 * d, d))


class CrossBlock(nn.Module):
    """queries <- attention over keys/values, then MLP; both with residual connections."""

    def __init__(self, d, heads, dropout):
        super().__init__()
        self.norm_q, self.norm_kv, self.norm_out = nn.LayerNorm(d), nn.LayerNorm(d), nn.LayerNorm(d)
        self.attention = nn.MultiheadAttention(d, heads, dropout=dropout, batch_first=True)
        self.mlp = mlp(d, dropout)

    def forward(self, queries, keys, need_weights=False):
        kv = self.norm_kv(keys)
        attended, weights = self.attention(self.norm_q(queries), kv, kv, need_weights=need_weights)
        h = queries + attended
        return h + self.mlp(self.norm_out(h)), weights


class AttentionAE(nn.Module):
    def __init__(self, n_features, d=32, n_latents=4, heads=4, dropout=0.1, code_size=CODE_SIZE, linear_path=False):
        super().__init__()
        self.linear_in = nn.Linear(N_PARCELS * n_features, code_size) if linear_path else None
        self.linear_out = nn.Linear(code_size, N_PARCELS * n_features) if linear_path else None
        self.n_latents, self.d = n_latents, d
        self.embed = nn.Linear(n_features, d)
        self.parcels = nn.Parameter(torch.randn(N_PARCELS, d) * 0.02)          # "which parcel am I"
        self.latents = nn.Parameter(torch.randn(n_latents, d) * 0.02)
        self.read = CrossBlock(d, heads, dropout)
        self.think = nn.TransformerEncoderLayer(d, heads, 2 * d, dropout, batch_first=True, norm_first=True)
        self.to_code = nn.Linear(n_latents * d, code_size)
        self.from_code = nn.Linear(code_size, n_latents * d)
        self.write = CrossBlock(d, heads, dropout)
        self.out = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, n_features))

    def encode(self, x, need_weights=False):
        """x (batch, parcels, features) -> code (batch, code_size) [, latent-to-parcel attention]."""
        tokens = self.embed(x) + self.parcels
        h, weights = self.read(self.latents.expand(len(x), -1, -1), tokens, need_weights)
        code = self.to_code(self.think(h).flatten(1))
        if self.linear_in is not None:
            code = code + self.linear_in(x.flatten(1))
        return (code, weights) if need_weights else code

    def decode(self, code):
        latents = self.from_code(code).view(len(code), self.n_latents, self.d)
        h, _ = self.write(self.parcels.expand(len(code), -1, -1), latents)
        out = self.out(h)
        if self.linear_out is not None:
            out = out + self.linear_out(code).view(out.shape)
        return out

    def forward(self, x):
        return self.decode(self.encode(x))
