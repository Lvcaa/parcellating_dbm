"""Train the graph autoencoder on the thresholded binary graphs of healthy subjects; save every subject's latents and
reconstruction error (the deviation from what the healthy model expects).

Standard GAE (Kipf & Welling): encoder = dense GCN on D^-1/2 (A + I) D^-1/2 (model from ../gae_sharpened); decoder
logits Z Z^T; loss = plain binary cross-entropy against A over all off-diagonal pairs (--weighted: edges
x non-edges / edges, Kipf & Welling's pos_weight). Saved deviation: plain BCE per subject, plus its edge-only and
non-edge-only halves. --decoder-bias adds one learned number to every logit (used in the grid). Healthy split as in ../gae (440 train, 111 for early stopping).
Writes outputs/experiments/gae_threshold/<own|shuffled>_<layers>layer_seed<seed>/ with
    embeddings.npz   subjects, labels, z (subjects, parcels, 16), error (subjects,): mean BCE of own graph
    history.csv, model.pt, train.log

Usage (GPU; holds all graphs on the GPU as bool, about 3.6 GB; needs thresholds.py first):
    nice -n 19 .venv/bin/python scripts/experiments/gae_threshold/thr_train.py --layers 1
    nice -n 19 .venv/bin/python scripts/experiments/gae_threshold/thr_train.py --layers 1 --shuffled
    nice -n 19 .venv/bin/python scripts/experiments/gae_threshold/thr_train.py --max-epochs 2      # smoke test
"""

import argparse
import time

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from common import ADJACENCY, OUTPUT_DIR, PERCENT, healthy_split, load_cohort, run_name
from sharp_model import DenseGAE  # noqa: E402  (../gae_sharpened)

LR, WEIGHT_DECAY, BATCH, MAX_EPOCHS, PATIENCE = 0.005, 5e-4, 32, 200, 20


def normalised(a):
    """bool (batch, parcels, parcels), diagonal False -> D^-1/2 (A + I) D^-1/2."""
    a = a.float()
    a.diagonal(dim1=1, dim2=2).fill_(1)
    scale = torch.rsqrt(a.sum(-1))
    return a * scale[:, :, None] * scale[:, None, :]


WEIGHTED = False       # set by --weighted: edges x (non-edges / edges), Kipf & Welling's pos_weight


def pair_losses(net, a):
    """Per-pair BCE (batch, off-diagonal pairs) and the targets, plain (unweighted)."""
    with torch.no_grad():
        adjacency = normalised(a)
    logits = net.decode(net.encode(adjacency))
    off = ~torch.eye(a.shape[1], dtype=torch.bool, device=a.device)
    target = a[:, off].float()
    return F.binary_cross_entropy_with_logits(logits[:, off], target, reduction='none'), target


def per_subject_bce(net, a):
    """Mean BCE per subject: plain by default, edge-weighted with --weighted."""
    loss, target = pair_losses(net, a)
    if WEIGHTED:
        density = target.mean(1, keepdim=True)
        loss = loss * torch.where(target > 0, (1 - density) / density, torch.ones_like(target))
    return loss.mean(1)


class Graphs:
    """All graphs on the GPU (bool); optionally each subject's parcels permuted (control)."""

    def __init__(self, a, permutations=None):
        self.a, self.perm = a, permutations

    def __call__(self, index):
        a = self.a[index]
        if self.perm is not None:
            p = self.perm[index]
            a = a[torch.arange(len(index), device=a.device)[:, None, None], p[:, :, None], p[:, None, :]]
        return a


def evaluate(net, graphs, index):
    net.eval()
    with torch.no_grad():
        return torch.cat([per_subject_bce(net, graphs(index[s:s + BATCH])) for s in range(0, len(index), BATCH)])


def embed(net, graphs, n, device):
    net.eval()
    z, error = [], []
    with torch.no_grad():
        for s in range(0, n, BATCH):
            a = graphs(torch.arange(s, min(s + BATCH, n), device=device))
            z.append(net.encode(normalised(a)).cpu())
            loss, target = pair_losses(net, a)                  # deviation: plain BCE, and its two halves
            edge = target > 0
            error.append(torch.stack([loss.mean(1), (loss * edge).sum(1) / edge.sum(1),
                                      (loss * ~edge).sum(1) / (~edge).sum(1)], 1).cpu())
    return torch.cat(z).numpy(), torch.cat(error).numpy()


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--layers', type=int, choices=[1, 2], default=1)
    parser.add_argument('--shuffled', action='store_true')
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--max-epochs', type=int, default=MAX_EPOCHS)
    parser.add_argument('--patience', type=int, default=PATIENCE)
    parser.add_argument('--weighted', action='store_true', help='edge-weighted BCE in training (off by default)')
    parser.add_argument('--latent', type=int, default=16, help='latent dimensions per parcel')
    parser.add_argument('--decoder-bias', action='store_true',
                        help='learned bias added to every decoder logit (needed for sparse graphs, decisions.md)')
    args = parser.parse_args()
    global WEIGHTED
    WEIGHTED = args.weighted

    device = 'cuda'
    run_dir = OUTPUT_DIR / run_name(args.shuffled, args.layers, args.seed)
    run_dir.mkdir(parents=True, exist_ok=True)
    log_file = open(run_dir / 'train.log', 'w')

    def log(message):
        print(message, flush=True)
        print(message, file=log_file, flush=True)

    subjects, labels, covariates, _ = load_cohort()
    a = torch.from_numpy(np.load(ADJACENCY)).to(device)
    perm = None
    if args.shuffled:
        rng = np.random.default_rng(1000 + args.seed)
        perm = torch.as_tensor(np.array([rng.permutation(a.shape[1]) for _ in subjects]), device=device)
    graphs = Graphs(a, perm)
    fit, val = (torch.as_tensor(i, device=device) for i in healthy_split(labels, covariates))
    log(f'{len(subjects)} subjects, {PERCENT}% threshold + spanning tree, shuffled {args.shuffled}, {args.layers} layer(s), latent {args.latent}, '
        f'{len(fit)} train, {len(val)} stop')

    torch.manual_seed(args.seed)
    generator = torch.Generator(device).manual_seed(args.seed)
    net = DenseGAE(layers=args.layers, latent=args.latent, decoder_bias=args.decoder_bias).to(device)
    optimiser = torch.optim.AdamW(net.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    best, best_state, waited, history = np.inf, None, 0, []
    for epoch in range(args.max_epochs):
        tic = time.time()
        net.train()
        order = fit[torch.randperm(len(fit), device=device, generator=generator)]
        total = 0.0
        for s in range(0, len(order), BATCH):
            loss = per_subject_bce(net, graphs(order[s:s + BATCH])).mean()
            optimiser.zero_grad()
            loss.backward()
            optimiser.step()
            total += loss.item() * len(order[s:s + BATCH])
        val_loss = evaluate(net, graphs, val).mean().item()
        history.append({'epoch': epoch, 'train_loss': total / len(fit), 'val_loss': val_loss})
        log(f'epoch {epoch}: train {total / len(fit):.4f}, val {val_loss:.4f} ({time.time() - tic:.1f}s)')
        if val_loss < best:
            best, waited = val_loss, 0
            best_state = {k: v.clone() for k, v in net.state_dict().items()}
        else:
            waited += 1
            if waited >= args.patience:
                break
    net.load_state_dict(best_state)
    z, errors = embed(net, graphs, len(subjects), device)
    np.savez_compressed(run_dir / 'embeddings.npz', subjects=subjects, labels=labels, z=z, error=errors[:, 0],
                        error_edges=errors[:, 1], error_nonedges=errors[:, 2])
    pd.DataFrame(history).to_csv(run_dir / 'history.csv', index=False)
    torch.save(net.state_dict(), run_dir / 'model.pt')
    bias = f', decoder bias {net.offset.item():.3f}' if net.offset is not None else ''
    log(f'saved {run_dir} (best val BCE {best:.4f}, {"weighted" if WEIGHTED else "plain"}{bias})')


if __name__ == '__main__':
    main()
