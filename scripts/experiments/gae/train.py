"""Train the graph autoencoder on every subject's graph (labels never used) and save the node latents.

A random 10% of subjects is held out only to stop training when reconstruction stops improving.
Loss: binary cross-entropy on the subject's kNN edges vs as many random parcel pairs of the same subject
(negative sampling; about 2% of those pairs are in fact edges, the usual approximation).
Writes outputs/experiments/gae/<graph>_<layers>layer_seed<seed>/ with
    embeddings.npz   subjects, labels, z float32 (subjects, parcels, latent)
    history.csv      epoch, train_loss, val_loss, val_auc
    model.pt

Usage (GPU; check nvidia-smi first; needs graphs.npz from graphs.py):
    nice -n 19 .venv/bin/python scripts/experiments/gae/train.py                    # own graph, 2 layers
    nice -n 19 .venv/bin/python scripts/experiments/gae/train.py --graph shuffled   # control
    nice -n 19 .venv/bin/python scripts/experiments/gae/train.py --layers 1
    nice -n 19 .venv/bin/python scripts/experiments/gae/train.py --max-epochs 2     # smoke test
Normative design (decisions_normative.md; needs graphs_healthyfit.npz), writes healthy_<graph>_..._seed<seed>/:
    nice -n 19 .venv/bin/python scripts/experiments/gae/train.py --train-on healthy
    nice -n 19 .venv/bin/python scripts/experiments/gae/train.py --train-on healthy --graph shuffled
"""

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score

import model as gae
from data import N_PARCELS, OUTPUT_DIR, healthy_split, load_cohort

LR, WEIGHT_DECAY, BATCH, MAX_EPOCHS, PATIENCE, VAL_SHARE = 0.005, 5e-4, 32, 200, 20, 0.1


def reconstruction(net, edges, n_graphs, generator):
    """Loss, logits and targets of one batch: true edges (1) vs random pairs within the same subject (0)."""
    src, dst, norm, pos_a, pos_b = edges
    z = net.encode(src, dst, norm, n_graphs)
    graph_start = pos_a // N_PARCELS * N_PARCELS
    random_parcel = lambda: torch.randint(N_PARCELS, pos_a.shape, device=z.device, generator=generator)
    neg_a, neg_b = graph_start + random_parcel(), graph_start + random_parcel()
    logits = torch.cat([net.decode(z, pos_a, pos_b), net.decode(z, neg_a, neg_b)])
    targets = torch.cat([torch.ones_like(pos_a), torch.zeros_like(neg_a)]).float()
    return F.binary_cross_entropy_with_logits(logits, targets), logits, targets


def validate(net, graphs, index, device):
    """Mean loss and edge-vs-random-pair AUC on held-out subjects (fixed negatives, comparable across epochs)."""
    net.eval()
    generator = torch.Generator(device).manual_seed(0)
    losses, logits, targets = [], [], []
    with torch.no_grad():
        for start in range(0, len(index), BATCH):
            chunk = index[start:start + BATCH]
            loss, lg, tg = reconstruction(net, gae.batch(graphs, chunk), len(chunk), generator)
            losses.append(loss.item() * len(chunk))
            logits.append(lg.cpu())
            targets.append(tg.cpu())
    return sum(losses) / len(index), roc_auc_score(torch.cat(targets), torch.cat(logits))


def embed(net, graphs, device):
    """Node latents of every subject, (subjects, parcels, latent), dropout off."""
    net.eval()
    out = []
    with torch.no_grad():
        for start in range(0, len(graphs), BATCH):
            chunk = range(start, min(start + BATCH, len(graphs)))
            src, dst, norm, _, _ = gae.batch(graphs, chunk)
            out.append(net.encode(src, dst, norm, len(chunk)).reshape(len(chunk), N_PARCELS, -1).cpu())
    return torch.cat(out).numpy()


def train(graphs, layers, seed, device, max_epochs, log, fit=None, val=None):
    """fit/val: subject indices to train on and to stop on; default a random 10% of everyone as val."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    if fit is None:
        order = rng.permutation(len(graphs))
        n_val = int(round(VAL_SHARE * len(graphs)))
        val, fit = order[:n_val], order[n_val:]
    fit = fit.copy()
    net = gae.GAE(layers=layers).to(device)
    optimiser = torch.optim.AdamW(net.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    generator = torch.Generator(device).manual_seed(seed)
    best_loss, best_state, waited, history = np.inf, None, 0, []
    for epoch in range(max_epochs):
        tic = time.time()
        net.train()
        total = 0.0
        rng.shuffle(fit)
        for start in range(0, len(fit), BATCH):
            chunk = fit[start:start + BATCH]
            loss, _, _ = reconstruction(net, gae.batch(graphs, chunk), len(chunk), generator)
            optimiser.zero_grad()
            loss.backward()
            optimiser.step()
            total += loss.item() * len(chunk)
        val_loss, val_auc = validate(net, graphs, val, device)
        history.append({'epoch': epoch, 'train_loss': total / len(fit), 'val_loss': val_loss, 'val_auc': val_auc})
        log(f'epoch {epoch}: train {total / len(fit):.4f}, val {val_loss:.4f}, val AUC {val_auc:.3f} '
            f'({time.time() - tic:.1f}s)')
        if val_loss < best_loss:
            best_loss, waited = val_loss, 0
            best_state = {k: v.clone() for k, v in net.state_dict().items()}
        else:
            waited += 1
            if waited >= PATIENCE:
                break
    net.load_state_dict(best_state)
    return net, pd.DataFrame(history)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--graph', choices=['own', 'shuffled'], default='own')
    parser.add_argument('--layers', type=int, choices=[1, 2], default=2)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--max-epochs', type=int, default=MAX_EPOCHS)
    parser.add_argument('--train-on', choices=['all', 'healthy'], default='all',
                        help='healthy: train on 80%% of CDR0-stable, stop on the other 20%% (normative design)')
    parser.add_argument('--graphs-file', type=Path,
                        help='default graphs.npz, or graphs_healthyfit.npz with --train-on healthy')
    parser.add_argument('--out-dir', type=Path, default=OUTPUT_DIR)
    args = parser.parse_args()
    healthy = args.train_on == 'healthy'
    graphs_file = args.graphs_file or OUTPUT_DIR / ('graphs_healthyfit.npz' if healthy else 'graphs.npz')

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    run_dir = args.out_dir / f'{"healthy_" if healthy else ""}{args.graph}_{args.layers}layer_seed{args.seed}'
    run_dir.mkdir(parents=True, exist_ok=True)
    log_file = open(run_dir / 'train.log', 'w')

    def log(message):
        print(message, flush=True)
        print(message, file=log_file, flush=True)

    saved = np.load(graphs_file)
    neighbours = saved['neighbours']
    if args.graph == 'shuffled':
        rng = np.random.default_rng(1000 + args.seed)
        neighbours = np.array([gae.shuffled(nb, rng) for nb in neighbours])
    graphs = [gae.prepare(nb, device) for nb in neighbours]
    fit = val = None
    if healthy:
        subjects, labels, covariates, _ = load_cohort()
        assert list(saved['subjects']) == subjects, f'{graphs_file}: subjects differ from the cohort order'
        fit, val = healthy_split(labels, covariates)
    log(f'device {device}, {len(graphs)} subjects ({graphs_file.name}), graph {args.graph}, {args.layers} layer(s), '
        f'seed {args.seed}, train on {args.train_on}' + (f' ({len(fit)} train, {len(val)} stop)' if healthy else ''))

    net, history = train(graphs, args.layers, args.seed, device, args.max_epochs, log, fit, val)
    np.savez_compressed(run_dir / 'embeddings.npz', subjects=saved['subjects'], labels=saved['labels'],
                        z=embed(net, graphs, device))
    history.to_csv(run_dir / 'history.csv', index=False)
    torch.save(net.state_dict(), run_dir / 'model.pt')
    log(f'saved {run_dir}')


if __name__ == '__main__':
    main()
