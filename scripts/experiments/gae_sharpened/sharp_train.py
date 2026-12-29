"""Train the sharpened dense graph autoencoder on healthy subjects and save every subject's latents.

Healthy split as in ../gae (440 train, 111 for early stopping). Loss: mean squared error between Z Z^T and the
standardised residual W1 (r / sigma_healthy), off-diagonal pairs. Writes outputs/experiments/gae_sharpened/
<graph>_tau<factor>_seed<seed>/ with embeddings.npz (subjects, labels, z), history.csv, model.pt, train.log.

Usage (GPU, holds all residuals on the GPU in float16, about 7.2 GB; needs residuals.py first):
    nice -n 19 .venv/bin/python scripts/experiments/gae_sharpened/sharp_train.py --tau-factor 0.5
    nice -n 19 .venv/bin/python scripts/experiments/gae_sharpened/sharp_train.py --tau-factor 0.5 --graph shuffled
    nice -n 19 .venv/bin/python scripts/experiments/gae_sharpened/sharp_train.py --max-epochs 2      # smoke test
"""

import argparse
import time

import numpy as np
import pandas as pd
import torch

from common import OUTPUT_DIR, PRIMARY_TAU, healthy_split, load_cohort, load_residuals, run_name
from sharp_model import DenseGAE, effective_neighbours, normalised_adjacency

LR, WEIGHT_DECAY, BATCH, MAX_EPOCHS, PATIENCE = 0.005, 5e-4, 32, 200, 20


class Batches:
    """Residuals of a set of subjects as float32 on the GPU, optionally with each subject's parcels permuted."""

    def __init__(self, residuals, sigma, permutations=None):
        self.r, self.sigma, self.perm = residuals, sigma, permutations

    def __call__(self, index):
        r = self.r[index].float()
        if self.perm is not None:
            p = self.perm[index]
            r = r[torch.arange(len(index), device=r.device)[:, None, None], p[:, :, None], p[:, None, :]]
        return r


def loss_on(net, r, tau, sigma):
    with torch.no_grad():
        adjacency = normalised_adjacency(r, tau)
    predicted = net.decode(net.encode(adjacency))
    off = ~torch.eye(r.shape[1], dtype=torch.bool, device=r.device)
    return ((predicted - r / sigma)[:, off] ** 2).mean()


def evaluate(net, batches, index, tau, sigma):
    net.eval()
    with torch.no_grad():
        losses = [loss_on(net, batches(index[s:s + BATCH]), tau, sigma).item() * len(index[s:s + BATCH])
                  for s in range(0, len(index), BATCH)]
    return sum(losses) / len(index)


def embed(net, batches, n, tau):
    net.eval()
    out = []
    with torch.no_grad():
        for s in range(0, n, BATCH):
            index = torch.arange(s, min(s + BATCH, n), device=batches.r.device)
            out.append(net.encode(normalised_adjacency(batches(index), tau)).cpu())
    return torch.cat(out).numpy()


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--tau-factor', type=float, default=PRIMARY_TAU)
    parser.add_argument('--graph', choices=['own', 'shuffled'], default='own')
    parser.add_argument('--layers', type=int, choices=[1, 2], default=2)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--max-epochs', type=int, default=MAX_EPOCHS)
    args = parser.parse_args()

    device = 'cuda'
    run_dir = OUTPUT_DIR / run_name(args.graph, args.tau_factor, args.seed)
    run_dir.mkdir(parents=True, exist_ok=True)
    log_file = open(run_dir / 'train.log', 'w')

    def log(message):
        print(message, flush=True)
        print(message, file=log_file, flush=True)

    subjects, labels, covariates, _ = load_cohort()
    residuals, sigma = load_residuals()
    tau = args.tau_factor * sigma
    r_gpu = torch.from_numpy(np.ascontiguousarray(residuals)).to(device)              # float16
    perm = None
    if args.graph == 'shuffled':
        rng = np.random.default_rng(1000 + args.seed)
        perm = torch.as_tensor(np.array([rng.permutation(r_gpu.shape[1]) for _ in subjects]), device=device)
    batches = Batches(r_gpu, sigma, perm)
    fit, val = (torch.as_tensor(i, device=device) for i in healthy_split(labels, covariates))
    k_eff = effective_neighbours(batches(fit[:BATCH]), tau).median().item()
    log(f'{len(subjects)} subjects, graph {args.graph}, tau {args.tau_factor} x sigma = {tau:.5f}, '
        f'effective neighbours per parcel (median, 32 healthy) {k_eff:.1f}, {len(fit)} train, {len(val)} stop')

    torch.manual_seed(args.seed)
    generator = torch.Generator(device).manual_seed(args.seed)
    net = DenseGAE(layers=args.layers).to(device)
    optimiser = torch.optim.AdamW(net.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    best, best_state, waited, history = np.inf, None, 0, []
    for epoch in range(args.max_epochs):
        tic = time.time()
        net.train()
        order = fit[torch.randperm(len(fit), device=device, generator=generator)]
        total = 0.0
        for s in range(0, len(order), BATCH):
            index = order[s:s + BATCH]
            loss = loss_on(net, batches(index), tau, sigma)
            optimiser.zero_grad()
            loss.backward()
            optimiser.step()
            total += loss.item() * len(index)
        val_loss = evaluate(net, batches, val, tau, sigma)
        history.append({'epoch': epoch, 'train_loss': total / len(fit), 'val_loss': val_loss,
                        'val_r2': 1 - val_loss})                      # target is standardised: variance about 1
        log(f'epoch {epoch}: train {total / len(fit):.4f}, val {val_loss:.4f} ({time.time() - tic:.1f}s)')
        if val_loss < best:
            best, waited = val_loss, 0
            best_state = {k: v.clone() for k, v in net.state_dict().items()}
        else:
            waited += 1
            if waited >= PATIENCE:
                break
    net.load_state_dict(best_state)
    np.savez_compressed(run_dir / 'embeddings.npz', subjects=subjects, labels=labels,
                        z=embed(net, batches, len(subjects), tau))
    pd.DataFrame(history).to_csv(run_dir / 'history.csv', index=False)
    torch.save(net.state_dict(), run_dir / 'model.pt')
    log(f'saved {run_dir}')


if __name__ == '__main__':
    main()
