"""Train the attention autoencoder on healthy subjects and save every subject's 20-number code.

Healthy split as in ../gae (440 train, 111 for early stopping). Input: normative parcel features (common.py).
Loss: mean squared error of the reconstructed features. --shuffled permutes each subject's parcels (control).
Default: hybrid model (attention + linear path); --pure: attention only.
Writes outputs/experiments/attention_ae/<features>_<hybrid|pure>_<own|shuffled>_seed<seed>/ with
    codes.npz     subjects, labels, code (subjects, 20), attention float16 (subjects, 4 latents, parcels),
                  error (subjects, parcels): per-parcel reconstruction error (normative deviation map)
    history.csv, model.pt, train.log

Usage (GPU, a few minutes; needs parcel_features.py first):
    nice -n 19 .venv/bin/python scripts/experiments/attention_ae/ae_train.py --features quantiles
    nice -n 19 .venv/bin/python scripts/experiments/attention_ae/ae_train.py --features quantiles --shuffled
    nice -n 19 .venv/bin/python scripts/experiments/attention_ae/ae_train.py --features quantiles --pure
    nice -n 19 .venv/bin/python scripts/experiments/attention_ae/ae_train.py --max-epochs 2          # smoke test
"""

import argparse
import time

import numpy as np
import pandas as pd
import torch

from ae_model import AttentionAE
from common import FEATURE_SETS, OUTPUT_DIR, healthy_split, load_cohort, load_features, run_name

LR, WEIGHT_DECAY, BATCH, MAX_EPOCHS, PATIENCE = 1e-3, 1e-2, 32, 300, 30


def mean_loss(net, x, index):
    net.eval()
    with torch.no_grad():
        return sum(((net(x[index[s:s + BATCH]]) - x[index[s:s + BATCH]]) ** 2).mean().item() * len(index[s:s + BATCH])
                   for s in range(0, len(index), BATCH)) / len(index)


def outputs(net, x):
    """Code, latent-to-parcel attention and per-parcel reconstruction error of every subject (dropout off)."""
    net.eval()
    codes, attention, error = [], [], []
    with torch.no_grad():
        for s in range(0, len(x), BATCH):
            batch = x[s:s + BATCH]
            code, weights = net.encode(batch, need_weights=True)
            codes.append(code.cpu())
            attention.append(weights.half().cpu())
            error.append(((net.decode(code) - batch) ** 2).mean(-1).cpu())
    return [torch.cat(t).numpy() for t in (codes, attention, error)]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--features', choices=list(FEATURE_SETS), default='quantiles')
    parser.add_argument('--shuffled', action='store_true')
    parser.add_argument('--pure', action='store_true', help='attention only, no linear path (secondary model)')
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--max-epochs', type=int, default=MAX_EPOCHS)
    args = parser.parse_args()

    device = 'cuda'
    run_dir = OUTPUT_DIR / run_name(args.features, args.shuffled, not args.pure, args.seed)
    run_dir.mkdir(parents=True, exist_ok=True)
    log_file = open(run_dir / 'train.log', 'w')

    def log(message):
        print(message, flush=True)
        print(message, file=log_file, flush=True)

    subjects, labels, covariates, _ = load_cohort()
    healthy = np.flatnonzero(labels == 0)
    x = load_features(args.features, subjects, covariates, healthy)
    if args.shuffled:
        rng = np.random.default_rng(1000 + args.seed)
        x = np.stack([s[rng.permutation(len(s))] for s in x])
    x = torch.as_tensor(x, device=device)
    fit, val = (torch.as_tensor(i, device=device) for i in healthy_split(labels, covariates))

    torch.manual_seed(args.seed)
    generator = torch.Generator(device).manual_seed(args.seed)
    net = AttentionAE(n_features=x.shape[2], linear_path=not args.pure).to(device)
    log(f'{len(subjects)} subjects, features {args.features} ({x.shape[2]} per parcel), shuffled {args.shuffled}, '
        f'{"pure attention" if args.pure else "hybrid (attention + linear path)"}, '
        f'{sum(p.numel() for p in net.parameters())} parameters, {len(fit)} train, {len(val)} stop')
    optimiser = torch.optim.AdamW(net.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    best, best_state, waited, history = np.inf, None, 0, []
    for epoch in range(args.max_epochs):
        tic = time.time()
        net.train()
        order = fit[torch.randperm(len(fit), device=device, generator=generator)]
        total = 0.0
        for s in range(0, len(order), BATCH):
            batch = x[order[s:s + BATCH]]
            loss = ((net(batch) - batch) ** 2).mean()
            optimiser.zero_grad()
            loss.backward()
            optimiser.step()
            total += loss.item() * len(batch)
        val_loss = mean_loss(net, x, val)
        history.append({'epoch': epoch, 'train_loss': total / len(fit), 'val_loss': val_loss})
        log(f'epoch {epoch}: train {total / len(fit):.4f}, val {val_loss:.4f} ({time.time() - tic:.1f}s)')
        if val_loss < best:
            best, waited = val_loss, 0
            best_state = {k: v.clone() for k, v in net.state_dict().items()}
        else:
            waited += 1
            if waited >= PATIENCE:
                break
    net.load_state_dict(best_state)
    code, attention, error = outputs(net, x)
    np.savez_compressed(run_dir / 'codes.npz', subjects=subjects, labels=labels, code=code,
                        attention=attention, error=error)
    pd.DataFrame(history).to_csv(run_dir / 'history.csv', index=False)
    torch.save(net.state_dict(), run_dir / 'model.pt')
    log(f'saved {run_dir} (best val {best:.4f}; inputs are z-scored, so val loss = unexplained share of variance)')


if __name__ == '__main__':
    main()
