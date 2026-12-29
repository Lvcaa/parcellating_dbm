"""Train and test every model of decisions_exp.md on the same 25 folds; save the test predictions.

Writes outputs/experiments/gcn/predictions_<patients>.csv with
    model, repeat, fold, subject, y, score, best_epoch

Usage (GPU; check nvidia-smi first; needs graph_<patients>.npz from graphs.py):
    nice -n 19 .venv/bin/python scripts/experiments/gcn/train.py
    nice -n 19 .venv/bin/python scripts/experiments/gcn/train.py --contrasts demented --max-folds 1   # smoke test
"""

import argparse
import time

import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegressionCV
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedShuffleSplit

import model as gcn
from data import CONTRASTS, OUTPUT_DIR, folds, load_contrast, parcel_mean_sd, residualise, scanner_code
from graphs import K

LR, WEIGHT_DECAY, BATCH, MAX_EPOCHS, PATIENCE, VAL_SHARE = 0.005, 5e-4, 32, 200, 20, 0.2
GCN_MODELS = ['gcn_identity', 'gcn_population', 'gcn_own', 'gcn_shuffled']


def ridge(train_x, train_y, test_x, seed):
    clf = LogisticRegressionCV(Cs=10, cv=5, scoring='roc_auc', max_iter=5000, random_state=seed)
    return clf.fit(train_x, train_y).decision_function(test_x)


def predict(net, x, graphs, index, device):
    net.eval()
    scores = []
    with torch.no_grad():
        for start in range(0, len(index), BATCH):
            batch = index[start:start + BATCH]
            src, dst, norm = gcn.batch_graphs(graphs, batch, device)
            scores.append(net(x[batch].reshape(-1, 1), src, dst, norm, len(batch)))
    return torch.cat(scores).cpu().numpy()


def train_gcn(x, y, graphs, train, val, test, seed, device):
    """x: (subjects, parcels) tensor on device. Early stopping on validation AUC; returns test scores."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    net = gcn.GCN().to(device)
    optimiser = torch.optim.AdamW(net.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    y_t = torch.as_tensor(y, dtype=torch.float32, device=device)
    pos_weight = torch.tensor((y[train] == 0).sum() / (y[train] == 1).sum(), dtype=torch.float32, device=device)
    loss_fn = torch.nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    best_auc, best_state, best_epoch, waited = -1, None, 0, 0
    for epoch in range(MAX_EPOCHS):
        net.train()
        order = rng.permutation(train)
        for start in range(0, len(order), BATCH):
            batch = order[start:start + BATCH]
            src, dst, norm = gcn.batch_graphs(graphs, batch, device)
            loss = loss_fn(net(x[batch].reshape(-1, 1), src, dst, norm, len(batch)), y_t[batch])
            optimiser.zero_grad()
            loss.backward()
            optimiser.step()
        val_auc = roc_auc_score(y[val], predict(net, x, graphs, val, device))
        if val_auc > best_auc:
            best_auc, best_epoch, waited = val_auc, epoch, 0
            best_state = {k: v.clone() for k, v in net.state_dict().items()}
        else:
            waited += 1
            if waited >= PATIENCE:
                break
    net.load_state_dict(best_state)
    return predict(net, x, graphs, test, device), best_epoch


def run_contrast(patients, device, max_folds=None):
    subjects, y, covariates, _ = load_contrast(patients)
    saved = np.load(OUTPUT_DIR / f'graph_{patients}.npz')
    assert list(saved['subjects']) == subjects, 'graph file is for other subjects'
    neighbours = saved['neighbours']
    mean, sd = parcel_mean_sd(subjects)
    strata = y * 4 + scanner_code(covariates)
    rng = np.random.default_rng(0)
    own = [gcn.to_device(gcn.normalised_edges(nb), device) for nb in neighbours]
    shuffled = [gcn.to_device(gcn.normalised_edges(gcn.shuffled(nb, rng)), device) for nb in neighbours]
    identity = gcn.to_device(gcn.identity_edges(), device)
    rows = []
    for count, (repeat, fold, train_all, test) in enumerate(folds(y, covariates)):
        if max_folds is not None and count >= max_folds:
            break
        tic = time.time()
        seed = repeat * 100 + fold
        inner = StratifiedShuffleSplit(1, test_size=VAL_SHARE, random_state=seed)
        fit, val = next(inner.split(train_all, strata[train_all]))
        train, val = train_all[fit], train_all[val]

        train_m, test_m = residualise(mean[train_all], mean[test], covariates[train_all], covariates[test])
        train_s, test_s = residualise(sd[train_all], sd[test], covariates[train_all], covariates[test])
        scores = {'ridge_mean': ridge(train_m, y[train_all], test_m, seed),
                  'ridge_mean_sd': ridge(np.c_[train_m, train_s], y[train_all], np.c_[test_m, test_s], seed)}
        epochs = {}

        # node features for every subject, residualised with this fold's training fit
        x = np.zeros_like(mean)
        x[train_all], x[test] = train_m, test_m
        x = torch.as_tensor(x, dtype=torch.float32, device=device)
        pop = gcn.to_device(gcn.normalised_edges(gcn.population(neighbours[train_all], K)), device)
        variants = {'gcn_identity': [identity] * len(y), 'gcn_population': [pop] * len(y),
                    'gcn_own': own, 'gcn_shuffled': shuffled}
        for name in GCN_MODELS:
            scores[name], epochs[name] = train_gcn(x, y, variants[name], train, val, test, seed, device)

        for name, score in scores.items():
            rows += [{'model': name, 'repeat': repeat, 'fold': fold, 'subject': subjects[i], 'y': y[i],
                      'score': float(s), 'best_epoch': epochs.get(name)} for i, s in zip(test, score)]
        aucs = {n: round(roc_auc_score(y[test], s), 3) for n, s in scores.items()}
        print(f'{patients} repeat {repeat} fold {fold} ({time.time() - tic:.0f}s): {aucs}', flush=True)
    pd.DataFrame(rows).to_csv(OUTPUT_DIR / f'predictions_{patients}.csv', index=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--contrasts', nargs='+', default=CONTRASTS)
    parser.add_argument('--max-folds', type=int, help='Stop after this many folds (smoke test).')
    args = parser.parse_args()
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f'device: {device}', flush=True)
    for patients in args.contrasts:
        run_contrast(patients, device, args.max_folds)


if __name__ == '__main__':
    main()
