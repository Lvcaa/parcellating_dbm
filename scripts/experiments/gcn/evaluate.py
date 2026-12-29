"""AUC per fold, paired comparisons (Nadeau-Bengio corrected t-test) and the decision of decisions_exp.md.

Reads outputs/experiments/gcn/predictions_<patients>.csv, writes report.json next to them.

Usage:
    .venv/bin/python scripts/experiments/gcn/evaluate.py
"""

import json

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import roc_auc_score

from data import CONTRASTS, N_FOLDS, OUTPUT_DIR, load_contrast, scanner_code

PRIMARY = 'demented'
COMPARISONS = [('gcn_own', 'ridge_mean_sd'), ('gcn_own', 'gcn_shuffled'), ('gcn_own', 'gcn_identity'),
               ('gcn_own', 'gcn_population'), ('ridge_mean_sd', 'ridge_mean')]


def fold_aucs(predictions, keep=None):
    """AUC of every model on every (repeat, fold); keep = optional set of subjects to restrict to."""
    if keep is not None:
        predictions = predictions[predictions.subject.isin(keep)]
    return (predictions.groupby(['model', 'repeat', 'fold'])
            .apply(lambda g: roc_auc_score(g.y, g.score), include_groups=False).unstack('model'))


def corrected_t(diff):
    """Nadeau & Bengio (2003): the variance of CV differences is inflated by train/test overlap."""
    j = len(diff)
    var = diff.var(ddof=1) * (1 / j + 1 / (N_FOLDS - 1))           # n_test / n_train = 1 / (k - 1)
    t = diff.mean() / np.sqrt(var)
    return float(t), float(2 * stats.t.sf(abs(t), j - 1))


def shared_scanner_subjects(patients):
    """Subjects from scanners present in both groups of the contrast."""
    subjects, y, covariates, _ = load_contrast(patients)
    scanner = scanner_code(covariates)
    shared = set(scanner[y == 1]) & set(scanner[y == 0])
    return {s for s, sc in zip(subjects, scanner) if sc in shared}, sorted(int(x) for x in shared)


def main():
    report = {}
    for patients in CONTRASTS:
        path = OUTPUT_DIR / f'predictions_{patients}.csv'
        if not path.exists():
            continue
        predictions = pd.read_csv(path)
        auc = fold_aucs(predictions)
        keep, shared = shared_scanner_subjects(patients)
        auc_shared = fold_aucs(predictions, keep)
        result = {'n_fits': len(auc),
                  'auc_mean': auc.mean().round(3).to_dict(), 'auc_sd': auc.std().round(3).to_dict(),
                  'auc_mean_shared_scanners': auc_shared.mean().round(3).to_dict(), 'shared_scanners': shared,
                  'median_best_epoch': predictions.groupby('model').best_epoch.median().dropna().to_dict()}
        for a, b in COMPARISONS:
            t, p = corrected_t((auc[a] - auc[b]).values)
            result[f'{a} - {b}'] = {'diff': round(float((auc[a] - auc[b]).mean()), 3), 't': round(t, 2), 'p': p}
        if patients == PRIMARY:
            beats = lambda b: result[f'gcn_own - {b}']['diff'] > 0 and result[f'gcn_own - {b}']['p'] < 0.05
            result['positive_claim'] = bool(beats('ridge_mean_sd') and beats('gcn_shuffled'))
        report[f'healthy_vs_{patients}'] = result
    (OUTPUT_DIR / 'report.json').write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
