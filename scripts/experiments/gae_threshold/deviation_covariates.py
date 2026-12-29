"""Is the reconstruction-error deviation explained by age, sex, education or scanner? Post hoc check (decisions.md).

1. Describe: covariates by group; correlation of error with age in the held-out healthy.
2. Adjusted AUC: regress error on intercept, scanner (3), age, male, education in the 111 held-out healthy (the reference
   group of the AUC); residuals for patients from that fit, leave-one-out residuals for the held-out healthy (so the
   reference is not fitted to itself); AUC of each patient group vs held-out healthy on the residuals.
3. Sensitivity: raw AUC within the reference scanner only (no scanner differences at all).
Writes outputs/experiments/gae_threshold/deviation_covariates.json.

Usage (CPU, seconds):
    nice -n 19 .venv/bin/python scripts/experiments/gae_threshold/deviation_covariates.py
"""

import json

import numpy as np
from sklearn.metrics import roc_auc_score

from common import GROUPS, OUTPUT_DIR, healthy_split, load_cohort, run_name
from data import scanner_code  # noqa: E402  (../gae)

RUNS = {'gae': run_name(False, 1), 'gae_2layer': run_name(False, 2), 'gae_shuffled': run_name(True, 1)}


def auc(error, reference, group):
    y = np.r_[np.zeros(len(reference)), np.ones(len(group))]
    return round(float(roc_auc_score(y, np.r_[error[reference], error[group]])), 3)


def adjusted(error, Z, reference):
    """Residuals of error ~ Z fitted on the reference subjects; leave-one-out residuals for the reference itself."""
    beta, *_ = np.linalg.lstsq(Z[reference], error[reference], rcond=None)
    residual = error - Z @ beta
    hat = np.einsum('ij,jk,ik->i', Z[reference], np.linalg.pinv(Z[reference].T @ Z[reference]), Z[reference])
    residual[reference] = residual[reference] / (1 - hat)
    return residual


def main():
    subjects, labels, covariates, _ = load_cohort()
    _, held_out = healthy_split(labels, covariates)
    scanner = scanner_code(covariates)
    Z = np.column_stack([np.ones(len(subjects)), covariates])            # intercept, 3 scanner, age, male, edu
    groups = {GROUPS[g]: np.flatnonzero(labels == g) for g in [1, 2, 3]}
    report = {'covariates_by_group': {
        name: {'n': len(idx), 'age_mean': round(float(covariates[idx, 3].mean()), 1),
               'male_share': round(float(covariates[idx, 4].mean()), 2),
               'scanner_counts': np.bincount(scanner[idx], minlength=4).tolist()}
        for name, idx in {'held_out_healthy': held_out, **groups}.items()}}
    for name, run in RUNS.items():
        error = np.load(OUTPUT_DIR / run / 'embeddings.npz')['error'].astype(np.float64)
        residual = adjusted(error, Z, held_out)
        reference_scanner = held_out[scanner[held_out] == 0]
        report[name] = {
            'error_age_correlation_held_out_healthy': round(float(np.corrcoef(error[held_out],
                                                                               covariates[held_out, 3])[0, 1]), 3),
            'auc_raw': {g: auc(error, held_out, idx) for g, idx in groups.items()},
            'auc_covariate_adjusted': {g: auc(residual, held_out, idx) for g, idx in groups.items()},
            'auc_reference_scanner_only': {g: auc(error, reference_scanner, idx[scanner[idx] == 0])
                                           for g, idx in groups.items()},
            'n_reference_scanner': {'held_out_healthy': len(reference_scanner),
                                    **{g: int((scanner[idx] == 0).sum()) for g, idx in groups.items()}}}
    (OUTPUT_DIR / 'deviation_covariates.json').write_text(json.dumps(report, indent=1))
    print(json.dumps(report, indent=1))


if __name__ == '__main__':
    main()
