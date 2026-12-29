"""Test C of decisions.md: is the classification signal gross atrophy?

gross (5 numbers): lateral-ventricle index (../centered_checks), voxel-weighted mean log-J of the hippocampus and
amygdala parcels, left and right; normative (fitted on healthy), entered raw. Compared with mean_sd and quantiles
(PCA 20) and with mean_sd + gross. Writes outputs/experiments/graph_information/ceiling/ (report.json, folds.csv,
predictions.csv, gross.csv) and prints the ceiling verdict.

Usage (CPU, a few minutes):
    OMP_NUM_THREADS=4 nice -n 19 .venv/bin/python scripts/experiments/graph_information/ceiling.py
"""

import json

import numpy as np
import pandas as pd

from shared import (OUTPUT_DIR, ROOT, evaluate, load_cohort, load_values, normative, parcel_table, per_subject,
                    reference_features)

VENTRICLES = ROOT / 'outputs/experiments/centered_checks/ventricle_index.csv'
REGIONS = [(r, s) for r in ('hippocampus', 'amygdala') for s in ('L', 'R')]
COMPARISONS = [('gross', 'mean_sd'), ('mean_sd_plus_gross', 'gross'), ('mean_sd_plus_gross', 'mean_sd')]


def region_means(subjects):
    table = parcel_table()
    rows = [np.flatnonzero((table.region == r) & (table.side == s)) for r, s in REGIONS]

    def one(subject):
        values, offsets = load_values(subject)
        sums, sizes = np.add.reduceat(values, offsets[:-1]), np.diff(offsets)
        return [sums[r].sum() / sizes[r].sum() for r in rows]
    return per_subject(one, subjects)


def main():
    subjects, labels, covariates, _ = load_cohort()
    healthy = np.flatnonzero(labels == 0)
    ventricles = pd.read_csv(VENTRICLES, index_col='subject').loc[subjects, 'ventricle_log_jacobian'].values
    raw = np.column_stack([ventricles, region_means(subjects)])
    names = ['ventricles'] + [f'{r}_{s}' for r, s in REGIONS]
    out = OUTPUT_DIR / 'ceiling'
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(raw, columns=names, index=pd.Index(subjects, name='subject')).to_csv(out / 'gross.csv')
    for g in range(4):
        print(f'group {g}: raw means', dict(zip(names, raw[labels == g].mean(0).round(4))), flush=True)

    reps = reference_features(subjects, covariates, healthy)
    reps['gross'] = normative(raw, covariates, healthy)
    reps['mean_sd_plus_gross'] = np.hstack([reps['mean_sd'], reps['gross']])
    evaluate(reps, subjects, labels, covariates, out, COMPARISONS)

    report = json.loads((out / 'report.json').read_text())
    auc, paired = report['mean'], report['paired_auc']
    verdict = {'gross_within_0.02_of_mean_sd': auc['gross']['auc_macro'] >= auc['mean_sd']['auc_macro'] - 0.02,
               'maps_add_nothing_beyond_gross': not (paired['mean_sd_plus_gross_vs_gross']['mean_diff'] > 0
                                                     and paired['mean_sd_plus_gross_vs_gross']['p'] < 0.05)}
    verdict['ceiling_claim'] = all(verdict.values())
    report['ceiling_verdict'] = verdict
    report.pop('positive_claim')                                     # the gae rule, not this test's
    (out / 'report.json').write_text(json.dumps(report, indent=2, default=float))
    print(json.dumps(verdict, indent=1))


if __name__ == '__main__':
    main()
