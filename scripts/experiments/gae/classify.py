"""Stage 3 of decisions_normative.md: demented vs MCI vs progressor from a space defined by healthy subjects.

Features (PCA 20, axes fitted on the 551 CDR0-stable subjects, applied to the 433 patients):
    gae           healthy-trained autoencoder latents, deviation from the healthy average   (the question)
    gae_shuffled  the same with shuffled graphs                                             (graph control)
    mean_sd       parcel mean + SD, covariates fitted on healthy, z-scored on healthy       (the bar to beat)
Classifier: standardise -> multinomial L2 logistic regression (C by inner 5-fold CV), balanced class weights.
Outer CV: 5 folds x 5 repeats over patients, stratified by group x scanner, the same folds for every model.
Writes outputs/experiments/gae/normative/predictions.csv and report.json.

Usage (CPU, a few minutes; needs healthy_own_2layer_seed0 and healthy_shuffled_2layer_seed0 from train.py):
    OMP_NUM_THREADS=4 nice -n 19 .venv/bin/python scripts/experiments/gae/classify.py
"""

import json

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.linear_model import LogisticRegressionCV
from sklearn.metrics import balanced_accuracy_score, confusion_matrix, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import features
from data import GROUPS, OUTPUT_DIR, load_cohort, scanner_code

N_COMPONENTS, N_FOLDS, N_REPEATS = 20, 5, 5
PATIENT_GROUPS = [1, 2, 3]                                   # progressor, mci, demented (indices in GROUPS)
COMPARISONS = [('gae', 'mean_sd'), ('gae', 'gae_shuffled')]


def representations(subjects, labels, covariates):
    healthy = np.flatnonzero(labels == 0)
    latents = {name: features.load_latents(f'healthy_{graph}_2layer_seed0', subjects)
               for name, graph in [('gae', 'own'), ('gae_shuffled', 'shuffled')]}
    reps = {name: features.deviation_pca(z, N_COMPONENTS, healthy) for name, z in latents.items()}
    reps['mean_sd'] = features.pca(features.mean_sd(subjects, covariates, healthy), N_COMPONENTS, healthy)
    return reps


def classifier(seed):
    return make_pipeline(StandardScaler(), LogisticRegressionCV(
        Cs=10, cv=5, scoring='neg_log_loss', class_weight='balanced', max_iter=5000, random_state=seed))


def corrected_t(diff):
    """Nadeau & Bengio (2003): the variance of CV differences is inflated by train/test overlap."""
    var = diff.var(ddof=1) * (1 / len(diff) + 1 / (N_FOLDS - 1))
    t = diff.mean() / np.sqrt(var)
    return float(t), float(2 * stats.t.sf(abs(t), len(diff) - 1))


def main():
    subjects, labels, covariates, _ = load_cohort()
    evaluate(representations(subjects, labels, covariates), subjects, labels, covariates, OUTPUT_DIR / 'normative')


def evaluate(reps, subjects, labels, covariates, out, comparisons=COMPARISONS):
    """reps: {name: (subjects x features)}; comparisons: (model, baseline) pairs, all names in reps. Writes to out."""
    patients = np.flatnonzero(labels > 0)
    y, strata = labels[patients], labels[patients] * 4 + scanner_code(covariates)[patients]
    rows, folds = [], []
    for repeat in range(N_REPEATS):
        splitter = StratifiedKFold(N_FOLDS, shuffle=True, random_state=repeat)
        for fold, (train, test) in enumerate(splitter.split(y, strata)):
            seed = repeat * 100 + fold
            for name, x in reps.items():
                model = classifier(seed).fit(x[patients][train], y[train])
                proba = model.predict_proba(x[patients][test])
                predicted = model.classes_[proba.argmax(1)]
                folds.append({'model': name, 'repeat': repeat, 'fold': fold,
                              'balanced_accuracy': balanced_accuracy_score(y[test], predicted),
                              'auc_macro': roc_auc_score(y[test], proba, multi_class='ovr', labels=model.classes_)})
                rows += [{'model': name, 'repeat': repeat, 'fold': fold, 'subject': subjects[patients[i]],
                          'y': GROUPS[y[i]], 'predicted': GROUPS[p]} for i, p in zip(test, predicted)]
        print(f'repeat {repeat} done', flush=True)

    folds, predictions = pd.DataFrame(folds), pd.DataFrame(rows)
    report = {'n_patients': {GROUPS[g]: int((y == g).sum()) for g in PATIENT_GROUPS}, 'chance_balanced_accuracy': 1 / 3,
              'mean': folds.groupby('model')[['balanced_accuracy', 'auc_macro']].mean().round(3).to_dict('index'),
              'sd': folds.groupby('model')[['balanced_accuracy', 'auc_macro']].std().round(3).to_dict('index')}
    names = [GROUPS[g] for g in PATIENT_GROUPS]
    report['recall_per_group'] = {m: dict(zip(names, np.diag(confusion_matrix(p.y, p.predicted, labels=names,
                                                                          normalize='true')).round(3)))
                                  for m, p in predictions.groupby('model')}
    report['confusion_true_x_predicted'] = {m: confusion_matrix(p.y, p.predicted, labels=names).tolist()
                                            for m, p in predictions.groupby('model')}
    auc = folds.pivot_table(index=['repeat', 'fold'], columns='model', values='auc_macro')
    report['paired_auc'] = {f'{a}_vs_{b}': dict(zip(['mean_diff', 't', 'p'],
                                                    [round(float((auc[a] - auc[b]).mean()), 3),
                                                     *corrected_t((auc[a] - auc[b]).values)]))
                            for a, b in comparisons}
    report['positive_claim'] = all(v['mean_diff'] > 0 and v['p'] < 0.05 for v in report['paired_auc'].values())

    out.mkdir(parents=True, exist_ok=True)
    predictions.to_csv(out / 'predictions.csv', index=False)
    folds.to_csv(out / 'folds.csv', index=False)
    (out / 'report.json').write_text(json.dumps(report, indent=2, default=float))
    print(json.dumps(report, indent=1, default=float))


if __name__ == '__main__':
    main()
