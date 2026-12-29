# Sharpened dense graph autoencoder: decisions

Written 2026-12-06, before any residual, training or evaluation of this variant was run. Exploratory.
Same question, cohort, healthy split, features, classifier, folds, comparisons and decision rule as
`../gae/decisions_normative.md`; only the graph (and therefore the loss) changes. Changes after seeing results
go below with a date, as post hoc.

## Why this variant

The kNN graphs (k = 16) have giant hubs (a boundary parcel picked by about 1000 parcels in each subject) and discard
magnitudes; the plain dense similarity is nearly uniform (all 0.8-0.98), so one GCN layer is a whole-brain average
(2nd eigenvalue 0.03). Sharpening keeps every pair and its magnitude but concentrates each parcel's weight on its
closest partners (on raw S, exp(-W1/0.01): top-16 share 18%, λ100 0.37).

## Graph

1. W1 = −log(stored similarity) (centred parcels). Each edge's W1 regressed on intercept, scanner, age, male,
   education in the **551 healthy**, fitted values subtracted from all 984 subjects (`residuals.py`): r < 0 means
   "more alike than a healthy person like you". Stored as float16.
2. Weights w_ij = exp(−r_ij / τ), diagonal exp(0) = 1 as the self-loop, normalisation D^−1/2 W D^−1/2.
   Positive by construction, fully connected, no k, no threshold.
3. **τ = factor × σ**, σ = SD of the healthy off-diagonal residuals. Factors **0.5 (primary)**, 1.0, 0.25
   (sensitivity, no claim). The median effective number of neighbours per parcel (1 / Σp²) is logged for each.
   Known risk: a parcel unusually alike to everyone becomes a soft hub; not corrected here.

## Model and training

- Encoder as before: shared learned parcel embedding (16) → dense GCN(16→32) → ReLU → dropout 0.3 → GCN(32→16).
- Decoder Z Zᵀ; **loss: mean squared error to the standardised residuals r / σ**, off-diagonal pairs
  (regression: there are no edges / non-edges in a dense graph).
- Healthy only: 440 train, 111 early stopping (same split, seed 0). AdamW lr 0.005, weight decay 5e-4, batch 32,
  at most 200 epochs, patience 20 on validation loss.
- Control: same at τ factor 0.5 with each subject's parcels permuted.

## Evaluation (identical to `../gae/decisions_normative.md`)

Latents minus the healthy average → PCA 20 fitted on healthy → multinomial L2 logistic regression,
demented vs MCI vs progressor, 5 × 5 CV over the 433 patients. **Positive claim**: `gae` (τ 0.5) > `mean_sd` and
> `gae_shuffled` in macro AUC, both corrected t-test p < 0.05. Figure: K-means k = 4, as before.

**Prediction**: about mean + SD (macro AUC 0.63), not significantly above it; better than the kNN version (0.59).

## Result (2026-12-06, `outputs/experiments/gae_sharpened/classification/report.json`, `run.log`)

Healthy residual SD σ = 0.0602. Effective neighbours per parcel (median): τ 1.0σ ≈ 1290, **τ 0.5σ ≈ 520**, τ 0.25σ ≈ 42
(the primary τ turned out broad; the τ grid was set in units of σ without knowing this). Training stopped early in
all runs (best epochs 11-57); validation R² of the standardised residuals 0.12-0.21.

| Model | Macro AUC | Balanced accuracy |
|---|---|---|
| gae (τ 0.5σ) | 0.533 ± 0.037 | 0.352 |
| gae τ 0.25σ (sensitivity) | 0.554 ± 0.043 | 0.381 |
| gae τ 1.0σ (sensitivity) | 0.548 ± 0.034 | 0.392 |
| gae_shuffled (τ 0.5σ) | 0.476 ± 0.041 | 0.305 |
| mean_sd | 0.632 ± 0.049 | 0.423 |

gae − mean_sd = −0.099 (t −3.15, p 0.004); gae − shuffled = +0.057 (t 2.02, p 0.055). **Positive claim: false**;
here gae is significantly **worse** than mean + SD. Prediction failed in the other direction: worse than the kNN
version (0.591), not better. Figure `clustering/clusters.png`: silhouette 0.137 (shuffled 0.136), clusters
unrelated to diagnosis (every group 10-13% / 34-47% / 25-37% / 11-20% across C1-C4); the severity ordering seen
with kNN is gone.
