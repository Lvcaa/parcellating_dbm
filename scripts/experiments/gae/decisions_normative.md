# Normative graph autoencoder: decisions

Written 2026-12-06, before any graph, training or classification of this design was run. Design from the
supervisor: "graph autoencoder su quelli che rimangono sani e usi lo spazio latente per fare classificazione
dementi vs MCI vs progressors". Exploratory. Changes after seeing results go below with a date, as post hoc.
Context: `decisions_exp.md` (same model trained on everyone; clustering ARI 0.034, demented only).

## Question

Does a latent space learned **only from healthy (CDR0-stable) graphs** separate the three patient groups
(demented 225, progressor 135, MCI 73) better than parcel mean + SD expressed the same way?

## Pipeline

1. **Graphs** (`graphs.py --fit-on healthy` → `graphs_healthyfit.npz`): centred exp(−W1) similarities; each edge
   residualised on intercept, scanner, age, male, education, **fitted on the 551 healthy only** and applied to
   all 984; kNN k = 16, binary, symmetric, self-loops, GCN normalisation. Hub check (`hubs.py`) first; if a few
   parcels are hubs in most subjects, decide what to do before training (record here).
2. **Stage 1** (`train.py --train-on healthy`): healthy split 80/20 stratified by scanner (seed 0): 440 train the
   autoencoder, 111 only for early stopping. Same architecture and settings as `decisions_exp.md`.
   Control: same with shuffled graphs.
3. **Stage 2**: frozen encoder, one forward pass per subject → latents (1908 × 16).
4. **Features** (`classify.py`): latents minus the healthy average, flattened, **PCA 20 fitted on all 551 healthy**,
   applied to the patients. The healthy-average subtraction is a constant shift and does not change a linear
   classifier; what the healthy reference fixes is the PCA axes (directions of healthy variation).
   Using all 551 healthy (440 of them seen in training) is for stable axes; held-out healthy matter only for
   stopping and for the secondary reconstruction-error check.
5. **Stage 3**: multinomial L2 logistic regression (standardised features, C by inner 5-fold CV on log loss,
   balanced class weights). Outer 5-fold × 5 repeats over the 433 patients, stratified by group × scanner,
   the same folds for every model.

## Models (identical folds and classifier)

| Name | Features |
|---|---|
| `gae` | healthy-trained autoencoder, own graphs: **the question** |
| `gae_shuffled` | same, shuffled graphs (each subject's parcel labels permuted): graph control |
| `mean_sd` | parcel mean + SD, covariates fitted on healthy, z-scored on healthy, PCA 20 on healthy: **the bar to beat** |

## Evaluation and decision

- Primary metric: macro one-vs-rest AUC per outer fold. Also balanced accuracy (chance 1/3), per-group recall,
  confusion matrix.
- **Positive claim**: `gae` > `mean_sd` **and** `gae` > `gae_shuffled` in AUC, both with corrected resampled
  t-test (Nadeau-Bengio, df 24) p < 0.05.
- **Prediction**: `gae` will not beat `mean_sd`; demented will be the only group recalled clearly above chance;
  MCI vs progressor near chance.

## Secondary (not coded yet, descriptive)

- Reconstruction error per subject: held-out healthy vs progressor vs MCI vs demented.
- K-means k = 3 on the patients' features: subtypes, and their relation to diagnosis.
- Ventricle index alone as a reference classifier feature.

## Result (2026-12-06, `outputs/experiments/gae/normative/report.json`, run log `normative_run.log`)

Graphs rebuilt as specified (no hub fix: biggest hub per subject still median 1041 parcels, boundary parcels in
inferior cerebellum VIIb/VIII and superior parietal). Training: own graphs best epoch 197/200, held-out healthy
AUC 0.955; shuffled best epoch 29, AUC 0.890.

| Model | Macro AUC | Balanced accuracy | Recall progressor / MCI / demented |
|---|---|---|---|
| gae | 0.591 ± 0.036 | 0.413 | 0.53 / 0.26 / 0.45 |
| gae_shuffled | 0.536 ± 0.034 | 0.369 | 0.38 / 0.44 / 0.29 |
| mean_sd | 0.632 ± 0.049 | 0.423 | 0.48 / 0.28 / 0.52 |

gae − mean_sd = −0.042 AUC (t −1.41, p 0.17); gae − shuffled = +0.055 (t 2.21, p 0.037).
**Positive claim: false** (gae does not beat mean_sd). Prediction 1 held. Prediction 2 partly: MCI near chance
as predicted, but progressor recall (0.53) is as high as demented under balanced class weights.
Main errors: MCI is misclassified about 74% of the time, split evenly between progressor and demented; demented are
called progressor 29% and MCI 26% of the time. Figure `clustering/clusters_healthy.png`: silhouette 0.078
(no cluster structure); the K-means severity ordering of `decisions_exp.md` is unchanged.
