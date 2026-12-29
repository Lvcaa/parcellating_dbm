# Attention autoencoder on parcel features: decisions

Written 2026-12-07, before any feature extraction, training or evaluation of this experiment was run. Exploratory.
Same question, cohort, healthy split, classifier, folds, AUC and corrected t-test as
`../gae/decisions_normative.md`; graphs and W1 are not used. Changes after seeing results go below, dated, as post hoc.

## Why

Three graph autoencoders on centred W1 similarities (kNN, healthy-trained kNN, sharpened dense) were all at or
below parcel mean + SD (macro AUC 0.59, 0.53 vs 0.63). The shape tests found shape signal (skew) beyond mean + SD
that the W1 edges dilute. Here each parcel's own distribution is the input, and attention learns how parcels relate.

## Input (`parcel_features.py`, `common.py`)

From each parcel's raw voxel log-Jacobians (not centred): 9 percentiles (10-90) and SD.
- **median_sd**: q50 + SD (2 per parcel). Does attention / non-linearity beat PCA on the same information?
- **quantiles**: q10-q90 (9 per parcel). Does distribution shape add anything?

Each of the 1908 × q features: covariates (intercept, scanner, age, male, education) regressed out and z-scored,
both **fitted on the 551 healthy**.

## Model (`ae_model.py`; hybrid about 800k parameters, pure attention about 93k)

Perceiver-style: token = Linear(q→32) + learned parcel embedding; 4 learned latent tokens cross-attend to the 1908
parcels (4 heads) + MLP; 1 self-attention block among latents; flatten → Linear → **20-number code**. Decoder:
code → 4 latents; each parcel (queried by its embedding) cross-attends to them, MLP → q features. Pre-norm, GELU,
dropout 0.1.
**Linear path (added before any real run, after a synthetic check):** on data with an exact 5-dimensional linear
structure the pure attention model only reached 0.40 (4 latents) / 0.25 (16 latents) of 0.99 variance unexplained,
where PCA 20 reaches about 0: a decoder mixing a few latent tokens through a shared MLP cannot give every parcel its own
loadings, which would bias the comparison toward PCA. Primary model = **hybrid**: code = attention + Linear(x),
output = attention decoder + Linear(code) (about 800k parameters; synthetic loss 0.005), so PCA is a special case.
The pure attention model (about 93k parameters) is run as a secondary model, no claim. Loss: MSE of the reconstructed (normative) features. AdamW lr 1e-3, weight decay 1e-2, batch 32,
≤ 300 epochs, early stopping patience 30 on the 111 held-out healthy. Healthy only: 440 train. Seed 0.
Control: hybrid model with each subject's parcels permuted (`--shuffled`).

## Evaluation (`ae_evaluate.py`)

Per feature set, the 20-number code goes directly into the classifier (no PCA). Models, identical folds:

| Name | What |
|---|---|
| `attention` | hybrid attention-autoencoder code: **the question** |
| `attention_pure` | pure attention model (secondary, no claim) |
| `pca` | PCA 20 of the same features, fitted on healthy (the best linear autoencoder): **the bar to beat** |
| `attention_shuffled` | control |
| `mean_sd` | parcel mean + SD PCA 20 from `../gae` (reference only, 0.632 there) |

**Positive claim (per feature set)**: `attention` > `pca` **and** > `attention_shuffled` in macro AUC, both corrected
t-test p < 0.05. Also: held-out healthy reconstruction error, attention vs PCA 20 fitted on the same 440; figures
`clustering/clusters_<features>.png` (K-means k = 4, as before).

**Prediction**: median_sd: attention ≈ PCA (no claim). quantiles: PCA(quantiles) ≥ mean_sd; attention ≈ PCA.

## Not done here

Excluding the brain-boundary parcels (inferior cerebellum, superior parietal hubs of the kNN graphs); masked
autoencoder variant; per-parcel deviation maps (`error` is saved for later).

## Result (2026-12-07, `outputs/experiments/attention_ae/`, `run.log`)

Training: 0.1 s/epoch; all runs early-stopped (median_sd hybrid best epoch 92). Held-out healthy reconstruction
(share of variance unexplained, `reconstruction.json`):

| Features | Hybrid | Pure attention | PCA 20 (same 440) | Shuffled |
|---|---|---|---|---|
| median_sd | 0.908 | 0.928 | **0.843** | 0.999 |
| quantiles | 0.894 | 0.962 | **0.824** | 1.009 |

Classification (macro AUC, 5 × 5 CV, 433 patients):

| Model | median_sd | quantiles |
|---|---|---|
| attention (hybrid) | 0.631 ± 0.041 | 0.621 ± 0.042 |
| attention_pure | 0.570 | 0.592 |
| attention_shuffled | 0.526 | 0.541 |
| pca (same features) | 0.630 ± 0.047 | **0.646 ± 0.040** |
| mean_sd (reference) | 0.632 | 0.632 |

Hybrid − PCA: median_sd +0.000 (t 0.01, p 0.99); quantiles −0.025 (t −1.57, p 0.13). Hybrid − shuffled: +0.104
(p 0.0007), +0.080 (p 0.018). **Positive claim: false for both feature sets.** Prediction held (attention ≈ PCA).
PCA reconstructs held-out healthy better than every autoencoder: the non-linear models overfit (440 subjects) and add
nothing over the linear one. PCA(quantiles) 0.646 is the highest AUC of all experiments, but its difference from
mean_sd (+0.014) was not a pre-registered test. Figures `clustering/clusters_<features>.png`: silhouette 0.126 /
0.088; weak severity ordering in the most demented-like cluster (median_sd: healthy 7%, progressor 13%, MCI 26%,
demented 26%).
