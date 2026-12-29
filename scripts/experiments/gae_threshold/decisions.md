# Graph autoencoder on 50%-thresholded graphs: decisions

Written 2026-12-07, before any graph, training or evaluation of this variant was run. Requested by the supervisor:
"avrebbe senso sogliare? potresti provare a tenere 50% delle connessioni, assicurandoti che però la giant component
rimanga connessa". Exploratory. Changes after seeing results go below, dated, as post hoc.

## Graph (`thresholds.py`)

- Input: each subject's **raw** centred similarity exp(−W1), **no covariate adjustment** (as requested; scanner and age
  effects stay in the graphs).
- **Proportional threshold**: pairs at or above the subject's own median similarity, so every subject keeps 50% of
  connections. Binary (the kept weights span only about 0.92-1.0).
- **Connectedness**: union with the subject's maximum spanning tree (minimum spanning tree of W1). On one subject the
  threshold alone left 1 isolated parcel; the tree adds at most a few edges. Logged per subject in `graph_stats.csv`.
- Expected behaviour (one subject, measured earlier): about 1060 neighbours per parcel, λ10 0.33, λ100 0.03 per layer,
  so mostly brain-wide patterns survive; hubs are mild (max degree about 1390).

## Model (`thr_train.py`)

Standard GAE: shared learned parcel embedding (16) → dense GCN on D^−1/2 (A + I) D^−1/2 → latents (16); decoder
logits Z Zᵀ; loss: BCE against A over all off-diagonal pairs (balanced, no negative sampling).
**1 layer (primary)**, since each layer already mixes half the brain; 2 layers as sensitivity. Healthy only: 440 train,
111 early stopping (same split). AdamW lr 0.005, weight decay 5e-4, batch 32, ≤ 200 epochs, patience 20.
Control: 1 layer, each subject's parcels permuted.

## Evaluation (`thr_evaluate.py`)

1. **Deviation (descriptive)**: per-subject reconstruction error of its own graph; held-out healthy (111) vs each
   patient group: mean ± SD and AUC.
2. **Classification** exactly as `../gae/decisions_normative.md` (latents − healthy average → PCA 20 on healthy →
   logistic regression, demented vs MCI vs progressor, 5 × 5 CV, macro AUC, corrected t-test).
   **Positive claim**: `gae` (1 layer) > `mean_sd` (covariate-adjusted, the usual bar) **and** > `gae_shuffled`, both
   p < 0.05. Reported without a claim: `gae_2layer`, and `mean_sd_unadjusted` (mean + SD without covariate
   adjustment, like-for-like with these graphs).
3. Figure: K-means k = 4, as before.

**Prediction**: AUC about 0.55-0.60, below mean + SD; reconstruction error slightly higher in demented than in held-out
healthy (AUC about 0.55-0.6), not in progressors.

## Result (2026-12-07, `outputs/experiments/gae_threshold/`, `run.log`)

Graphs: before the spanning tree, mean 2.1 components (max 8), 0.97 isolated parcels (max 6); the tree added mean 1.1
edges (max 7); density 0.50 for everyone. Held-out healthy BCE: 1 layer 0.227, 2 layers 0.241, shuffled 0.516.

| Model | Macro AUC | Balanced accuracy | Recall progressor / MCI / demented |
|---|---|---|---|
| gae (1 layer) | 0.608 ± 0.032 | 0.436 | 0.50 / 0.26 / 0.55 |
| gae_2layer | 0.617 ± 0.036 | 0.439 | 0.49 / 0.26 / 0.56 |
| gae_shuffled | 0.487 ± 0.048 | 0.336 | 0.33 / 0.33 / 0.34 |
| mean_sd (adjusted) | 0.632 ± 0.049 | 0.423 | 0.48 / 0.28 / 0.52 |
| mean_sd_unadjusted | 0.644 ± 0.043 | 0.443 | 0.49 / 0.30 / 0.54 |

gae − mean_sd = −0.024 (t −0.89, p 0.38); gae − shuffled = +0.122 (t 4.42, p 0.0002). **Positive claim: false.**
Best graph-based result so far, but not above mean + SD.

Deviation (reconstruction BCE, 1 layer; AUC = error higher than in the 111 held-out healthy): healthy 0.2274 ± 0.0195;
progressor 0.2289 (AUC 0.52); MCI 0.2370 (AUC 0.66); demented 0.2448 (AUC 0.70). Shuffled control AUCs 0.52-0.56.
Prediction partly failed: deviation stronger than predicted for MCI/demented (predicted about 0.55-0.6), none for
progressors as predicted. **Caveat: graphs not covariate-adjusted**; the error ordering may partly be age or scanner
(mean_sd_unadjusted > adjusted suggests covariates carry group information). Not yet checked.
Figure: clearest severity gradient of all runs (cluster C1: healthy 8%, progressor 21%, MCI 37%, demented 45%), but
silhouette 0.079 (a continuum, no clusters).

## Post hoc: covariate check of the deviation (2026-12-07, `deviation_covariates.py`, `deviation_covariates.json`)

Groups differ strongly: held-out healthy age 66.4, 32% male; progressor 73.6 / 48%; MCI 74.2 / 48%; demented 75.6 / 56%.
Error correlates with age in held-out healthy (r 0.19, 1 layer). AUC vs held-out healthy, 1 layer
(raw → covariate-adjusted [LOO residuals, fit on the 111] → reference scanner only):
progressor 0.52 → 0.48 → 0.52; MCI 0.66 → 0.61 → 0.67; demented 0.70 → 0.67 → 0.73.
Shuffled control: 0.52-0.59 throughout. So the demented/MCI deviation is mostly not scanner and only partly
age/sex/education, but the linear age adjustment extrapolates from a 9-year younger reference group (not age-matched).

## Post hoc: K-means k = 3 on the patients only (2026-12-07, `plot_patients.py`, `clustering/clusters_patients_k3.png`)

k = 4 on the full cohort was kept from the first experiment for comparability; in this normative design the healthy only
define the space, so k = 3 on the 433 patients is the consistent choice. Silhouette (patients): GAE 0.208 / 0.125 /
0.115 for k = 2 / 3 / 4 (mean + SD 0.206 / 0.126 / 0.118; shuffled about 0.05): no natural k, a continuum.
k = 3: ARI with diagnosis 0.030 (balanced draws, 73 per group: 0.027 [0.009, 0.054]; mean + SD 0.007; shuffled ≈ 0).
Clusters (share of each group): C1 progressor 15% / MCI 29% / demented 38%; C3 progressor 47% / MCI 34% /
demented 24%: a weak progressor-to-demented gradient along PC1, MCI spread evenly.

## Grid (written 2026-12-07, before any run of it)

Variants, each in its own folder `outputs/experiments/gae_threshold_keep<P>_e500/`: top **10% (A), 20% (B), 50% (C)**
of each subject's connections, + spanning tree, as above. Changes from the first 50% run: max **500 epochs**,
**patience 50**; loss stays **plain BCE** (the edge-weighted loss is available with `--weighted`, not used; switch
only if results look degenerate or overly optimistic, and report it as post hoc). C repeats the 50% graphs to isolate
the effect of longer training. Same models (1 layer primary, shuffled, 2 layers), same evaluation and the **same
pre-registered rule per variant**: `gae` (1 layer) > `mean_sd` and > `gae_shuffled` in macro AUC, both corrected
t-test p < 0.05. Deviation reported raw and covariate-adjusted, plus diagnostics: edge-only and non-edge-only error
AUCs, and Spearman correlation of the error with the number of spanning-tree edges a subject received (artefact
check for isolated parcels). Figures: k = 4 full cohort, k = 3 patients only. Run fully sequentially (`run_grid.sh`).
**Prediction**: sparser graphs (10%) keep more local structure; classification still ≤ mean + SD; the demented
deviation AUC similar across variants (0.6-0.7).
**Decoder bias (added 2026-12-07, before running the grid, after a test on real 10% graphs):** with plain BCE the dot
product decoder cannot represent a base rate far from 50% (the dot products of 1908 vectors average about 0, i.e. a
predicted 50%); on two real 10% graphs it ended at BCE 0.535, worse than a constant 10% predictor (0.325), with
non-edge error 0.59. One learned scalar added to every logit fixes it (BCE 0.193; edges 0.20, non-edges 0.19; learned
bias −1.50). All three grid variants use it (`--decoder-bias`); at 50% it is expected to stay near 0. Earlier runs
are unaffected (kNN: negative sampling 50/50; first 50% run: base rate 0.5; sharpened: regression).

## Grid result (2026-12-07, `outputs/experiments/gae_threshold_keep{10,20,50}_e500/`, `gae_threshold_grid.log`)

All trainings early-stopped before 500 epochs (best epochs 59-415). Decoder bias learned −4.7 to −7.3 for every
variant, **including 50%** (predicted near 0: wrong), so C differs from the first 50% run by the bias as well as by
training length; held-out healthy BCE 50%: 0.125 (first run 0.227).

| Variant | AUC gae (1 layer) | 2 layers | shuffled | gae − mean_sd (p) | gae − shuffled (p) | claim |
|---|---|---|---|---|---|---|
| first 50% run | 0.608 | 0.617 | 0.487 | −0.024 (0.38) | +0.122 (<0.001) | false |
| 10% | 0.603 | 0.584 | 0.563 | −0.030 (0.34) | +0.040 (0.25) | false |
| 20% | 0.596 | 0.569 | 0.502 | −0.037 (0.21) | +0.093 (0.023) | false |
| 50% | 0.606 | 0.618 | 0.488 | −0.026 (0.26) | +0.118 (<0.001) | false |

Deviation AUC vs held-out healthy, 1 layer, covariate-adjusted (progressor / MCI / demented):
first 50% 0.48 / 0.61 / 0.67; 10% 0.53 / 0.58 / 0.68; 20% 0.51 / 0.59 / 0.68; 50% 0.52 / 0.61 / 0.66.
Shuffled adjusted, demented: 0.57 / 0.55 / 0.52 / 0.52. Edge-only error carries the demented deviation in all
variants (0.62-0.63); non-edge-only is weaker (0.47-0.54). Error vs tree edges: Spearman ≈ 0 overall (0.00-0.02),
so the isolated-parcel artefact does not drive it. Error-age correlation in held-out healthy small (−0.05 to 0.12).
Silhouette k = 3 (patients): 0.15 / 0.15 / 0.14 (first 50% run 0.13). **Prediction held**: classification ≤ mean + SD
and demented deviation 0.66-0.68 for every threshold; the threshold choice barely matters.

## Latent 4 instead of 16 (50%, 500 epochs, patience 50, plain BCE, decoder bias) — 2026-12-08
Output: outputs/experiments/gae_threshold_keep50_e500_lat4/ (same 50% graphs as the grid). Run: run_latent4.sh.
- Reconstruction (val BCE, 1 layer): 0.157 vs 0.125 with latent 16; shuffled 0.548.
- Classification macro AUC: gae 0.611 (latent 16: 0.606), 2-layer 0.618 (0.618), shuffled 0.498; mean_sd 0.632.
  gae vs mean_sd −0.022 (p = 0.37), vs shuffled +0.112 (p = 0.001): positive claim false.
- Deviation, covariate-adjusted AUC (progressor / MCI / demented): 1 layer 0.46 / 0.61 / 0.64; 2 layers 0.58 / 0.66 / 0.67;
  shuffled 0.51 / 0.55 / 0.55. Error-age correlation in held-out healthy 0.23 (latent 16: 0.11).
- K-means k = 3 on patients: silhouette 0.13 (latent 16: 0.14).
Verdict: compressing to 4 dimensions changes nothing; the bottleneck is not what limits the signal.
