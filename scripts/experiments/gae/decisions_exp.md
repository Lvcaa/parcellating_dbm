# Graph autoencoder experiment: decisions

Written 2026-12-06, before any real training (only a 64-subject smoke test of the code). Exploratory.
Anything changed after seeing results goes below with a date and is reported as post hoc.

## Question

Does an unsupervised graph autoencoder trained on the **centred** similarity graphs give a latent space in which
K-means (k = number of diagnoses) separates the clinical groups better than parcel mean + SD does?

Context: the supervised GCN (`../gcn/`) lost to ridge on mean + SD, and own graph = shuffled graph there.
Centred edges ≈ the difference in spread between parcels (r ≈ 0.96). Prediction: the latent space will mostly encode spread.

## Cohort

All four groups of `data/clinical_groups.json`: cdr0_stable 551, demented 225, progressor 135, mci 73 (984).
Labels are never used in training, only to evaluate clusters.

## Graphs

Centred similarities (`outputs/nbs/sim_500_centered`, 1908 parcels), each edge residualised on intercept,
scanner, age, male, education, **fitted once on all 984 subjects** (covariates only, never labels). Then kNN
with k = 16, binary, symmetrised, self-loops, GCN normalisation (same recipe as `../gcn/graphs.py`).

## Model (fixed)

- Input: a learned 16-d embedding per parcel, the same for every subject, so subjects differ only through their graph.
- Encoder: GCN(16→32) → ReLU → dropout 0.3 → GCN(32→16), last layer linear. Variant: one layer, GCN(16→16).
- Decoder: dot product, logit(i, j) = z_i · z_j.
- Loss: BCE on kNN edges vs the same number of random pairs within the same subject.
- AdamW lr 0.005, weight decay 5e-4, batch 32 subjects, at most 200 epochs, early stopping on the reconstruction
  loss of a random 10% of subjects (patience 20). Seed 0.
- Control: the same model on shuffled graphs (each subject's parcel labels permuted).

## Training runs (2026-12-06, before any embedding was looked at)

`own_2layer_seed0`: hit the 200-epoch cap, best epoch 199, val AUC 0.962 (flat from epoch 150; loss still
falling by about 0.001 per 25 epochs), train ≈ val loss. `shuffled_2layer_seed0`: early stop at epoch 44, best epoch 23,
val AUC 0.886, train < val loss. Both start at 0.905 (the GCN averaging along input edges). Kept as they are.

## Clustering test (fixed 2026-12-06, before any embedding was looked at)

Script: `cluster.py`. Everything before K-means is unsupervised and fitted on all 984 subjects.

**Representations** (each → K-means, k = 4 = number of diagnoses, n_init = 10):

| Name | What it is |
|---|---|
| `gae` | node latents minus the average subject (per parcel), flattened (1908 × 16) → PCA, 20 components: **the question** |
| `gae_shuffled` | the same from `shuffled_2layer_seed0`: control |
| `mean_sd` | parcel mean + SD log-Jacobian, residualised on the same covariates as the graphs, z-scored → PCA 20: **the bar to beat** |
| `gae_avg` | node latents averaged over parcels (16-d), z-scored: reference only |

**Evaluation**
- Main: 100 balanced draws, 73 subjects per group (292), each subsample clustered separately; the same draws for
  every representation. Metrics: ARI with diagnosis; per-group recovery (clusters matched one-to-one to
  groups, Hungarian method, share of each group in its cluster); ARI with scanner (confound flag).
- Chance: per draw, ARI of the same clusters with diagnosis labels permuted within the subsample.
- Also reported: full cohort (984), clusters × diagnosis and clusters × scanner tables.

**Decision rule ("clusters effectively")**: on the balanced draws, `gae` ARI > `mean_sd` ARI **and** > `gae_shuffled` ARI
in at least 95 of 100 paired draws, **and** mean `gae` ARI above the 95th percentile of its permuted-label ARI.
If scanner ARI exceeds diagnosis ARI, the clusters are reported as scanner-driven whatever the rule says.
Sensitivity (no claim): PCA 50 components.

**Prediction**: `gae` will not beat `mean_sd`; diagnosis ARI will be small (< 0.1) for all representations.

**Result (2026-12-06, `outputs/experiments/gae/clustering/report.json`)**: rule met at PCA 20 (gae beats mean_sd
in 98/100 draws, shuffled in 100/100) and PCA 50 (97, 100). Balanced ARI: gae 0.034 [0.015, 0.056], mean_sd 0.013,
shuffled −0.002, gae_avg 0.005; permuted 95% 0.006; scanner ARI 0.015. Prediction 1 (gae ≤ mean_sd) failed, prediction 2 (ARI < 0.1) held.
Effect is tiny and only demented: full cohort, one cluster holds 112/225 demented vs 72/551 healthy;
MCI and progressor recovery at chance (0.25–0.29 vs shuffled about 0.28). Single seed, no split-half yet.
Open (post hoc): is the demented cluster ventricle size (centred edges halved by a ventricle covariate)?

**Still deferred**: split-half reproducibility (needs two more trainings on subject halves), k ∈ {8, 32}.
