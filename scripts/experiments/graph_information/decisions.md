# Where could a graph add information? Ceiling (C), anatomical prior (A), new information (B): decisions

Draft written 2026-12-08, before any code of this experiment was written or run. Exploratory. Changes after seeing
results go below, dated, as post hoc.

## Why

Every model so far (W1 kNN / sharpened / thresholded GAEs, attention AE, PCA) plateaus at macro AUC 0.60-0.65.
W1 edges are a function of the two parcels' distributions (in 1D, W1 = area between the quantile curves), so they
cannot carry information the nodes lack; they can only impose a bias, and comparing a parcel with *other parcels of the
same subject* dilutes a local normative deviation over 1907 edges. A graph can help only by (A) encoding a true prior
or (B) carrying information the nodes do not. Before either, (C) asks whether anything is left to find.

## Shared setup (unchanged from `../gae/decisions_normative.md`)

Cohort, labels and covariates from `../gae/data.py`. Every feature: covariates (intercept, scanner, age, male,
education) regressed out and z-scored, both fitted on the 551 CDR0-stable. Classifier and folds: `../gae/classify.py`
`evaluate` (progressor vs MCI vs demented, 433 patients, 5 x 5 CV, stratified by group x scanner, macro AUC,
Nadeau-Bengio corrected t). Many-feature sets go through PCA 20 fitted on healthy; sets with <= 20 features go in raw.
References: `mean_sd` (0.632), `quantiles` PCA (0.646, from `../attention_ae/parcel_features.npz`).
Four primary tests (C, A, B1, B2); p reported raw and Holm-corrected over the four.

## Order: C, then A, then B (cheapest and most interpretation-changing first)

### C. Ceiling: is the signal gross atrophy? (`ceiling.py`, CPU, minutes)

Features (5): lateral-ventricle index (`../centered_checks` `ventricle_index.csv`), voxel-weighted mean log-J of the
hippocampus parcels (18) and amygdala parcels (14), left and right separately.
- `gross` (5 raw) vs `mean_sd`; `mean_sd + gross` vs `gross`.
- **Ceiling claim**: `gross` >= `mean_sd` - 0.02 **and** `mean_sd + gross` not better than `gross` (p >= 0.05).
  Then the 1908-parcel maps add nothing beyond 5 numbers, and A/B are long shots (still run, interpreted as such).

### A. Anatomical graph as prior (`adjacency.py`, `propagate.py`, CPU, minutes)

Graph: parcels that touch (26-neighbourhood between kept atlas voxels), same for every subject, unweighted.
No learning: propagation x' = D^-1/2 (A + I) D^-1/2 x on the normative parcel features (SGC style; any GNN on this
graph contains it), then PCA 20.
- Primary: `mean_sd` propagated, 1 hop. Secondary (no claim): 2 hops; `quantiles` propagated.
- Control: degree-preserving rewired graph (same propagation).
- **Positive claim**: propagated > unpropagated **and** > rewired, both corrected p < 0.05.
- A graph autoencoder on this graph only if the claim holds (separate decisions entry).

### B. Information the parcel distributions lack

**B0 gate (`strain.py`)**: from the stored `_SyN1Warp.nii.gz` (read only), J = I + grad(u) per voxel. Our log det J
must match the stored parcel log-J values (r > 0.99 on 5 subjects) or B1 stops (orientation / convention error).

**B1. Direction of deformation (node level, `strain.py`, CPU about 20-30 min, nice)**: log-strain tensor
L = 1/2 log(J^T J); per parcel the mean of its deviatoric part (5 numbers: shape change at fixed volume) and the mean
log-anisotropy (log of largest / smallest stretch). log det J (what we use now) is the trace of L only.
- **Positive claim**: `mean_sd + strain` > `mean_sd`, corrected p < 0.05.

**B2. Boundary edges (edge level, `boundary.py`, CPU, minutes)**: for every touching parcel pair (graph of A), the
mean |log-J difference| over face-adjacent voxel pairs across their shared boundary. This depends on where voxels sit,
so it is not a function of the two marginal distributions.
- Control `boundary_from_nodes`: the same edges with |mean_a - mean_b| (what the nodes alone imply).
- **Positive claim**: `mean_sd + boundary` > `mean_sd` **and** > `mean_sd + boundary_from_nodes`, corrected p < 0.05.

## Predictions

C: `gross` within 0.02 of `mean_sd` (ceiling claim true). A: +0.00-0.01, no claim. B1: small, no claim.
B2: most likely to be informative, but boundary differences are also where registration smoothness lives (shape test 2).

## Not done here

Longitudinal or other modalities (not in this repository); hub / boundary-parcel exclusion; latent-space deviation
versus held-out healthy (could be added to every feature set later); seeds (no training here except a gated GAE).

## Result C (2026-12-08, `outputs/experiments/graph_information/ceiling/`)

Macro AUC (5 x 5 CV, 433 patients): gross (5 numbers) 0.617 ± 0.050, mean_sd 0.632 ± 0.049, mean_sd + gross
0.638, quantiles 0.646. gross − mean_sd −0.015 (p 0.70); mean_sd + gross − gross +0.021 (p 0.53).
**Ceiling claim: true** (both conditions). Caveat: per-fold SD 0.05, so the test cannot exclude a gain of
about 0.03-0.04 from the maps; "not shown to add" is not "adds nothing".
Recall: gross carries progressors best (0.61 vs 0.48) and MCI worst (0.20 vs 0.28).
Unexpected (raw group means, not adjusted): ventricle index rises with severity (healthy 0.38, progressor 0.56,
MCI 0.74, demented 0.85) and amygdala falls, but hippocampus log-J is flat across groups (L 0.064-0.078,
R 0.073-0.092). Hippocampal atrophy should be the largest AD effect: suspect the hippocampus parcels or the warps'
smoothness at small medial structures. Not yet checked.

## Result A (2026-12-08, `outputs/experiments/graph_information/adjacency.npz`, `propagation/`)

Graph: 8466 edges between touching parcels, degree median 8 (1-29), one component; rewired control keeps 0.6% of
edges. Macro AUC: mean_sd 0.632, mean_sd_adj1 0.639, mean_sd_rewired1 0.632, mean_sd_adj2 0.639; quantiles 0.646,
quantiles_adj1 0.632. adj1 − mean_sd +0.007 (p 0.62); adj1 − rewired1 +0.008 (p 0.64); quantiles_adj1 −
quantiles −0.014 (p 0.39). **Claim A: false.** Prediction held (+0.00-0.01). The gated graph autoencoder is not run.
Neighbour averaging neither helps nor hurts; the anatomy is no better than a random graph of the same degrees.

## Result B2 (2026-12-08, `outputs/experiments/graph_information/boundary/`)

7286 of the 8466 touching pairs have face contact (the rest only touch diagonally; dropped, as written). Boundary
jumps are much smaller than parcel mean differences (median 0.069 vs 0.174: the field is smooth across atlas
boundaries) and only weakly related to them (per-edge correlation across subjects, median 0.19): a different
quantity, as intended. Macro AUC: boundary 0.598, boundary_from_nodes 0.599, mean_sd 0.632, mean_sd + boundary
0.634, mean_sd + boundary_from_nodes 0.625. mean_sd + boundary − mean_sd +0.001 (p 0.93); − mean_sd +
boundary_from_nodes +0.009 (p 0.54). **Claim B2: false.** Edges that carry information the nodes lack do not
carry diagnostic information.

## B0 gate (2026-12-08, `strain/gate.json`)

Passed: our log det J vs stored log-J, voxel r 0.9994-0.9995 on 5 random subjects (mean |difference| 0.010-0.012,
finite-difference scheme), no non-positive determinants; trace(L) equals log det J.

## Result B1 (2026-12-08, `outputs/experiments/graph_information/strain/`, 4.4 min for 984 subjects)

Macro AUC: mean_sd 0.632, strain (6 per parcel, PCA 20) 0.651 ± 0.049, mean_sd + strain 0.657 ± 0.050.
mean_sd + strain − mean_sd +0.025 (t 2.38, p 0.025); strain − mean_sd +0.018 (p 0.31).
**Claim B1: true at the per-test level (p 0.025); not after Holm over the four primary tests** (A 0.64, B1 0.025,
B2 0.93 and C's 0.53, smallest × 4 = 0.10; × 3 without C = 0.076). The gain is in MCI recall (0.28 → 0.375);
progressor and demented unchanged. Highest AUC of all experiments so far, but single CV run, not replicated.
Before calling it a finding: where the strain signal lives (brain-boundary / hub parcels would point to registration
artefact), fold-seed and split-half replication, and strain + quantiles vs quantiles (post hoc).
