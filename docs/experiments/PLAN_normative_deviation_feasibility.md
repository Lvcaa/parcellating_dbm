# Plan: feasibility check for a parcel-level normative distributional deviation (pivot proposal)

Written 2026-12-03 by Claude (AI assistant) at the research assistant's request, **before any deviation score was
computed**. Not yet reviewed by the supervisor. Exploratory feasibility check, not the final study.

## Why

The shape tests (docs/experiments/TEMP_shape_tests_decisions.md; outputs/experiments/shape_tests/) found:
- within-parcel shape differs between healthy and demented beyond mean and SD (skew: 106 parcels |t| > 3 vs a
  permutation 95th percentile of 10; 33 family-wise significant; split-half r 0.39);
- Wasserstein *edges* detect planted effects worse than parcel mean + SD (AUC 0.81-0.82 vs 0.93-0.97), and a
  pure-shape change is better found by a per-parcel skew test (0.84) than by centred edges (0.66).

So the proposal keeps the distributions and drops the edges: compare each parcel with **its own healthy norm**.

## Method

Inputs: existing per-subject parcel values (`outputs/subjects_parcels/<sub>/<sub>.npz`); no new registration.
Design and subjects: the frozen healthy (CDR 0 stable) vs demented design in
`shared_results/nbs_biological_evaluation/05_design/`.

1. **Quantile functions**: each parcel's values -> 500 quantiles, same grid as the pipeline
   (`WassersteinDistanceComputer.quantile_grid`).
2. **Norm, out of sample (5-fold cross-fitting)**: all subjects get a random fold (seed 0, stratified by group).
   For each fold, fit on the *healthy subjects of the other folds* a linear model per parcel and quantile:
   quantile ~ age + sex + 3 scanner dummies + education. Predict the expected quantile function of every subject
   in the held-out fold (sorted to stay monotone). Healthy and patients are treated the same way.
3. **Deviation scores** per subject and parcel:
   - `D_all`   = W1(subject quantiles, predicted norm) = mean |difference|  (any change);
   - `D_shape` = W1 after standardising both quantile functions to mean 0, SD 1 (shape only).
4. **Group map**: GLM t of the group column (same design) for each score, per parcel.

## Success criteria (fixed now)

- **(a) Answer key (primary).** Ranking AUC on the 44-parcel Wang 2015 key, map = |t| of `D_all`, same 1,000
  within-group bootstraps as the frozen evaluation. Compared with the frozen parcel map (max |t| of mean, SD;
  AUC 0.79). **Pass** = lower 95% CI bound of AUC(D_all) − AUC(parcel) > −0.05 (non-inferiority, δ = 0.05 as before).
- **(b) Shape adds value (key secondary).** Healthy vs demented classification, nested CV (outer 10-fold x 5 repeats,
  inner 5-fold for the L2 strength), logistic regression. Features A = covariates + parcel mean + SD;
  B = A + `D_shape`. **Pass** = mean AUC gain B − A >= 0.02 and corrected resampled t-test (Nadeau & Bengio)
  p < 0.05. Standardisation and any feature step are fitted inside the training folds only.
- **(c) Progressors (descriptive).** As (b) for progressor vs CDR 0 stable. No pass/fail: earlier edge analyses
  were at noise level here.

## Checks

- Ventricle confound: repeat (a) and the `D_shape` map with the per-subject lateral-ventricle index as covariate,
  and restricted to parcels > 10 mm from the lateral ventricles.
- Sanity: healthy subjects' `D_all` should not differ by fold; norm R² per parcel reported.

## Decision after the check

- (a) fails -> drop the pivot; the parcel mean/SD or voxel-wise analysis stays the main analysis.
- (a) passes, (b) fails -> deviation maps are usable, but "shape adds little beyond mean/SD" is the honest
  message (a negative result worth reporting).
- (a) and (b) pass -> full study: redo the registration with a documented recipe (test 4 informs the smoothing),
  pre-register, and test on the frozen key again.

## Limits known in advance

- All inputs come from warps whose settings cannot be recovered (test 4); conclusions are conditional on them.
- One primary contrast; the healthy norm uses the same cohort (cross-fitted, but no external dataset).
- `D_all` will largely re-detect mean shifts; only (b) speaks to shape.
