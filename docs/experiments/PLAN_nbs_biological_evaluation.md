# Plan: is the NBS result biologically more informative than a voxel-wise analysis?

Status: **plan only**. Nothing has been run. Written 2026-12-01 (revised the same day) for the junior
research assistant, their supervisor, and any fresh AI chat. Paths are relative to the repository root.
Points marked **PROPOSAL** wait for the supervisor; **nothing is frozen yet**.

## 0. Rules for whoever carries this out

- `/nilab-nexus` is **read-only**: never create, modify or delete anything there; read its CSVs only.
  Never use ages from its `database_finale_labels_corrette.csv` (they are wrong); ages come from
  `data/database_finale_verified.csv` (`age at visit`).
- Do not stop, renice or otherwise touch anyone's processes, ours included. Do not contact `irbio-1`.
- Shared machine (32 cores, 60 GB RAM when checked). Before every step marked "medium" or "heavy",
  check `free -g` and `top`, run with `nice -n 19`, and ask if colleagues' jobs are running.
- No code until the research assistant can explain the step in their own words (use the toy examples).
  Small, modular, readable scripts (one per step in section 7); no edits to existing scripts without discussion.
- Web searches never include project, subject or personal details.
- Python environment: `.venv/bin/python` (system Python 3.12; created 2026-12-02 from `requirements.txt`, plus
  `h5py` for v7.3 `.mat` files). Preparatory checks are in `shared_results/nbs_biological_evaluation/`.
- Once the supervisor approves, write sections 3-5 (answer key, margin, top-k, decision rule) into
  `docs/experiments/DECISIONS_experiments.md` with a date, **before** any new map is computed.

## 1. Background

- **DBM**: each T1 image is warped to a template. The **log-Jacobian** of the nonlinear warp says, voxel by
  voxel, whether tissue was stretched (>0, e.g. enlarged ventricles) or shrunk (<0, atrophy). We keep
  1908 parcels of `atlas_FSL.nii.gz` (1 mm grid), each with at least 15 voxels.
- **Edges**: for each subject and pair of parcels, `exp(-W)`, where W is the Wasserstein-1 distance
  between the two parcels' value distributions (500 quantiles). The **centred** variant subtracts each
  parcel's mean first, so it only sees differences in shape and spread.
- **NBS** (Network-Based Statistic 1.2) runs a t-test on every edge (covariates: scanner, age, sex,
  education; no motion or image-quality covariate). It keeps edges with t > 3.1 and tests the size
  (extent) of connected clusters of those edges with 500 permutations. It can say "this *component* is
  significant", never "this edge or parcel is".
- **Groups** (`data/clinical_groups.json`): demented 225, MCI 73, CDR 0 stable 551, progressor 135.
- **Degree map**: number of component edges touching each parcel (`scripts/nbs/component_to_nifti.py`).
- **Prediction (settled, separate question)**: in cross-validated kernel ridge, edges add nothing over
  parcel mean+SD (AUC demented vs stable: edges .751, mean+SD .791).

**NBS results so far** (demented vs each group; "lower" = demented has lower similarity):

| Contrast | Direction | Centred | Edges | p |
|---|---|---|---|---|
| vs CDR 0 stable | lower | no | 80,577 | < .002 |
| vs progressor | lower | no | 22,338 | < .002 |
| vs MCI | lower | no | 4,966 | < .002 |
| vs CDR 0 stable | higher | no | 6,134 | < .002 |
| vs progressor | higher | no | 4,318 | .004 |
| vs MCI | higher | no | 2,372 | .40 (ns) |
| vs CDR 0 stable | lower | yes | 35,307 | < .002 |
| vs progressor | lower | yes | 8,321 | < .002 |
| vs MCI | lower | yes | none | — |
| vs CDR 0 stable | higher | yes | 27,178 | < .002 |
| vs progressor | higher | yes | 11,320 | < .002 |
| vs MCI | higher | yes | 4,661 | .046 |

Files: uncentred results in `outputs/nbs/results/clinical_groups/sim_500/`
(`demented_vs_<group>_dir±1_t3.1_500perms.mat`, degree NIfTIs, `parcel_regions_degree.csv`,
`parcel_baseline_d.csv`). Centred results in `outputs/nbs/results/clinical_groups/sim_500_centered/` (same
naming). Check the logs before assuming which `dir±1` is "lower". Inputs are in `outputs/nbs/sim_500/` and
`outputs/nbs/sim_500_centered/`. The new MCI vs stable and progressor vs stable runs (both directions,
both variants) are still on `irbio-1` under `~/nbs_run/results/clinical_groups/`. They are not needed
here, and they are exploratory because they were chosen after the demented results had been seen.

The team has already **seen** where the hubs are: midline parcels that are 30-41% lateral ventricle,
right caudate, thalamus, amygdala, and an over-representation of hippocampus among the top 5%.

## 2. The question, and what the answer will and will not mean

**Question.** With the same subjects, covariates and parcels, does the NBS map point to
Alzheimer-relevant anatomy better than a voxel-wise map, without simply benefiting from parcellation and
without being less reproducible?

"More informative" **will** mean winning the primary comparison under the decision rule in section 5.
It **will not** mean that edges are anatomical connections (they are within-subject similarities), that
any single hub is significant (NBS cannot say that), or that NBS predicts better (settled: it does not).

**Prediction, written before looking:** NBS will not beat voxel- or parcel-wise maps on the answer key
or on reproducibility. The exploratory amyloid test is open, but a clear NBS advantage there is unlikely.

## 3. The maps (demented vs CDR 0 stable, 776 subjects)

**Design.** Do **not** use `outputs/nbs/sim_500/design_matrix.txt` directly. Its column 2 is "unhealthy" (531
subjects: every impaired subject, plus 98 with no group), not demented vs stable. `scripts/nbs/run_nbs_groups.m`
keeps the 776 rows (demented first, then stable) and resets column 2 to 1 = demented, 0 = stable.
`scripts/nbs/export_nbs_design.py` reads that design from the NBS result `.mat` and rebuilds it in Python the
same way, and the two agree exactly. Use
`shared_results/nbs_biological_evaluation/05_design/demented_vs_cdr0_stable_{design,subjects}.txt` (rows in
the same order as the subject list), and use that order for every map. The MCI contrast drops `scanner_1.5T`
(7 columns).

**(a) Voxel-wise.** This needs no new images. `scripts/preprocessing/extract_parcel_values.py` takes the
voxel positions from the atlas once (`select_parcels`) and uses the same index array for every subject,
and its `manifest.json` refuses a different atlas. So column *j* of `values` is the same voxel in every
`outputs/subjects_parcels/<sub>/<sub>.npz`.
Limits:
- only voxels inside the 1908 kept parcels (~0.9 M); nothing outside the atlas;
- no smoothing (raw log-Jacobians are noisy; standard DBM smooths);
- float32.

There are two versions:
- *a-native*: a voxel GLM t-map, lightly smoothed inside the mask (e.g. 4 mm FWHM, fixed in advance),
  scored in voxel space wherever the key allows. This keeps the voxel-wise method from being handicapped
  by our parcels.
- *a-parcel*: per parcel, the **fraction of voxels with |t| > 3.1**. This is the analogue of degree (a
  count of supra-threshold units). The mean voxel t of a parcel is not used, because it is almost the
  same number as map (b).

FSL `randomise`/TFCE is installed but not needed: we compare maps rather than declare voxels
significant. TFCE could be an optional sensitivity analysis.

**(b) Parcel-wise.** The t of the parcel mean and of the parcel SD (the max-T tests already run: 131/98
significant parcels). |t| is used for the map tests.

**(c) NBS.** Recompute in Python: run the edge GLM, keep edges with t > 3.1, and take the largest
connected component. **Validate first**: the edge sets must equal the existing `.mat` components exactly
(same order as `subjects.txt`). The degree map is the unsigned sum, lower + higher degree. The primary
version is uncentred; centred and single-direction maps are secondary.

**Toy: why degree is not local atrophy.** Take three parcels with mean log-Jacobian 0, 0, 0 in controls
and 0, 0, +0.5 in patients (parcel 3 is a ventricle). W(1,2) does not change, but W(1,3) and W(2,3)
grow. Parcel 3 gets degree 2. Parcels 1 and 2 each get degree 1, although nothing happened to them.
Degree spreads one large change onto all its partners. This explains ventricle and periventricular
(caudate, thalamus) hubs, and it predicts that uncentred degree tracks parcel |t| closely. That
correlation is computed first (step 4).

## 4. Tests

### Test 1 (PRIMARY, PROPOSAL): agreement with an independent anatomical answer key

This asks the question most directly. **Circularity:** the hubs have already been seen. So the key comes
from **one published source**, applied mechanically with as little hand-picking as possible, and the
report says it was fixed after the NBS anatomy was known.

**PROPOSAL for the key:** Wang et al. 2015, *Transl Neurodegener* 4, a whole-brain ES-SDM meta-analysis
of 30 VBM datasets (960 AD, 1195 controls). Its largest effects are in the left parahippocampal and
posterior cingulate gyri. The rule is: **key parcels = parcels with any voxel within 8 mm of a reported AD
peak**. The same peaks also score map a-native directly.
- Verified: the citation and the summary.
- **Not verified**: the peak table (the full text could not be reached). If it is unusable, the fallback is
  the cortical signature of Dickerson et al. 2009, *Cereb Cortex* 19:497-510 (citation verified). Its
  region list is not verified, and it has no subcortical regions.
- Do not add regions by hand. Ventricles therefore stay outside the key, as does anything else the source
  does not list.
- Sensitivity analysis: remove CSF/ventricle-dominant parcels (`region` and `purity` columns of
  `parcel_regions_degree.csv`) from all maps. `parcel_baseline_d.csv` has no `purity` column: join the two on `atlas_label`.

**Metric:** ranking AUC over all 1908 parcels, i.e. the chance that a random key parcel ranks above a
random non-key parcel. Precision at k (k = 95, top 5%) is secondary. Comparisons, each as a paired
difference with a 95% CI from 1,000 subject bootstraps (resample within group and recompute every map):
- **NBS − voxel** (primary);
- **NBS − parcel**, so that a win is not just due to parcellating.

Paired differences need no spatial null because both maps face the same key. For a "better than chance"
claim, use spatial-autocorrelation-preserving surrogate maps (variogram-matched, e.g. BrainSMASH).
**Precision is unknown**: with a few dozen key parcels the CI may be wide. Do not change the key or the
margin after seeing it.

*Toy.* Ten parcels, key = {1, 2, 3}. Map A ranks 1, 2, 7, 3, …; map B ranks 7, 8, 1, 2, …. Top-3
precision is 2/3 for A and 1/3 for B, so A wins.

### Test 2 (REQUIRED CHECK): split-half reproducibility

Split the 776 subjects 200 times into halves, stratified by group and scanner. Compute each map in both
halves. Metric: Dice of the top-k sets (primary) and Spearman ρ of the full maps. Report the paired
difference NBS − voxel per split, with its 2.5-97.5 percentiles.

Caveats:
- At t > 3.1 in half samples the degree map may be mostly zeros. That is a real weakness of thresholding,
  but also report a threshold-free version (the sum of supra-threshold |t| per parcel).
- Reproducible is not the same as biological: scanner effects reproduce perfectly.

*Toy.* Half 1 top-3 = {1, 2, 3}, half 2 top-3 = {2, 3, 9}. Dice = 2·2/(3+3) = 0.67.

### Test 3 (EXPLORATORY): held-out association with amyloid

This is probably too weak to decide anything, so it is reported without a verdict.

**Selection (unmatched, on purpose).** Each method selects features the way it is normally used, at the
same threshold, t > 3.1:
- voxel-wise: voxels;
- parcel-wise: parcel means and SDs;
- NBS: the edges of the significant component.

Report how many features each method used. Top-k matching applies to tests 1-2 only.

**Signed score.** Lower and higher edges move in opposite directions, so a plain average cancels them.
In the training half only, learn each feature's direction d (+1 if patients are higher, −1 if lower) and
its healthy mean m. Then a held-out subject's score is **mean over selected features of d·(value − m)**.
The same rule applies to voxels, parcels and edges.
*Toy.* Edge A: healthy .8, patient .6 (d = −1). Edge B: healthy .4, patient .6 (d = +1). The plain average
is .6 for both healthy and patient, so the difference is lost. The signed score is 0 for the healthy
subject and [(−1)(.6−.8) + (+1)(.6−.4)]/2 = 0.2 for the patient.

**Design.** Select on demented vs stable in one half, then score the other half. Swap the halves, and
repeat over 50 splits. Analyse **within subjects who are CDR 0 at the MRI** (stable + progressor), so a
score cannot win just by re-detecting diagnosis.
- Outcome: amyloid centiloid (`OASIS3_amyloid_centiloid.csv`, PET within ±365 days of the MRI, ~526
  subjects). It is biological and independent of both MRI and CDR.
- Metric: partial Spearman r, adjusted for age, sex, education, scanner, tracer and the PET-MRI gap.
  Report r for each method and NBS − voxel with a bootstrap CI.
- Also exploratory: animal fluency and trail making B within the impaired group (demented + MCI); APOE ε4.
- Not used: MMSE and CDR sum of boxes (circular with the groups); FreeSurfer volumes (same MRI).

## 5. Decision rule (PROPOSAL, awaiting the supervisor)

- Primary contrast: demented vs CDR 0 stable. The MCI and progressor contrasts have fewer patients and
  are descriptive only. Primary NBS map: uncentred, unsigned degree. Primary comparator: voxel-wise.
- **Margin** δ = 0.05 (AUC or Dice units; the supervisor to confirm). For each difference D = NBS −
  comparator with a 95% CI:
  - CI entirely above 0: **NBS better**;
  - CI entirely below 0: **comparator better**;
  - CI includes 0 and lies within ±δ: **practically equivalent**;
  - CI includes 0 and extends beyond ±δ: **inconclusive**.
  - If a CI excludes 0 but the difference is smaller than δ, keep the sign-based verdict and report the size.
- **Positive claim ("NBS more informative")** needs all three of:
  1. Test 1: NBS better than voxel;
  2. Test 1: NBS better than parcel;
  3. Test 2: NBS **not clearly less reproducible** than voxel, meaning the lower CI bound of the Dice
     difference is above −δ.
- **Multiplicity.** All three conditions must hold for the claim (an intersection-union test), so each can
  be tested at 5% without inflating the error of the claim. No Holm correction is needed. Test 3, the
  centred and single-direction maps, other k values, ventricle exclusion and the other contrasts are
  exploratory and labelled as such, without correction.

## 6. Confounds and limits

- `exp(-W)` is computed from the same parcel values as map (b). Overlap between them is expected, not a
  finding.
- There is no motion or image-quality covariate. Both atrophy and motion rise with impairment, and both
  change Jacobians. Add an image-quality covariate as a sensitivity analysis if one exists.
- The Jacobian excludes the affine part, so head size is mostly removed. Deformation is still larger near
  CSF, which favours ventricle-adjacent parcels in every map, and in degree most of all.
- The key comes from grey-matter VBM, which does not cover CSF expansion. That penalises any map driven by
  ventricles. This is intended, but it should be stated.
- Group sizes differ, so power differs across contrasts. Missing amyloid is not random. There is a single
  dataset and no external replication.

## 7. Execution order (costs are rough estimates)

| # | Step | Cost (estimate) |
|---|------|-----------------|
| 1 | Supervisor decides the PROPOSALS (key, margin, decision rule); freeze them in `DECISIONS.md` | meeting |
| 2 | Get the Wang 2015 peak table (or the Dickerson regions), apply the 8 mm rule, save the key as CSV | 1 day, light |
| 3 | Python NBS on `outputs/nbs/sim_500/similarities.mat` (17.7 GB, MATLAB v7.3/HDF5, dataset `similarity_matrices`, h5py shape 1219 × 1908 × 1908 float32, uncompressed); must match the existing `.mat` components. **Read in chunks of parcel rows** (e.g. 100 rows × all subjects ≈ 0.9 GB) and fit the GLM per chunk. Never load the whole stack: the MATLAB code does, and peaks at ~29 GB | medium: ~10-20 GB RAM only with chunking; time unknown (the 500-permutation MATLAB runs took 1.7-4.2 h) |
| 4 | Correlate uncentred degree with parcel \|t\| (redundancy check) | light |
| 5 | Voxel GLM from `outputs/subjects_parcels` (4.3 GB) and the smoothed native map | medium: ~5-10 GB RAM, < 1 h |
| 6 | Test 1 (primary): 1,000 bootstraps, each repeating steps 3 and 5. Time 10 bootstraps first, then decide | **heavy**: possibly many CPU-hours |
| 7 | Test 2: 200 splits | heavy |
| 8 | Read the outcomes from `/nilab-nexus` CSVs (read-only) into a project-local table, ±365 days | light |
| 9 | Test 3 (exploratory): 50 cross-fitted splits, signed scores | medium |
| 10 | Sensitivity analyses and the report | medium |

## 8. Open questions for the supervisor

1. Is Wang et al. 2015 (8 mm around peaks) the right single source? Is there a Jacobian/DBM-based AD map
   we should prefer? Is a fallback to Dickerson 2009 (cortex only) acceptable?
2. Margin δ = 0.05: is it sensible for AUC and Dice, given that test 1's precision is unknown?
3. Should NBS have to beat parcel-wise as well as voxel-wise for a positive claim?
4. Primary NBS map: uncentred (what was found) or centred (the only version that could carry information
   beyond the parcel mean)?
5. Is there an OASIS-3 image-quality or motion measure to use as a covariate?
6. Is the bootstrap cost of steps 6-7 acceptable, or should we use fewer resamples?
