# Decisions: exploratory experiments

Moved here from `docs/paper/DECISIONS.md` on 2026-12-03 (text unchanged) to keep the main decision log for the core
analysis. Everything here is exploratory. Other experiment logs: `docs/experiments/TEMP_shape_tests_decisions.md`,
`scripts/experiments/gcn/decisions_exp.md`.

## 2026-12-02

### NBS biological evaluation: frozen before any comparison map was computed

Plan: `docs/experiments/PLAN_nbs_biological_evaluation.md`. The supervisor is away, so these choices were made by Claude
(AI assistant) at the research assistant's request. They have **not been reviewed by the supervisor**. The
NBS hubs had already been seen (plan §1); no voxel/parcel/NBS comparison against the key had been computed. If
the supervisor later changes something, add a new entry and report both versions, the later one as post hoc.

**Answer key (Test 1)**
- Source: Wang et al. 2015, Transl Neurodegener 4:6, Table 3: the only 4 peaks, all AD < controls (MNI):
  (-30,-10,-28), (34,-8,-30), (-8,-48,32), (4,34,-12). The paper was read in full (PMC4381413).
  Dickerson 2009 is not used: its full text could not be read.
- Key = kept parcels with at least one voxel centre within **8 mm** (Euclidean) of a peak.
  `atlas_FSL.nii.gz` is MNI152 1 mm (sform code 4), so no coordinate conversion is needed.
  This gives **44 key parcels** (checked: only the parcel count was computed, nothing else). 12 mm (79 parcels)
  is a sensitivity analysis. No regions are added by hand.
- Why: the source is single, published and verified. 44 positives are enough for a ranking AUC.

**Maps (demented vs CDR 0 stable, design from `shared_results/nbs_biological_evaluation/05_design/`)**
- Voxel: each subject's log-Jacobian is smoothed **8 mm FWHM inside the parcel mask** (normalised convolution:
  smooth(values × mask) / smooth(mask)), then a voxel GLM with the same design. 8 mm is the usual DBM/VBM
  kernel; 4 mm is a sensitivity analysis.
- **Primary voxel comparator = a-parcel**: per parcel, the fraction of voxels with |t| > 3.1 from the smoothed
  voxel t-map. Why: it is in the same units as NBS (parcels) and is likewise a count of supra-threshold units.
  a-native (voxel-level AUC, key voxels = within 8 mm of a peak) is secondary.
- Parcel map = per parcel, **max(|t| of the parcel mean, |t| of the parcel SD)**: one map that sees both kinds
  of change that the edges can see.
- NBS map = **uncentred**, unsigned degree: largest component at t > 3.1 in each direction, degrees summed.
  Centred and single-direction maps are secondary.
- Python NBS validation: edge sets must equal the stored MATLAB components. Differences are allowed only for edges
  with |t − 3.1| < 1e-4 (float rounding); anything else stops the analysis.
- Ties in rankings: average ranks.

**Tests and decision rule** (plan §4-5, adopted as written)
- Test 1: ranking AUC (primary), precision at k = 95 (secondary). 1,000 subject bootstraps resampled within
  group; percentile 95% CI of each paired difference.
- Test 2: 200 split halves stratified by group × scanner; Dice of the top 95 (primary), Spearman ρ (secondary).
- Margin **δ = 0.05**. A positive claim needs all three: NBS > voxel (Test 1), NBS > parcel (Test 1), and the
  lower CI bound of the Dice difference NBS − voxel > −0.05. No multiplicity correction (intersection-union).
- Prediction: NBS will not meet the claim.

**Test 3 (exploratory)**
- Amyloid: `Centiloid_fSUVR_TOT_CORTMEAN` (both tracers; tracer is a covariate), closest PET within ±365 days
  of MRI, in CDR 0 at MRI (stable + progressor): n = 526. Why: the fBP column is PIB-only (n = 336).
- APOE ε4 = carrier (genotype 24, 34 or 44); code 0 = missing.
- Animal fluency (`ANIMALS`) and Trail B (`tmb`, seconds; 300 kept as is) in demented + MCI, nearest visit
  within ±365 days. Spearman is used, so the possible ceiling at 300 matters little.
- Scanner covariate = the scanner columns of the design matrix.

**Image quality**
- No numeric motion/QC measure exists. FreeSurfer QC status (Passed vs Passed with edits, same-day session;
  1154/1219 covered) is a **sensitivity covariate** for Test 1 point estimates only, not for the primary analysis.

**Running**
- `.venv/bin/python`, `nice -n 19`, at most 16 threads, CPU only (the GPU may be used by colleagues).
  Check `free -g` before each heavy step (need ≥ 30 GB available).
- `similarities.mat` is read in chunks of parcel rows; bootstraps and splits are batched within each chunk, so
  the file is read once per test, not once per resample.

### EXPERIMENT: is the centred NBS signal more than parcel spread or ventricle enlargement?

**Exploratory, decided after seeing the centred results** (deep grey structures, caudate and hippocampus
strongest). Not part of the frozen evaluation above and not pre-registered; report as post hoc.
Contrast: demented vs CDR 0 stable (776 subjects, design from `05_design/`).
1. Spread: does a spread-only model of the edges (centred W1 = |SD_A − SD_B|·c for equal shapes) reproduce the
   centred effect, and does an effect survive with it as an edge-wise covariate?
2. Ventricles: does the effect survive a per-subject ventricle covariate (mean log-Jacobian in the
   Harvard-Oxford lateral-ventricle mask, thr 25)?
3. Reproducibility: 200 split halves stratified by group × scanner, as in Test 2 above.
4. Answer key: the maps and metrics of Test 1 above, computed with the frozen definitions; the centred map is a
   secondary map there, as already stated.
