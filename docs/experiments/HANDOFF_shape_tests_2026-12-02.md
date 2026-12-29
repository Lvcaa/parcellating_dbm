# Handoff: is the Wasserstein-similarity null result a method problem or a data problem?

Written 2026-12-02 at the end of a long session, for a fresh Claude Code chat. Read `.claude/CLAUDE.md` first
(shared machine, mentor mode: explain before coding, small modular scripts, no vibe coding).

## Where we are (established, do not re-derive)

Pipeline: subject T1 → ANTs SyN warp to MNI152 1 mm → log-Jacobian → values of each of 1908 parcels of
`atlas_FSL.nii.gz` (~500 voxels each) → per subject, a 1908×1908 similarity matrix exp(−W1) where
W1 = mean |difference of the two parcels' 500 sorted quantiles|; "centred" = parcel mean subtracted first.

Contrasts: healthy (CDR 0 stable, 551) vs demented (225, primary), progressor (135), MCI (73);
groups in `data/clinical_groups.json`. Effects are signed healthy minus patients.

Results so far (all exploratory except the frozen answer-key test):
- **Edges reduce to parcel summaries.** Predicting each subject's edge from the two parcels' mean and SD
  (same-shape Gaussian W1) gives subject-level r = 1.00 uncentred and 0.96 centred (SD only), in all contrasts.
  Controlling for that prediction removes 76-94% (uncentred) and 38-69% (centred) of the deep-structure effect.
- Parcel distributions look bell-shaped: mean-absolute-deviation / SD ≈ 0.81 (Gaussian 0.80), median over
  parcels and subjects.
- Effects concentrate in deep structures; uncentred hubs sit at the lateral-ventricle border (voxel-wise shows
  expansion there); a ventricle covariate removes about half the effect (demented, MCI), ~5% (progressor).
- Only healthy vs demented replicates in split halves; progressor ≈ noise, MCI weak.
- Pre-registered answer key (Wang 2015 peaks, 44 parcels): AUC voxel 0.82 > parcel 0.79 > NBS uncentred 0.75 >
  centred 0.54. A GCN on the centred graphs gains nothing over ridge on mean + SD, and its real graph does no
  better than a shuffled graph.

Working hypothesis (untested): within-parcel log-Jacobian distributions carry almost no shape information
beyond mean and SD, because the warps are smooth and the parcels small and tissue-pure. So the open question:
**method problem or data problem?**

## The four tests to run (in this order; plan each with the user before coding)

| # | Question | Test | "Data problem" would look like |
|---|---|---|---|
| 1 | Is there shape information at all? | Per parcel and subject: skewness, excess kurtosis, a bimodality measure (e.g. bimodality coefficient) of the raw log-Jacobian values; then group differences (healthy vs demented first) with the same GLM covariates | Near-Gaussian everywhere, shape statistics not different between groups beyond what mean/SD explain |
| 2 | How smooth are the warps? | Effective smoothness (FWHM) of the log-Jacobian maps, e.g. FSL `smoothest` on GLM residuals (4D) or on a sample of subjects; then resels per parcel (parcel volume / FWHM³) | FWHM of several mm → only a handful of independent samples per parcel |
| 3 | Could the method work in principle? | Simulation: in real subjects, plant a realistic *uneven* effect in chosen parcels (e.g. shift only half of a parcel's voxels, or add a bimodal component) of known size; rebuild those edges; compare detection power of Wasserstein edges vs parcel mean + SD. **Fix effect sizes, parcels and the success criterion in writing before running** | If Wasserstein wins on planted uneven effects, the method is fine and our data lacks such effects; if not even then, it is the method |
| 4 | Is it the registration? | Find the exact SyN settings that produced the warps (regularisation, iterations, update/total field variance) | Strong field smoothing = shape removed by design |

Test 4 needs a human first: the warps' provenance is **not recorded**. `README.md` describes
`scripts/registration/run_ants_jacobian.py` with `antsRegistrationSyNQuick.sh`, but that script is no longer in
the repo, and `/home/lucagalli/Data/our-data/subjects-reg/<sub>/Reg_/` (files `_SyN0GenericAffine.mat`,
`_SyN1Warp.nii.gz`, …, dated Jan 2026) has no command log. Ask the user who ran the registration and how.

## Inputs (paths)

- Per-subject raw values: `outputs/subjects_parcels/<sub>/<sub>.npz` → `values` (float32, all kept voxels, parcel
  by parcel), `offsets` (parcel i = `values[offsets[i]:offsets[i+1]]`), `parcel_ids`. Voxel order within a parcel
  = `np.flatnonzero(atlas.ravel() == label)`, verified to rebuild the ANTs log-Jacobian exactly.
- Full log-Jacobian maps are not stored; rebuild from the npz, or recompute from a warp:
  `CreateJacobianDeterminantImage 3 <_SyN1Warp.nii.gz> out.nii.gz 1 0` (log, not geometric; ~2 s per subject).
- Atlas `atlas_FSL.nii.gz` (MNI 1 mm); parcel labels / side / region / purity:
  `outputs/nbs/results/clinical_groups/sim_500/parcel_regions_degree.csv` (rows = `outputs/nbs/sim_500/parcel_order.txt`).
- Similarity stacks: `outputs/nbs/sim_500{,_centered}/similarities.mat` (HDF5, 1219×1908×1908 float32, 17.7 GB,
  not chunked: read blocks of ~23 parcel rows for the needed subjects).
- Design / covariates: `outputs/nbs/sim_500/design_matrix.txt` (intercept, unhealthy, 3 scanner dummies, age,
  male, education; rows in `subjects.txt` order; `stack_index` in the groups JSON is 1-based).
- Reusable code: `scripts/experiments/centered_checks/` (`common.stacked_t` = batched GLM t for many weightings,
  `common.t_with_edge_covariate`, `subject_data.parcel_mean_sd`, `edges.edge_pass`, `contrasts.load` builds the
  design for any healthy-vs-X contrast).
- Previous results: `outputs/experiments/centered_checks/{report.json, contrasts/report.json}`,
  `outputs/experiments/gcn/report.json`.

## Rules

- Shared machine: check `uptime`, `free -g`, `nvidia-smi` before heavy jobs; `nice -n 19`, ≤ 16 threads; never
  touch other users' processes. Python: `.venv/bin/python` (FSL's python has nbformat/jupyter).
- `/home/lucagalli/Data/our-data` and `/nilab-nexus` are read-only inputs: never move, delete or write there.
- Log new decisions (especially test 3's simulation design) in `docs/experiments/DECISIONS_experiments.md` under the 2026-12-02
  "EXPERIMENT" heading, as exploratory, **before** running. Do not commit unless the user asks.
- Report results with their limits; the user wants concise, checked claims (adjectives backed by numbers).
- Status doc for the supervisor (Claude Docs): https://claude.ai/artifact/VcgqG7C8Yh12icwAGhoDkc
