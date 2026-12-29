# TEMP decisions: shape tests (2026-12-02, exploratory)

Temporary file at the user's request (not DECISIONS.md). Written by Claude **before** running test 3 and test 4.

## Test 3: planted uneven effects (simulation), fixed before running

- Subjects: the 551 healthy (CDR 0 stable) only, so there is no real group effect. 3 random splits (seeds 0-2)
  into fake patients (225) and fake controls (326). Covariates as in the real design (scanner, age, sex, education).
- Parcels: 60 planted + 60 null, drawn at random (seed 0) from parcels with purity >= 0.8.
- Spatial unevenness: per planted parcel, a fixed random direction (seed 0); voxels ranked by their projection on it.
  - **E1 half**: the upper 50% of voxels shifted by +delta (contiguous half).
  - **E2 focal**: the upper 20% shifted by +delta (focal, lesion-like).
  - E1/E2 delta set so the parcel-mean shift = d x (between-subject SD of that parcel's mean in healthy);
    **d = 0.2 and 0.4**.
  - **E3 pure shape**: E2 with delta = 1 x the subject's within-parcel SD, then values re-centred and re-scaled so
    the parcel's mean and SD are unchanged (only shape changes). Not biological; a method check.
- Edges rebuilt exactly as in the pipeline (500 quantiles, (i+0.5)/n levels, W1 = mean |quantile difference|,
  similarity exp(-W1)), uncentred and centred.
- Scores per parcel:
  - Wasserstein: fraction of the parcel's 1907 edges with |t| > 3.1 (NBS-like degree).
  - Mean+SD: max(|t mean|, |t SD|) (as the frozen parcel map).
  - (descriptive only) skew: |t skew|.
- Outcome: AUC planted vs null parcels, averaged over the 3 splits.
- **Success criterion**: "the method can work" if Wasserstein AUC - Mean+SD AUC >= 0.05 in E1 or E2 at either d.
  "It is the method" if Wasserstein does not reach Mean+SD even in E3.
- Known limit: null parcels' rows include edges to planted parcels (~3% of edges), as in a real NBS.

## Test 4: registration variants (no record of the original settings)

- Inputs: `subjects-reg/<sub>/<sub>_ses-V01_T1w-brain-enhanced.nii.gz` (local; byte-identical to the
  nilab-nexus `outputs/` copy for sub-0006). nilab-nexus is only read, never written.
- Outputs only under `outputs/experiments/shape_tests/test4/`.
- First reproduce the original on a few subjects (antsRegistrationSyNQuick.sh to whole-head MNI152_T1_1mm,
  as the warped brain extent suggests), checking against the stored log-Jacobian.
- Variants (all to MNI152 1 mm): template brain vs whole head; SyN total-field variance 0 vs default 3
  (less regularisation); full antsRegistrationSyN.sh vs Quick.
- Pilot sample (subjects, settings) and the readouts are fixed in this file before running.

### Added after the reproduction attempt (sub-0001), before the pilot

- Reproduction failed. SyNQuick to the whole-head template breaks the affine (z scale 0.47, warped-template
  r = 0.44). Brain-template variants reach voxel r 0.53-0.60 with the stored log-Jacobian, while a repeat of the
  same run gives r = 0.995. The original settings stay unknown.
- Variants for the pilot (script `scripts/experiments/shape_tests/test4_register.sh`): `quick_brain`,
  `antspy_syn`, `full_brain`, `full_brain_lowreg`, plus the stored `original` warps.
- Pilot: 16 subjects = the first 8 demented and the first 8 CDR 0 stable in `clinical_groups.json` order.
  4 registrations in parallel, 4 threads each, nice 19.
- Readouts per variant:
  - sanity: warped-to-template r in the MNI brain mask; share of parcel voxels with non-finite log-J (folding);
  - FWHM, from standardised residuals around the variant's voxel mean over the 16 subjects;
  - median resels per parcel;
  - median |skew|, median excess kurtosis, share BC > 0.555;
  - median voxel SD within parcel.
- No group test: 16 subjects are for a look at how settings change smoothness/shape, not at effects.

### Test 4b: smoothing dose-response (2026-12-03, before running; replaces the stopped 4-variant pilot)

User request: check whether strong field smoothing removes shape. Only the SyN smoothing changes.
- Inputs (read only): nexus `outputs/<sub>/ses-V01/anat/<sub>_ses-V01_T1w-enhanced.nii.gz` (whole head) and
  `_T1w-brainmask.nii.gz` (dilated 2 voxels, copy in our outputs). Template: whole-head MNI152_T1_1mm,
  mask MNI152_T1_1mm_brain_mask_dil.
- Step A, once per subject: Rigid + Affine, MI, masks, 1000x500x250x100, shrink 8x4x2x1, sigmas 3x2x1x0.
- Step B, per variant, initialised with A: SyN[0.1, su, st], CC radius 4, 100x70x50x20 (full resolution included),
  same masks. Variants (su, st): (0.5,0), (1.5,0), (3,0) = ANTs default, (6,0), (3,1).
- Subjects: 8 = first 4 demented + first 4 CDR 0 stable (clinical_groups.json order). 4 jobs x 4 threads, nice 19.
- Readouts per variant, plus the stored original warps:
  - sanity: warped-template r in the brain mask; share of parcel voxels with Jacobian <= 0;
  - FWHM (residuals around the variant mean over the 8 subjects), median resels per parcel;
  - median within-parcel SD, median |skew|, median excess kurtosis, share BC > 0.555;
  - between-subject agreement of parcel skew (mean pairwise r of subjects' parcel-skew vectors):
    anatomy repeats across subjects, registration noise does not.
- Reading: "smoothing removes shape" if |skew|/kurtosis fall and FWHM rises with su while the between-subject
  agreement does not fall at low su. If shape rises at low su but agreement falls, the extra shape is noise.
- 2026-12-03, changed before any result (time limit): 4 subjects (first 2 demented + first 2 CDR 0 stable),
  su in {0.5, 3, 6}, st = 0. The (1.5,0) and (3,1) variants dropped. Readouts unchanged.

### Test 4b outcome (2026-12-03)

- **Affine failed for sub-0019 and sub-0024** (both demented): warped-template r ~ 0 (original warps 0.78-0.79),
  affine scales 0.88/1.08/1.41 and 1.05/1.03/0.98. The pre-specified 4-subject summary
  (outputs/experiments/shape_tests/test4b/summary.json) is therefore **invalid**. Logs are empty (no --verbose).
- Post hoc, the 2 valid subjects (sub-0001, sub-0004, healthy): median |skew| 0.34-0.38 and kurtosis -0.38 to -0.44
  at su 0.5, 3 and 6 (original 0.34-0.35, -0.28/-0.29). Smoothing changes the deformation amount (log-J SD
  0.10 -> 0.25 -> 0.31; higher with stronger smoothing), not the shape. Weak smoothing fits the template worse
  (r 0.70 vs 0.80-0.84). n = 2: a look, not a result.
- To fix before any rerun: initialise the affine better (antsAI or the nexus affine_to_MNI .mat), add --verbose,
  and reject any subject with warped-template r < 0.7.
