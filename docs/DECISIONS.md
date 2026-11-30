# Decisions

Choices made for the NBS analysis on Wasserstein similarities. Add new entries
with a date; if a choice changes, add a new entry instead of rewriting the old one.

## 2026-11-29

### Atlas and parcels
- Atlas: `atlas_FSL.nii.gz`, one labelled image with 1917 parcels (0 = background).
- Drop the 9 parcels with fewer than 15 voxels, leaving **1908**. This cutoff is
  separate from the quantile count. Check later whether any significant NBS
  component depends on the smallest parcels.

### Similarity
- Approximate Wasserstein-1 between parcel log-Jacobian values, then `exp(-W)`.
- **500 quantiles**, matching the median parcel size (500 voxels; mean 478,
  range 16-743). The earlier 15 matched the 15-voxel parcels of the 83k atlas.
- Checked on one subject (`sub-0001`) against 1500 quantiles: median distance
  error 0.001% with 500, against 0.53% with 15.
- Interpolation: 131 of 1908 parcels (6.9%) change point count by more than 30%
  (130 stretched, under 385 voxels; 1 squeezed, over 714). 92 have under 250
  voxels, 42 under 100.
- Planned check, set before seeing results: save voxel counts; if significant NBS
  edges cluster on small parcels, rerun without parcels under 100 voxels.

### Pipeline steps
- Step 1 (`scripts/preprocessing/extract_parcel_values.py`) saves **raw** parcel
  values to `outputs/subjects_parcels/`, with one `manifest.json` at its root.
  Quantiles are computed in step 2.
- Step 1 processes every row with a warp and nothing in `excluded`, whatever its
  label or education. Cohort selection happens later.

### Cohort table
- File: `data/database_finale_verified.csv` (not in git), built by
  `scripts/preprocessing/build_cohort_table.py`.
- `age at visit` is the age on the MRI day: `AgeatEntry + MRI day / 365.25`.
- Do not use ages from the shared `database_finale_labels_corrette.csv`: they
  were assigned by row position and many are wrong.
- **Healthy**: CDR 0 at every recorded visit. **Unhealthy**: CDR above 0 at any
  visit, including subjects who started above 0 and never rose.
- Excluded: `sub-0753` (no CDR score), `sub-0847` (damaged T1w copy).
- `/nilab-nexus` is read-only.

### Not decided yet
- Age and sex matching: later. The cohort table stays unmatched.
- Where MATLAB runs for NBS.
- Whether OASIS-3 documentation itself defines Healthy/Unhealthy this way.

## 2026-11-30

### NBS cohort and model
- Use **every subject** with a matrix and complete covariates: 1219 (4 of 1223
  lack education).
- Later, if there is time: try age and sex matching (within ±1 year, same sex;
  a preview gave 408 per group).
- Covariates: scanner, age, sex, education.
- Scanner is coded from the matched raw scan: TrioTim (reference), Biograph mMR,
  MAGNETOM Vida, and one group for both 1.5T models (Sonata, Avanto).
- Inputs built by `scripts/graph_building/prepare_nbs_inputs.py` into
  `outputs/nbs/<similarity folder name>/`.
