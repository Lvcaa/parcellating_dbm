# NBS vs voxel-wise morphometry: matched-cohort results

Results for the OHBM abstract. Numbers checked against `outputs/` on 2026-12-10.

**Question:** do NBS components on Wasserstein similarity networks show something beyond the regional atrophy
that voxel-wise analysis already finds?

## Setup

| | |
|---|---|
| Cohort | 984 OASIS-3: stable 551, progressor 135, MCI 73, dementia 225 (`data/clinical_groups.json`) |
| Design | same subjects, covariates (age at MRI, sex, education, scanner) and log-Jacobians for both methods |
| Voxel-wise | FSL randomise, TFCE, 1,000 permutations, FWE p < 0.05 |
| NBS | exp(−W1) between parcel log-Jacobian distributions, 1,908 parcels, t > 3.1, 500 permutations |
| Uncentred | W1 on raw distributions: sees mean + shape |
| Centred | each parcel's mean removed before W1: sees only shape and spread |

Direction: **dir −1** = lower similarity in the more impaired group; **dir +1** = higher.

## Pipeline

| Step | Script | Output |
|---|---|---|
| Clinical groups | `scripts/preprocessing/build_clinical_groups.py` | `data/clinical_groups.json` |
| NBS | `scripts/nbs/run_group_contrasts.sh` → `run_nbs_groups.m` | `outputs/nbs/results/clinical_groups/{sim_500,sim_500_centered}/*.mat` |
| Voxel-wise TFCE | `scripts/voxelwise/run_tfce.sh` (design from `scripts/nbs/export_nbs_design.py`) | `outputs/voxelwise/irbio_run/results/` |
| Parcel Dice, coverage | `scripts/analysis/compare_nbs_tfce.py` | `outputs/analysis/nbs_vs_tfce/<version>/ours/summary_standard.csv` |
| Voxel Dice | `scripts/analysis/voxel_dice_thresholds.py` | `outputs/analysis/voxel_dice/<version>/ours/summary.csv` |
| Edge types | `scripts/analysis/edges_vs_voxelwise.py` | `outputs/analysis/edges_vs_voxelwise/<version>/ours/summary_*.csv` |
| Parcel Cohen's d | `scripts/nbs/summarize_nbs_effects.py`, `scripts/voxelwise/summarize_tstat_parcels.py` | `outputs/nbs/effects*/parcel_d.csv`, `outputs/voxelwise/parcel_d_ours.csv` |
| ρ, p-values, uncentred vs centred | `verify_abstract.py` (**scratchpad only, not yet in the repo**) | printed |

## 1. What each method finds

TFCE volumes = significant voxels (1 mm³). NBS: edges (p); % = parcels touched by the dir −1 component.

| Contrast | TFCE loss | TFCE gain | Uncentred dir −1 | % parcels | Uncentred dir +1 | Centred dir −1 | Centred dir +1 |
|---|---|---|---|---|---|---|---|
| Dementia vs stable | 165.1 cm³ | 9.5 cm³ | 80,577 (<0.002) | 99.6 | 6,134 (<0.002) | 35,307 (<0.002) | 27,178 (<0.002) |
| Dementia vs progressor | 38.9 | 5.3 | 22,338 (<0.002) | 88.8 | 4,318 (0.004) | 8,321 (<0.002) | 11,320 (<0.002) |
| Progressor vs stable | 16.6 | 0 | 4,084 (0.018) | 57.5 | – | 4,639 (0.038) | – |
| Dementia vs MCI | 10.0 | 0 | 4,966 (<0.002) | 58.4 | – | – | 4,661 (0.046) |
| MCI vs stable | 8.5 | 0 | 15,128 (<0.002) | 82.2 | – | 8,336 (0.008) | – |

p < 0.002 = no permutation exceeded the observed component (500 permutations).

## 2. Agreement with voxel-wise (observed, chance in brackets)

| Contrast | TFCE parcels inside NBS | NBS-only parcels | Parcel Dice U | Parcel Dice C | Voxel Dice U | Voxel Dice C | ρ d U | ρ d C |
|---|---|---|---|---|---|---|---|---|
| Dementia vs stable | 100% | 990 | 0.64 (0.48) | 0.59 | 0.45 (0.18) | 0.42 (0.18) | 0.16 | 0.04 |
| Dementia vs progressor | 99.7% | 1,532 | 0.49 (0.16) | 0.37 | 0.25 (0.04) | 0.10 (0.04) | 0.10 | 0.04 |
| Progressor vs stable | 87% | 885 | 0.31 (0.13) | 0.23 | 0.09 (0.02) | 0.01 (0.02) | 0.08 | 0.07 |
| Dementia vs MCI | 90% | 1,003 | 0.24 (0.07) | 0.10 | 0.20 (0.01) | n/a | 0.03 | −0.01 |
| MCI vs stable | 100% | 1,467 | 0.29 (0.05) | 0.17 | 0.19 (0.01) | 0.03 (0.01) | 0.04 | −0.01 |

U = uncentred, C = centred (parcel Dice chance is the same for U and C).
- **Parcel Dice:** parcels with any significant voxel (k of them) vs the k NBS parcels with highest degree, both directions.
- **Voxel Dice:** dir −1 degree map thresholded to the same volume as the TFCE volume-loss map.
- **ρ d:** Spearman across 1,908 parcels of parcel-mean Cohen's d, NBS vs voxel-wise.
- Centred dementia vs MCI has no dir −1 component, so there is no voxel Dice for it.

**Reading:** NBS contains almost all atrophic parcels but adds ~900–1,500 more. Agreement is above chance
but drops quickly outside dementia vs stable, and effect sizes barely correlate. Centred is lower on every
column; centred progressor voxel Dice is below chance.

## 3. Where do NBS edges sit? (dir −1 components, % of edges, chance in brackets)

"On" = parcel with significant voxel-wise volume loss. Chance = shuffle on/off labels, edges fixed.

| Contrast | U off–off | U on–off | U on–on | C off–off | C on–off | C on–on |
|---|---|---|---|---|---|---|
| Dementia vs stable | **5** (29) | 53 (50) | **42** (22) | **3** (29) | 33 (50) | **63** (22) |
| Dementia vs progressor | **43** (75) | **52** (23) | 6 (2) | **44** (75) | **46** (23) | 10 (2) |
| Progressor vs stable | **48** (76) | **50** (22) | 3 (2) | 69 (76) | 28 (22) | 3 (2) |
| Dementia vs MCI | **60** (87) | **39** (12) | 2 (0.4) | – | – | – |
| MCI vs stable | **63** (90) | **35** (10) | 2 (0.3) | 81 (90) | 17 (10) | 2 (0.3) |

Bold = outside the chance range (t > 3.1, cut 0).

**Reading:** edges between two non-atrophic parcels are rare; most edges touch at least one atrophic parcel.
The "extra" NBS parcels are mostly partners of atrophic ones. In dementia vs stable, centred edges are even more
concentrated on atrophic parcels, so centring does not remove the link to atrophy.

## 4. Uncentred vs centred NBS

| Contrast | Parcel Dice (both dirs) | Chance from coverage | ρ parcel d |
|---|---|---|---|
| Dementia vs stable | 0.998 | 0.998 | 0.17 |
| Dementia vs progressor | 0.95 | 0.94 | 0.20 |
| Progressor vs stable | 0.67 | 0.61 | 0.17 |
| Dementia vs MCI | 0.65 | 0.62 | 0.22 |
| MCI vs stable | 0.83 | 0.80 | 0.18 |

Chance = expected Dice of two random parcel sets of the same sizes (2ab / N(a+b)).

**Reading:** the high parcel overlap only reflects that both components cover most of the brain.
Effect sizes per parcel differ (ρ ≈ 0.2), so the two variants carry different information.

## Caveats

- One cohort (OASIS-3), no replication.
- Cohen's d is descriptive (converted from t; not an inferential test).
- The NBS–voxel comparisons mix dir −1 only (voxel Dice, edge types) and both directions (parcel Dice, coverage); each is labelled above.
- The registration transform type cannot be confirmed: no ANTs setting reproduces the stored warps.
- ρ values and section 4 come from a scratchpad script; move it into `scripts/analysis/` before sharing.
