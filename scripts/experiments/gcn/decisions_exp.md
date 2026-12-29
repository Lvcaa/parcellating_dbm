# GCN experiment: decisions (fixed before any training)

Written 2026-12-02, before any graph was built or any model trained. Exploratory ("last resort") experiment,
decided after the NBS evaluation (`docs/experiments/DECISIONS_experiments.md`, 2026-12-02) found NBS not more informative than
voxel-wise. Anything changed after seeing results must be added below with a date and reported as post hoc.

## Question

Does a graph convolutional network that sees each subject's **centred Wasserstein similarity graph**
classify better than a linear model on parcel **mean + SD** log-Jacobian, the same information without a graph?

## Contrasts (reference = healthy = CDR 0 stable, 551)

| Healthy vs | Patients | Role |
|---|---|---|
| demented | 225 | **primary** |
| progressor | 135 | secondary (Vida only in healthy, 54 vs 0) |
| mci | 73 | descriptive only (AUC uncertain by about ±0.07) |

Groups from `data/clinical_groups.json`; label 1 = patient. Covariates from
`outputs/nbs/sim_500_centered/design_matrix.txt` (scanner ×3, age, male, education), rows in stack order.

## Inputs

- Node features: parcel mean log-Jacobian (1 per node) from `outputs/subjects_parcels/*.npz`.
  Residualised on the covariates **within each training fold** (fit on train, applied to test), then
  z-scored per parcel with training statistics.
- Graph: the subject's centred similarity (`outputs/nbs/sim_500_centered/similarities.mat`). Each edge is first
  residualised on the covariates (fit once per contrast on all its subjects, **covariates only, never labels**;
  a deliberate departure from in-fold fitting, which would need 25 passes over 17.7 GB). Then each node keeps its
  **k = 16** most similar other nodes (binary edges), symmetrised (union), self-loops added,
  GCN normalisation D^-1/2 (A + I) D^-1/2.

## Models (identical folds)

| Name | What it is |
|---|---|
| `ridge_mean` | L2 logistic regression on parcel means (inner 5-fold CV over 10 C values, AUC) |
| `ridge_mean_sd` | same on means + SDs: **the bar to beat** |
| `gcn_identity` | GCN with no edges (self-loops only): what the GCN layers add without a graph |
| `gcn_population` | GCN, one graph for everyone: per node, the k partners most often chosen in the training subjects |
| `gcn_own` | GCN, each subject's own graph: **the question** |
| `gcn_shuffled` | `gcn_own` with each subject's node labels randomly permuted: same graph shape, wrong anatomy |

GCN architecture (fixed): GCNConv(1→16) → ReLU → dropout 0.5 → GCNConv(16→16) → ReLU → mean + max readout (32)
→ Linear(32→1). AdamW, lr 0.005, weight decay 5e-4, batch 32, class-weighted BCE (pos_weight = n_neg/n_pos),
at most 200 epochs, early stopping on inner-validation AUC (20% of the training fold, stratified), patience 20.
No hyperparameter tuning after seeing results.

## Evaluation

- 5-fold CV × 5 repeats, stratified by group × scanner; seeds 0-4; the same splits for every model.
- Metric: ROC AUC on each test fold (25 values per model).
- Paired difference per fold, tested with the Nadeau-Bengio corrected resampled t-test (df = 24), two-sided α = 0.05.
- **Positive claim (primary contrast only)**: `gcn_own` > `ridge_mean_sd` **and** `gcn_own` > `gcn_shuffled`,
  both significant. Secondary and descriptive contrasts are reported with the same numbers, without a claim.
- Scanner check: AUC recomputed on test subjects from scanners present in both groups (from the same
  predictions, no retraining).
- Prediction: `gcn_own` will not beat `ridge_mean_sd` (edges added nothing in the corrected kernel-ridge baseline).

## Running

GPU (RTX 5090; check `nvidia-smi` first and do not start if a colleague is using it), `nice -n 19` for the
CPU parts. Order: `graphs.py` (one pass per contrast, about 5 min), then `train.py`, then `evaluate.py`.
Outputs in `outputs/experiments/gcn/`. Nothing here has been run yet.
