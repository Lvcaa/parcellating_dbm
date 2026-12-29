# Experiments (exploratory, not the main analysis)

Follow-up checks run 2026-12-02/03 after the NBS group contrasts. None is pre-registered as part of the main
analysis; report any result from here as exploratory. Outputs go to `outputs/experiments/<folder>/`.
The [matched-cohort report](../../docs/paper/nbs_vs_voxelwise_report.md) lists the scripts for the main analysis.
The [effect-size viewer](external_comparison/nbs_vs_voxelwise_effects.ipynb) uses Dimitri's separate voxel-wise cohort.

| Folder | Question | Decision log |
|---|---|---|
| `centered_checks/` | Is the centred NBS signal more than parcel spread or ventricle enlargement? Also the answer-key evaluation (voxel vs parcel vs NBS AUC) | `docs/experiments/DECISIONS_experiments.md`, plan `docs/experiments/PLAN_nbs_biological_evaluation.md` |
| `gcn/` | Does a GCN on centred similarity graphs beat ridge on parcel mean + SD? | `gcn/decisions_exp.md` |
| `shape_tests/` | Method or data problem? Tests 1-4: shape statistics, smoothness, planted effects, registration | `docs/experiments/TEMP_shape_tests_decisions.md`, handoff `docs/experiments/HANDOFF_shape_tests_2026-12-02.md` |

Known open issues: test 4b registration failed for 2 of 4 subjects (see its decision log); GCN k = 16 has no
recorded rationale; split-half agreement is not referenced to sample size.
