# Project documentation

## NBS and voxel-wise DBM

The paper compares deformation-based similarity networks with voxel-wise TFCE in 984 OASIS-3 participants.

- [Analysis decisions](paper/DECISIONS.md) cover cohort selection, the 1,908-parcel atlas, similarity measures, and sensitivity analyses.
- [Matched-cohort results](paper/nbs_vs_voxelwise_report.md) link the reported metrics to scripts and outputs. The report uses 500 NBS permutations and 1,000 TFCE permutations.

## Exploratory work

- [Experiment decisions](experiments/DECISIONS_experiments.md) and [biological evaluation plan](experiments/PLAN_nbs_biological_evaluation.md)
- [Shape tests](experiments/TEMP_shape_tests_decisions.md) and [handoff notes](experiments/HANDOFF_shape_tests_2026-12-02.md)
- [Normative deviation plan](experiments/PLAN_normative_deviation_feasibility.md) and [graph analysis ideas](experiments/Notes.md)
- [Experiment scripts and model-specific decision logs](../scripts/experiments/README.md)

## Earlier workflows

- [Connected-atlas workflow](legacy/SUPPORTED_WORKFLOW.md) and [earlier pipeline checklist](legacy/PIPELINE_STEPS.md) describe weighted-degree analysis.
- [Atlas build](legacy/atlas_1000_nocsf_build_log.md), [voxel validation](legacy/atlas_1000_voxel_validation_2026-10-04.md), and [parcellation checks](legacy/TO_DO_CHECKS.md) document earlier atlas work.
- [October NBS setup](legacy/NBS_MATLAB_SETUP.md) and [run 01](legacy/nbs_runs/2026-10-09_run_01.md) cover the 944-parcel test split.
- [August analysis report](legacy/Partial_Report_Ludovico_29_Aug_26.md) and [pipeline issues](legacy/REPORT_ISSUES.md) record earlier results and limitations.

The parcellation scripts use [label_lookup.csv](label_lookup.csv) and [high_memory_labels.txt](high_memory_labels.txt) at their current paths.
