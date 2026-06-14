# Data Manifest for "From Bodily Consequences to Functional Categories in a Minimal Homeostatic Agent"

This manifest records the curated data package for the manuscript draft:

`PAPER2_FUNCTIONAL_CATEGORY_DISCOVERY_DRAFT.md`

Curated data directory:

`self_state_signaling_mvp/paper2_functional_category_data/`

The curated directory is a copied snapshot of the original local result folders. Original result folders should remain unchanged.

Numeric verification file:

`self_state_signaling_mvp/PAPER2_NUMERIC_VERIFICATION.md`

This file regenerates the manuscript's headline values directly from the local JSON/CSV result files.

## Included Experiments

### 1. Hindsight Affordance Replay

Curated path:

`paper2_functional_category_data/results_grid_v226_hindsight_affordance_replay/`

Original path:

`results_grid_v226_hindsight_affordance_replay/`

Key files:

- `v226_gate_result.json`: gate summary and headline metrics.
- `v226_data_ledger.md`: human-readable ledger.
- `metrics_by_condition_seed_mode.csv`: task metrics by condition, seed, body mode, and action-selection mode.
- `forced_option_audit.csv`: worker forced-option audit.
- `fixed_baselines.csv`: fixed policy baselines.
- `replay_buffer_metrics.csv`: replay-buffer diagnostics.
- `training_curves.csv`: training curves.

Headline values:

- Seeds: 1, 2. This stage is a foundation-stage affordance-learning demonstration; later category-discovery and causal-boundary audits use five seeds.
- Random exploration without replay: mean success 0.000.
- Hindsight replay BC: mean success 0.972.
- Hindsight replay iterative: mean success 1.000.

### 2. Unlabeled Consequence Category Discovery

Curated path:

`paper2_functional_category_data/results_grid_v229_unsupervised_functional_categories/`

Original path:

`results_grid_v229_unsupervised_functional_categories/`

Key files:

- `v229_gate_result.json`: gate summary and headline metrics.
- `v229_data_ledger.md`: human-readable ledger.
- `cluster_alignment_by_seed_condition.csv`: post-hoc category alignment.
- `discovery_cluster_selection_metrics.csv`: unsupervised K-selection metrics.
- `fair_category_outcome_matrix_by_seed_condition.csv`: fair category outcome matrix.
- `fair_category_summary_aggregate.csv`: aggregate fair category scores.
- `normal_task_metrics_by_seed_condition.csv`: task success metrics.
- `control_metrics_by_seed_condition.csv`: control summary.
- `label_leakage_audit.json`: leakage audit.
- `run_v229_unsupervised_functional_categories.py`: exact local script used for the run.

Headline values:

- Seeds: 1, 2, 3, 4, 5.
- Selected K by seed: [4, 4, 4, 4, 4].
- Main alignment mean: 1.000.
- Main fair diagonal mean: 1.000.
- Main success rate mean: 1.000.
- Best control fair diagonal mean: 0.339.

### 3. Noisy Consequence Category Discovery

Curated path:

`paper2_functional_category_data/results_grid_v229b_noisy_consequence_categories/`

Original path:

`results_grid_v229b_noisy_consequence_categories/`

Key files:

- `v229b_gate_result.json`: gate summary and headline metrics.
- `v229b_data_ledger.md`: human-readable ledger.
- `cluster_alignment_by_seed_condition.csv`: post-hoc category alignment.
- `discovery_cluster_selection_metrics.csv`: unsupervised K-selection metrics.
- `fair_category_outcome_matrix_by_seed_condition.csv`: fair category outcome matrix.
- `fair_category_summary_aggregate.csv`: aggregate fair category scores.
- `normal_task_metrics_by_seed_condition.csv`: task success metrics.
- `control_metrics_by_seed_condition.csv`: control summary.
- `label_leakage_audit.json`: leakage audit.
- `run_v229b_noisy_consequence_categories.py`: exact local script used for the run.

Headline values:

- Seeds: 1, 2, 3, 4, 5.
- Selected K by seed: [4, 4, 4, 4, 4].
- Main alignment mean: 1.000.
- Main fair diagonal mean: 1.000.
- Main success rate mean: 1.000.
- Best control fair diagonal mean: 0.330.

### 4. Held-Out Resource Generalization

Curated path:

`paper2_functional_category_data/results_grid_v231_heldout_resource_generalization/`

Original path:

`results_grid_v231_heldout_resource_generalization/`

Key files:

- `v231_gate_result.json`: gate summary and headline metrics.
- `v231_data_ledger.md`: human-readable ledger.
- `aggregate_metrics.csv`: aggregate metrics across five seeds.
- `summary_by_seed_condition.csv`: per-condition, per-seed metrics.
- `cluster_selection_by_seed.csv`: unsupervised K-selection diagnostics.
- `heldout_catalog_assignments.csv`: held-out and seen resource category assignments.
- `sample_eval_episodes.csv`: sampled evaluation episodes.
- `run_v231_heldout_resource_generalization.py`: exact local script used for the run.

Headline values:

- Seeds: 1, 2, 3, 4, 5.
- Selected K by seed: [4, 4, 4, 4, 4].
- Main held-out assignment mean: 1.000.
- Main held-out success mean: 1.000.
- Surface-only control success mean: 0.203.
- Shuffled-consequence control success mean: 0.266.
- Category-shuffle success mean in the main condition: 0.307.

### 5. Neural Consequence Interface

Curated path:

`paper2_functional_category_data/results_grid_v230_neural_consequence_interface/`

Original path:

`results_grid_v230_neural_consequence_interface/`

Key files:

- `v230_gate_result.json`: gate summary and headline metrics.
- `v230_data_ledger.md`: human-readable ledger.
- `task_metrics_aggregate.csv`: aggregate neural task metrics by condition and evaluation mode.
- `task_metrics_by_seed_condition_mode.csv`: per-seed neural task metrics.
- `training_metrics_by_seed_condition.csv`: worker and manager training metrics.
- `cluster_alignment_by_seed_condition.csv`: post-hoc category alignment.
- `discovery_cluster_selection_metrics.csv`: unsupervised K-selection metrics.
- `fair_category_outcome_matrix_by_seed_condition_mode.csv`: fair category outcome matrix.
- `fair_category_summary_by_seed_condition_mode.csv`: fair category summary.
- `label_leakage_audit.json`: leakage audit.
- `run_v230_neural_consequence_interface.py`: exact local script used for the run.

Headline values:

- Seeds: 1, 2, 3, 4, 5.
- Selected K by seed: [4, 4, 4, 4, 4].
- Worker final accuracy mean: 1.000.
- Manager final accuracy mean: 1.000.
- Main normal success rate: 1.000.
- Body-zero success rate: 0.246.
- Body-shuffle success rate: 0.252.
- Category-shuffle success rate: 0.000.

### 6. Pre-submission Strengthening Audit

Curated path:

`paper2_functional_category_data/results_grid_v232_presubmission_strengthening/`

Original path:

`results_grid_v232_presubmission_strengthening/`

Key files:

- `v232_gate_result.json`: gate summary and headline metrics.
- `v232_data_ledger.md`: human-readable ledger.
- `v232_interchange_by_seed.csv`: interchange intervention metrics by seed.
- `v232_interchange_pairs.csv`: source/base pair-level interchange results.
- `v232_variable_k_by_seed.csv`: variable-deficit K-selection results.
- `v232_variable_k_aggregate.csv`: aggregate K-selection summary.
- `v232_degradation_curve_by_seed.csv`: consequence-noise degradation curve by seed.
- `v232_degradation_curve_aggregate.csv`: aggregate degradation curve.
- `v232_k_selection_details.csv`: K-sweep diagnostic details.
- `run_v232_presubmission_strengthening.py`: exact local script used for the run.
- `paper2_figures/figure_degradation_curve_v232.png`: manuscript figure for the consequence-noise degradation curve.
- `paper2_figures/figure_degradation_curve_v232.svg`: vector version of the same figure.

Headline values:

- Seeds: 1, 2, 3, 4, 5.
- Interchange follows injected source category mean: 1.000.
- Interchange follows base body state mean: 0.000.
- Random category matches source mean: 0.217 (SD 0.126), close to the four-way chance level of 0.25.
- Variable-K exact recovery rate across true K = 3, 4, 5: 1.000.
- Low-noise held-out success mean: 1.000 (SD 0.000 at noise 0.03 and 0.08).
- High-noise held-out success mean: 0.482 across noise 0.60 and 0.80.
- Noise sweep: held-out success falls from 1.000 at noise 0.03/0.08 to 0.448 (SD 0.055) at noise 0.80.

## Reproducibility Notes

The curated package includes raw metric CSV files and scripts for the later category-discovery experiments. It does not replace the full project history. For the full evolution narrative, consult:

`EXPERIMENT_EVOLUTION_REPORT.md`

Before submission, regenerate the paper tables directly from the curated CSV and JSON files, then compare the regenerated values against `PAPER2_FUNCTIONAL_CATEGORY_DISCOVERY_TABLES.md`.

## Claim Boundary

These data support a controlled functional-category discovery claim. They do not support claims of open-ended natural evolution, subjective consciousness, or end-to-end reinforcement learning emergence.
