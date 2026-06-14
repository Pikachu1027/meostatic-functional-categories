# Result Tables for "From Bodily Consequences to Functional Categories in a Minimal Homeostatic Agent"

These tables summarize the current local result files for the functional-category paper. They are working tables for manuscript drafting and should be regenerated or checked again immediately before submission.

## Table 1. Experiment Progression

| Stage | Descriptive name | Seeds | Core question | Main result | Boundary |
|---|---:|---:|---|---|---|
| 1 | Hindsight affordance replay | 2 | Can accidental successful interactions become reusable worker affordances? | Iterative hindsight replay reached 1.000 mean success; no replay reached 0.000. | Relabeling used reached resource identity. |
| 2 | Unlabeled consequence category discovery | 5 | Can categories be discovered from bodily consequences without true need labels? | Selected K = 4 in all seeds; alignment = 1.000; success = 1.000. | Consequence vectors were clean. |
| 3 | Noisy consequence category discovery | 5 | Does discovery survive continuous noisy side effects? | Selected K = 4 in all seeds; alignment = 1.000; success = 1.000. | Still a controlled Y-maze. |
| 4 | Held-out resource generalization | 5 | Do categories generalize to unseen resource surface variants? | Held-out assignment = 1.000; held-out success = 1.000. | Held-out variants are synthetic surface features. |
| 5 | Neural consequence interface | 5 | Can discovered categories be distilled into neural manager and worker modules? | Worker acc = 1.000; manager acc = 1.000; task success = 1.000. | Clustering remains explicit; not end-to-end RL. |
| 6 | Pre-submission strengthening audit | 5 | Are the clean results causal, structure-tracking, and boundary-mapped? | Interchange follows injected source = 1.000; K tracks 3/4/5. | Noise sweep remains synthetic. |

Note: Stage 1 is a foundation-stage affordance-learning demonstration and was run with two seeds. The core category-discovery and causal-boundary audits use five seeds.

## Table 2. Hindsight Affordance Replay

Source: `paper2_functional_category_data/results_grid_v226_hindsight_affordance_replay/v226_gate_result.json`

| Condition | Worker forced-option success | Valid choice rate | Mean task success |
|---|---:|---:|---:|
| Supervised full ceiling | 1.000 | 1.000 | 1.000 |
| Random explore, no replay | 0.000 | 0.000 | 0.000 |
| Hindsight replay BC | 0.967 | 0.967 | 0.972 |
| Hindsight replay iterative | 1.000 | 1.000 | 1.000 |

Interpretation: replay is not a minor optimization; it is the mechanism that converts accidental success into a callable affordance.

## Table 3. Unlabeled and Noisy Consequence Category Discovery

Sources:

- `paper2_functional_category_data/results_grid_v229_unsupervised_functional_categories/v229_gate_result.json`
- `paper2_functional_category_data/results_grid_v229b_noisy_consequence_categories/v229b_gate_result.json`

| Condition | Seeds | Selected K | Alignment | Fair diagonal score | Task success | Best control fair score | Skill-blind success | Body-blind success |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Clean consequence discovery | 5 | [4,4,4,4,4] | 1.000 | 1.000 | 1.000 | 0.339 | 0.248 | 0.246 |
| Noisy consequence discovery | 5 | [4,4,4,4,4] | 1.000 | 1.000 | 1.000 | 0.330 | 0.251 | 0.246 |

Interpretation: functional categories are recoverable from bodily consequence geometry, including when that geometry is noisy and includes side effects.

## Table 4. Held-Out Resource Generalization

Source: `paper2_functional_category_data/results_grid_v231_heldout_resource_generalization/v231_gate_result.json` and `aggregate_metrics.csv`

| Condition | Held-out assignment | Held-out task success | Mixed task success | Category-shuffle success | Body-blind success |
|---|---:|---:|---:|---:|---:|
| Consequence main | 1.000 | 1.000 | 1.000 | 0.307 | 0.247 |
| Surface-only control | 0.150 | 0.203 | 0.231 | 0.248 | 0.244 |
| Shuffled consequence control | 0.300 | 0.266 | 0.332 | 0.212 | 0.252 |
| Random category control | 0.400 | 0.390 | 0.280 | 0.185 | 0.244 |

Interpretation: held-out resource variants are classified by bodily consequence rather than by surface features. Corrupting consequences or using surface-only features removes the generalization advantage.

## Table 5. Neural Consequence Interface

Source: `paper2_functional_category_data/results_grid_v230_neural_consequence_interface/v230_gate_result.json` and `task_metrics_aggregate.csv`

| Metric | Value |
|---|---:|
| Seeds | 5 |
| Selected K by seed | [4,4,4,4,4] |
| Post-hoc category alignment | 1.000 |
| Worker final accuracy | 1.000 |
| Manager final accuracy | 1.000 |
| Main normal task success | 1.000 |
| Best control normal success | 0.363 |
| Body-zero success | 0.246 |
| Body-shuffle success | 0.252 |
| Category-shuffle success | 0.000 |

Interpretation: the discovered categories are not merely readable. They are used by the neural control interface. Removing body input or corrupting category input destroys the control chain.

## Table 6. Neural Interface Control Modes

Source: `paper2_functional_category_data/results_grid_v230_neural_consequence_interface/task_metrics_aggregate.csv`

| Condition | Evaluation mode | Success rate |
|---|---|---:|
| Neural consequence main | normal | 1.000 |
| Neural consequence main | body_zero | 0.246 |
| Neural consequence main | body_shuffle | 0.252 |
| Neural consequence main | category_zero | 0.247 |
| Neural consequence main | category_shuffle | 0.000 |
| Neural consequence main | category_random | 0.248 |
| Action-only neural control | normal | 0.254 |
| Shuffled-consequence neural control | normal | 0.324 |
| Random-cluster neural control | normal | 0.322 |

## Table 7. Pre-submission Strengthening Audits

Source: `paper2_functional_category_data/results_grid_v232_presubmission_strengthening/`

| Audit | Main metric | Mean (SD) | Interpretation |
|---|---|---:|---|
| Interchange intervention | Behavior follows injected source category | 1.000 (0.000) | Category behaves like an interchangeable causal variable. |
| Interchange control | Behavior follows base body state after injection | 0.000 (0.000) | Action is not simply locked to the base body state. |
| Random category control | Random category matches source | 0.217 (0.126) | Random injection is close to four-way chance. |
| Variable-K audit | Exact K recovery across true K = 3, 4, 5 | 1.000 (0.000) | K-selection tracks structure rather than always returning four. |
| Low-noise consequence curve | Held-out success at noise 0.03 and 0.08 | 1.000 (0.000) / 1.000 (0.000) | Clean success is stable under low noise. |
| Mid-noise consequence curve | Held-out success at noise 0.32 and 0.45 | 0.836 (0.013) / 0.681 (0.028) | The audit reveals graded degradation rather than only saturation. |
| High-noise consequence curve | Held-out success at noise 0.60 and 0.80 | 0.516 (0.027) / 0.448 (0.055) | The mechanism has a measurable failure boundary. |

Interpretation: the final audit turns the toy system from a single saturated success point into a controlled boundary map.

## Current Claim Boundary

The tables support the following paper-level claim:

> In a controlled homeostatic Y-maze task, unlabeled bodily consequences can be organized into functional categories, and those discovered categories can be distilled into neural modules that causally mediate body-conditioned action.

They do not support:

- open-ended biological evolution;
- subjective consciousness;
- current LLM self-state awareness;
- end-to-end RL emergence of the full pipeline;
- robustness in large ecological environments.
