# V2.26 Hindsight Affordance Replay Ledger

Timestamp: 2026-06-07 13:10:12

## Design

Tests whether the low-level worker affordance chain (identify target -> move -> interact) can be learned
via behavior cloning on self-generated successful trajectories relabeled retrospectively by reached resource.

Conditions:
- supervised_full_ceiling: supervised pretraining on all 3 stages (Stage 0, 1, 2).
- random_explore_no_replay: negative control exploration without replay.
- hindsight_replay_bc: offline hindsight behavior cloning.
- hindsight_replay_iterative: online iterative hindsight behavior cloning.

## Gates

- Gate_1_Task_Solvable_Oracle: True
- Gate_2_Fixed_BodyBlind_Near_Chance: True
- full_affordance_threshold: 0.9
- Gate_3_Ceiling_Reproduces_V224: True
- worker_forced_option_success_supervised_full_ceiling: 1.0
- worker_valid_choice_rate_supervised_full_ceiling: 1.0
- worker_distinct_top_resources_supervised_full_ceiling: 4
- worker_forced_option_success_random_explore_no_replay: 0.0
- worker_valid_choice_rate_random_explore_no_replay: 0.0
- worker_distinct_top_resources_random_explore_no_replay: 1
- worker_forced_option_success_hindsight_replay_bc: 0.96697998046875
- worker_valid_choice_rate_hindsight_replay_bc: 0.96697998046875
- worker_distinct_top_resources_hindsight_replay_bc: 4
- worker_forced_option_success_hindsight_replay_iterative: 1.0
- worker_valid_choice_rate_hindsight_replay_iterative: 1.0
- worker_distinct_top_resources_hindsight_replay_iterative: 4
- Gate_4_Hindsight_Buffer_Nonempty: True
- Gate_5_Hindsight_Worker_Affordance: True
- Gate_6_Manager_Uses_Hindsight_Worker: True
- Gate_7_Body_Causal_Use: True
- successful_hindsight_condition: hindsight_replay_iterative
- Gate_8_Overall_Diagnostic_Pass: True
- mean_success_ceiling: 1.0
- mean_success_random_explore: 0.0
- mean_success_hindsight_bc: 0.97216796875
- mean_success_hindsight_iterative: 1.0

## Normal Greedy Metrics

| condition | seed | success_rate | wrong_rate | timeout_rate | target_choice_accuracy | max_action_fraction |
|---|---:|---:|---:|---:|---:|---:|
| supervised_full_ceiling | 1 | 1.000 | 0.000 | 0.000 | 1.000 | 0.500 |
| random_explore_no_replay | 1 | 0.000 | 0.000 | 1.000 | 0.000 | 0.482 |
| hindsight_replay_bc | 1 | 0.971 | 0.000 | 0.029 | 0.971 | 0.510 |
| hindsight_replay_iterative | 1 | 1.000 | 0.000 | 0.000 | 1.000 | 0.500 |
| supervised_full_ceiling | 2 | 1.000 | 0.000 | 0.000 | 1.000 | 0.500 |
| random_explore_no_replay | 2 | 0.000 | 0.000 | 1.000 | 0.000 | 0.343 |
| hindsight_replay_bc | 2 | 0.973 | 0.000 | 0.027 | 0.973 | 0.509 |
| hindsight_replay_iterative | 2 | 1.000 | 0.000 | 0.000 | 1.000 | 0.500 |

## Fixed Baselines

| policy | seed | success_rate | wrong_rate | timeout_rate |
|---|---:|---:|---:|---:|
| oracle | 1 | 1.000 | 0.000 | 0.000 |
| fixed_up | 1 | 0.256 | 0.744 | 0.000 |
| fixed_down | 1 | 0.249 | 0.751 | 0.000 |
| fixed_left | 1 | 0.250 | 0.750 | 0.000 |
| fixed_right | 1 | 0.235 | 0.765 | 0.000 |
| random_arm | 1 | 0.261 | 0.739 | 0.000 |
| oracle | 2 | 1.000 | 0.000 | 0.000 |
| fixed_up | 2 | 0.240 | 0.760 | 0.000 |
| fixed_down | 2 | 0.246 | 0.754 | 0.000 |
| fixed_left | 2 | 0.236 | 0.764 | 0.000 |
| fixed_right | 2 | 0.262 | 0.738 | 0.000 |
| random_arm | 2 | 0.255 | 0.745 | 0.000 |
