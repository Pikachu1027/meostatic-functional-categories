# V2.29 Unsupervised Functional Category Discovery

Timestamp: 2026-06-08T01:02:11
Mode: pilot
Seeds: 1, 2, 3, 4, 5

## Core Result
- diagnostic_interpretation: strong_positive
- selected_k_by_seed: [4, 4, 4, 4, 4]
- main_alignment_mean: 1.000
- main_fair_diag_mean: 1.000
- main_success_rate_mean: 1.000
- best_control_fair_diag_mean: 0.339

## Gate Summary
```json
{
  "mode": "pilot",
  "seeds": [
    1,
    2,
    3,
    4,
    5
  ],
  "n_seeds": 5,
  "selected_k_by_seed": [
    4,
    4,
    4,
    4,
    4
  ],
  "selected_k_mean": 4.0,
  "Gate_Data_Completeness": true,
  "Gate_No_Label_Leakage": true,
  "Gate_Unsupervised_Discovery_Not_Collapsed": true,
  "Gate_Selected_K_Not_Forced_Four": true,
  "Gate_Cluster_Aligns_With_Need_PostHoc": true,
  "Gate_Consequence_Necessary": true,
  "Gate_Fair_Category_Causal": true,
  "Gate_Task_Uses_Discovered_Categories": true,
  "Gate_Overall_V229_Pass": true,
  "diagnostic_interpretation": "strong_positive",
  "main_alignment_mean": 1.0,
  "main_fair_diag_mean": 1.0,
  "main_success_rate_mean": 1.0,
  "best_control_fair_diag_mean": 0.3394775390625,
  "skill_blind_success_rate_mean": 0.24833984375,
  "body_blind_success_rate_mean": 0.246484375
}
```
