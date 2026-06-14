# V2.29B Noisy Consequence Functional Category Discovery

Timestamp: 2026-06-08T01:41:09
Mode: full
Seeds: 1, 2, 3, 4, 5

## Mechanism Change From V2.29
- Consequence vectors are continuous, noisy, and include side effects.
- K is selected by a silhouette criterion over K=2..8, not by a fixed target of four.
- Evaluation samples noisy bodily consequences and scores whether the target deficit is actually the dominant improvement.

## Core Result
- diagnostic_interpretation: strong_positive
- selected_k_by_seed: [4, 4, 4, 4, 4]
- main_alignment_mean: 1.000
- main_fair_diag_mean: 1.000
- main_success_rate_mean: 1.000
- best_control_fair_diag_mean: 0.330

## Gate Summary
```json
{
  "mode": "full",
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
  "Gate_Overall_V229B_Pass": true,
  "diagnostic_interpretation": "strong_positive",
  "main_alignment_mean": 1.0,
  "main_fair_diag_mean": 1.0,
  "main_success_rate_mean": 1.0,
  "best_control_fair_diag_mean": 0.33037109375,
  "skill_blind_success_rate_mean": 0.250634765625,
  "body_blind_success_rate_mean": 0.246142578125
}
```
