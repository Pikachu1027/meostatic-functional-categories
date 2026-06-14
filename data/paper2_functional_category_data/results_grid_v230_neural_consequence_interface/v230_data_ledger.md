# V2.30 Neural Consequence Interface

Timestamp: 2026-06-08T02:23:43
Mode: full
Device: cuda
Seeds: 1, 2, 3, 4, 5

## Core Result
- diagnostic_interpretation: strong_positive
- selected_k_by_seed: [4, 4, 4, 4, 4]
- main_alignment_mean: 1.000
- main_success_rate_mean: 1.000
- worker_final_acc_mean: 1.000
- manager_final_acc_mean: 1.000
- best_control_success_rate_mean: 0.363

## Gate Summary
```json
{
  "mode": "full",
  "device": "cuda",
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
  "Gate_Selected_K_Not_Forced_Four": true,
  "Gate_Cluster_Aligns_With_Need_PostHoc": true,
  "Gate_Neural_Worker_Manager_Trained": true,
  "Gate_Task_Uses_Neural_Interface": true,
  "Gate_Body_Causal_Use": true,
  "Gate_Category_Causal_Use": true,
  "Gate_Overall_V230_Pass": true,
  "diagnostic_interpretation": "strong_positive",
  "main_alignment_mean": 1.0,
  "main_success_rate_mean": 1.0,
  "main_fair_diag_mean": 1.0,
  "worker_final_acc_mean": 1.0,
  "manager_final_acc_mean": 1.0,
  "best_control_success_rate_mean": 0.363037109375,
  "best_control_fair_diag_mean": 0.3599853515625,
  "body_zero_success_rate_mean": 0.24609375,
  "body_shuffle_success_rate_mean": 0.25205078125,
  "category_shuffle_success_rate_mean": 0.0
}
```
