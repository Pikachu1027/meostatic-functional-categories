# V2.32 Pre-submission Strengthening Audits

This run adds three compact audits requested after external review:

1. Interchange intervention: inject the category associated with a source body state into a different base body state and test whether action follows the injected category.
2. Variable-deficit K-selection: repeat category discovery with 3, 4, and 5 true deficits.
3. Degradation curve: sweep consequence noise to show where the mechanism stops being cleanly recoverable.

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
  "Gate_1_Data_Complete": true,
  "Gate_2_Interchange_Follows_Injected_Category": true,
  "Gate_3_Interchange_Not_Base_Driven": true,
  "Gate_4_Random_Category_Not_Sufficient": true,
  "Gate_5_K_Selection_Tracks_3_4_5": true,
  "Gate_6_Low_Noise_Succeeds": true,
  "Gate_7_High_Noise_Degrades": true,
  "Gate_8_Degradation_Curve_Has_Midrange": true,
  "interchange_follows_source_mean": 1.0,
  "interchange_follows_base_mean": 0.0,
  "random_category_matches_source_mean": 0.21666666666666665,
  "variable_k_exact_rate": 1.0,
  "low_noise_success_mean": 1.0,
  "high_noise_success_mean": 0.4822222222222222,
  "midrange_degradation_points": 22,
  "Gate_9_Overall_Pass": true
}
```