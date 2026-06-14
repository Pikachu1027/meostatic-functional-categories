# V2.31 Held-Out Resource Functional Generalization

Question: does the discovered category encode resource identity, or does it generalize by bodily consequence?

Train resources: two seen surface variants per function.
Held-out resources: one unseen surface variant per function.

Controls: surface-only, shuffled consequence, random category, body-blind, category-shuffle.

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
  "Gate_2_K_Selected_Not_Hardcoded": true,
  "Gate_3_Heldout_Function_Assignment": true,
  "Gate_4_Heldout_Task_Generalization": true,
  "Gate_5_Surface_Control_Fails": true,
  "Gate_6_Shuffled_Consequence_Control_Fails": true,
  "Gate_7_Category_Interface_Necessary": true,
  "main_heldout_assignment_mean": 1.0,
  "main_heldout_success_mean": 1.0,
  "surface_control_success_mean": 0.20343999999999998,
  "shuffled_control_success_mean": 0.2656,
  "random_control_success_mean": 0.39008000000000004,
  "category_shuffle_success_mean": 0.30744,
  "Gate_8_Overall_Pass": true
}
```