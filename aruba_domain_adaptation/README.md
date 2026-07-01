# Cross-home activity-recognition domain adaptation (Tulum2 -> Aruba)

CASAS activity datasets. Strict common label space {Leave_Home, Enter_Home, Wash_Dishes,
Meal_Preparation, Eating} (Panel A) and +Bed_to_Toilet harmonization (Panel B). Home-agnostic
sensor-type episode features. Frozen temporal Aruba test. Findings: zero-shot limited
(source-only 0.290, CORAL 0.383 [+0.092, CI above zero]); target-only 5% dominates (0.574);
source POOLING causes negative transfer (-0.093 [-0.117,-0.048]) but pretrain->fine-tune is
neutral (+0.003 [-0.084,0.067]); conclusion robust to harmonization. See manuscript Sec 6.2 + App E.
Results: aruba_da_results.json.
