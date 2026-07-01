# LBNL FCU command-point counterfactual — pilot checkpoint

## 1. Schema audit (FCU CSV, 30 columns, 1-min, 525,600 rows/file/year)
Command points (intervention variables): FCU_CVLV_DM (cooling valve cmd),
FCU_HVLV_DM (heating valve cmd), FCU_DMPR_DM (damper cmd), RMCLGSPT/RMHTGSPT
(zone setpoints), FCU_CTRL/FAN_CTRL (mode/fan). Position sensors: FCU_CVLV,
FCU_HVLV, FCU_DMPR. Response/observed: RM_TEMP (zone), FCU_DAT/MAT/RAT (air temps),
FCU_DA_CFM/OA_CFM (airflow), FCU_CLG_GPM/EWT/RWT (water), FCU_SPD/WAT (fan), humidities.

## 2. Circularity check (the key question) — PASS
In VLVStuck_Cooling_0 the valve COMMAND still varies (std 0.487) while the valve
POSITION is stuck at 0 (std 0.000); the controller keeps demanding cooling but the
valve does not respond, and the zone overheats (RM_TEMP mean 70.7 -> 77.8, max 103 F).
=> The command point does NOT define the fault label; the fault is the command->position
decoupling. The command is therefore a legitimate independent intervention variable, not a
circular label feature. (Command-vs-position MISMATCH is circular for classification, but
we use command->response for the counterfactual task.)

## 3. Honesty scope
The command is set by a feedback controller (not randomized), so command and response are
confounded by the control loop. Results will be reported as an "observationally estimated
command-point counterfactual", never as a true randomized causal effect.

## 4. Missingness — 0 missing cells in both files.

## 5. Factual persistence baseline (predict RM_TEMP[t+h] = RM_TEMP[t]); the floor to beat
h=5min MAE 0.077 (FF) / 0.091 (stuck); h=15 0.191/0.235; h=30 0.346/0.440; h=60 0.613/0.797 (F).

## Next (full experiment, pending go-ahead)
Chunk-based over all FCUs; response model on FaultFree; three counterfactual validity checks
(factual reconstruction, intervention sensitivity, placebo/future-command); baselines
(persistence, supervised, command-removed); per-FCU + aggregate with bootstrap CIs.
