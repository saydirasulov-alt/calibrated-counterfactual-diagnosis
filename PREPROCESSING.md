# Data Preprocessing

This document specifies the raw-to-feature pipeline for every real dataset used in
the paper, so the full reproducibility chain is **public raw data -> documented
features -> reported results**. Each step is implemented as a standalone, runnable
module under `src/preprocessing/` whose logic is identical to the corresponding
experiment script (no hidden transforms).

| Dataset | Module | Raw source (not redistributed) | Output |
|---|---|---|---|
| CASAS hh101-hh110 | `preprocess_casas.py` | https://casas.wsu.edu/datasets/ | `results/casas_windows.csv` |
| LBNL FDD Fan Coil Unit | `preprocess_lbnl.py` | https://faultdetection.lbl.gov/data/ | `results/lbnl_features.csv` |
| HomeC (UMass Smart*) | `preprocess_homec.py` | UMass Smart* HomeC | `results/homec_episodes.csv` |

Each module runs without raw data via a built-in self-test on synthetic input:

```bash
python src/preprocessing/preprocess_casas.py --selftest
python src/preprocessing/preprocess_lbnl.py  --selftest
python src/preprocessing/preprocess_homec.py --selftest
```

## 1. CASAS (event streams -> 50-event windows)

1. **Parse.** Read raw `date,time,place,state,act` rows; build a chronologically
   sorted event table with clock-hour and epoch-second columns.
2. **Event signatures.** Per event, derive booleans: outside-door OPEN, generic
   open/close, ON/OFF, night-door (door OPEN at clock hours 2-3), 2-second
   same-location burst (1.8-2.2 s gap), and away-motion (any motion inside a
   `Leave_Home -> Enter_Home` span).
3. **Windowing.** Non-overlapping 50-event tumbling windows. Each window yields 13
   generic count features (per-location event counts for the six rooms, plus
   `n_events, n_uniq_loc, n_on, n_off, n_open, n_close, dur_s`) and 3 rule-signature
   features (`f_time_nightdoor, f_interval_burst2s, f_span_awaymotion`).
4. **Proxy labels** (disclosed; NOT ground-truth faults): `AbnormalDoorEvent` if
   night-door >= 1, else `SensorDegradation` if burst >= 4, else
   `OccupancyModeConflict` if away-motion >= 3, else `Normal`.

Output schema (18 columns) is byte-identical to the shipped `results/casas_windows.csv`.

## 2. LBNL FDD Fan Coil Unit (simulation channels -> labeled rows)

1. **Map scenarios.** Each `FCU_<scenario>.csv` maps to one of 7 fault classes
   (FaultFree, SensorBias, ValveStuck, ValveLeak, DamperStuck, Fouling,
   AirflowRestriction).
2. **Clean.** Coerce the 29 raw FCU channels to numeric; drop rows with any missing
   channel.
3. **Physics features (7).** Cooling/heating setpoint deltas, cooling/heating valve
   position-vs-command mismatch, damper mismatch, discharge-vs-return and
   mixed-vs-outdoor air temperature differences.
4. **Leakage-controlled split.** Within each scenario the first 70% of time steps
   are `train`, the last 30% `test` (no future-into-past leakage). Per-class train
   balancing is a downstream modeling choice and stays in `lbnl_experiment.py`.

## 3. HomeC / UMass Smart* (1 Hz stream -> 5-minute episodes)

1. **Clean.** Strip column names; coerce 11 appliance `[kW]` channels, house total,
   and temperature to numeric.
2. **Aggregate.** 300-second (5-minute) episodes: appliance means, house mean/max/std,
   temperature mean.
3. **Physics-grounded labels** (priority EnergyAnomaly > Phantom > Normal):
   `StandbyPhantomLoad` (wine/office draw in the LBNL One-Watt idle band) and
   `EnergyAnomaly` (house mean > mu + 2 sigma, NREL building-performance).
4. **Temporal split.** Single home, so first 70% train / last 30% test (temporal CV,
   not cross-home).

**Honest leakage caveat.** In the published (exploratory) HomeC run the idle-band
quantiles and house mu/sigma are estimated over the full episode set, including the
test segment. HomeC is therefore reported as exploratory only. A leakage-free
re-run fits all thresholds on the training segment; `preprocess_homec.py
--leakage-free` does exactly this. See manuscript Sec. 6.3 and `ontology_prototype/
docs_limitations.md`.
