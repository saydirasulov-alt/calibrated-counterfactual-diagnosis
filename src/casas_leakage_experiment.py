"""
CASAS hh101-hh110 leakage-diagnostic experiment.
Addresses reviewer points 1 (label-information leakage) and 3 (fair baselines).

Proxy labels follow the disclosed manuscript rules:
  AbnormalDoorEvent      = OutsideDoor OPEN at clock hour in {2,3}        (TIME rule)
  SensorDegradation      = same-sensor bursts at ~2.0 s inter-event gap   (INTERVAL rule)
  OccupancyModeConflict  = motion during a Leave_Home -> Enter_Home span  (SPAN rule)

Feature configurations under leave-one-home-out CV:
  FULL    = generic + 3 rule-signature features
  DECONF  = generic only
  -time / -interval / -span = leave-one-rule-out
  NEGCTRL = FULL features, labels permuted
Plus GBT / RandomForest / LogReg on the SAME features (fair baseline).
NO fabricated numbers.
"""
import os, json, numpy as np, pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import f1_score

rng = np.random.default_rng(42)
import argparse as _ap; _p=_ap.ArgumentParser(); _p.add_argument("--data-dir",default="data/casas"); _p.add_argument("--output-dir",default="results"); _ARGS,_=_p.parse_known_args(); DIR = _ARGS.data_dir
HOMES = [f"hh1{n:02d}" for n in range(1, 11)]
CLASSES = ["Normal", "AbnormalDoorEvent", "SensorDegradation", "OccupancyModeConflict"]
# Primary macro-F1 is over the three classes with usable support; AbnormalDoorEvent
# (3 episodes total in the raw hh101-hh110 streams) is excluded from the primary metric
# and reported separately. The 4-class macro-F1 is retained as a sensitivity value.
PRIMARY = ["Normal", "SensorDegradation", "OccupancyModeConflict"]
LOCS = ["Bedroom", "Kitchen", "LivingRoom", "Bathroom", "WorkArea", "OutsideDoor"]
WIN = 50

def load(home):
    dates, times, locs, states, acts = [], [], [], [], []
    with open(f"{DIR}/{home}.csv") as fh:
        for ln in fh:
            p = ln.rstrip("\n").split(",")
            if len(p) < 4: continue
            dates.append(p[0]); times.append(p[1]); locs.append(p[2]); states.append(p[3])
            acts.append(p[4] if len(p) >= 5 else "")
    df = pd.DataFrame({"date": dates, "time": times, "place": locs, "state": states, "act": acts})
    ts = pd.to_datetime(df.date + " " + df.time, errors="coerce")
    df = df.assign(ts=ts).dropna(subset=["ts"]).sort_values("ts").reset_index(drop=True)
    df["hour"] = df.ts.dt.hour
    df["sec"] = df.ts.values.astype("int64") / 1e9
    return df

def event_flags(df):
    s = df.state.str.upper()
    df["is_dooropen"] = (df["place"] == "OutsideDoor") & s.str.contains("OPEN")
    df["is_open"]  = s.str.contains("OPEN")
    df["is_close"] = s.str.contains("CLOSE")
    df["is_on"]  = s.str.fullmatch("ON")
    df["is_off"] = s.str.fullmatch("OFF")
    df["night_door"] = df.is_dooropen & df.hour.isin([2, 3])
    gap_prev = df.sec.diff()
    same_loc = df["place"].eq(df["place"].shift())
    df["reg2s"] = same_loc & gap_prev.between(1.8, 2.2)
    base_act = df.act.str.replace(r'=.*', '', regex=True)
    away = np.zeros(len(df), dtype=bool); is_away = False
    for i, a in enumerate(base_act.values):
        if a == "Leave_Home": is_away = True
        elif a == "Enter_Home": is_away = False
        away[i] = is_away
    df["away_motion"] = away & (df.is_on | df.is_off) & (df["place"] != "OutsideDoor")
    df["gap"] = gap_prev.fillna(0.0)
    return df

def windows(df):
    n = (len(df) // WIN) * WIN
    df = df.iloc[:n].copy()
    wid = np.arange(n) // WIN
    df["wid"] = wid
    g = df.groupby("wid")
    out = pd.DataFrame(index=g.size().index)
    for L in LOCS:
        out[f"cnt_{L}"] = g.apply(lambda b, L=L: int((b["place"] == L).sum())) if False else (df.assign(_x=(df["place"]==L).astype(int)).groupby("wid")["_x"].sum())
    out["n_events"] = g.size()
    out["n_uniq_loc"] = g["place"].nunique()
    out["n_on"] = g["is_on"].sum().astype(int)
    out["n_off"] = g["is_off"].sum().astype(int)
    out["n_open"] = g["is_open"].sum().astype(int)
    out["n_close"] = g["is_close"].sum().astype(int)
    out["dur_s"] = g["sec"].last() - g["sec"].first()
    nd = g["night_door"].sum(); rb = g["reg2s"].sum(); aw = g["away_motion"].sum()
    out["f_time_nightdoor"] = nd.astype(int)
    out["f_interval_burst2s"] = rb.astype(int)
    out["f_span_awaymotion"] = aw.astype(int)
    lab = np.where(nd >= 1, "AbnormalDoorEvent",
          np.where(rb >= 4, "SensorDegradation",
          np.where(aw >= 3, "OccupancyModeConflict", "Normal")))
    out["label"] = lab
    return out.reset_index(drop=True)

print("loading + featurizing 10 homes ...")
per_home = {}
for h in HOMES:
    df = event_flags(load(h)); per_home[h] = windows(df)
    vc = per_home[h].label.value_counts()
    print(f"  {h}: {len(per_home[h])} windows | " + " ".join(f"{c}={int(vc.get(c,0))}" for c in CLASSES))

allW = pd.concat(per_home, names=["home"]).reset_index(level=0)
print("\ntotal windows:", len(allW))
print("global class distribution:", {c: int((allW.label == c).sum()) for c in CLASSES})

GENERIC = [f"cnt_{L}" for L in LOCS] + ["n_events","n_uniq_loc","n_on","n_off","n_open","n_close","dur_s"]
F_TIME, F_INT, F_SPAN = "f_time_nightdoor","f_interval_burst2s","f_span_awaymotion"
CONFIGS = {
    "FULL (generic + all 3 rule features)":       GENERIC + [F_TIME,F_INT,F_SPAN],
    "DECONF (generic only, rule features removed)": GENERIC,
    "minus_time (drop night-door)":              GENERIC + [F_INT,F_SPAN],
    "minus_interval (drop 2.0s-burst)":          GENERIC + [F_TIME,F_SPAN],
    "minus_span (drop away-motion)":             GENERIC + [F_TIME,F_INT],
}

def loho_macro(cols, factory, permute=False, home_out=None):
    macros3, macros4, perclass = [], [], {c: [] for c in CLASSES}
    for test_home in HOMES:
        tr = allW[allW.home != test_home]; te = allW[allW.home == test_home]
        Xtr, ytr = tr[cols].values, tr.label.values.copy()
        Xte, yte = te[cols].values, te.label.values
        if permute: ytr = rng.permutation(ytr)
        if len(np.unique(ytr)) < 2: continue
        m = factory(); m.fit(Xtr, ytr); pred = m.predict(Xte)
        m3 = f1_score(yte, pred, labels=PRIMARY, average="macro", zero_division=0)
        macros3.append(m3)
        macros4.append(f1_score(yte, pred, labels=CLASSES, average="macro", zero_division=0))
        if home_out is not None: home_out.append((test_home, round(float(m3), 3)))  # per-home 3-class (Table 11)
        for c in CLASSES:
            if (yte == c).sum() > 0:
                perclass[c].append(f1_score(yte == c, pred == c, zero_division=0))
    pc = {c: round(float(np.mean(v)),3) for c,v in perclass.items() if v}
    return float(np.mean(macros3)), float(np.mean(macros4)), pc

gbt = lambda: HistGradientBoostingClassifier(max_iter=200, learning_rate=0.1, max_depth=6, random_state=42)
# n_estimators=120 matches src/model_run.py and the configuration used for the
# reported fair-baseline numbers; keep the three scripts in sync.
rf  = lambda: RandomForestClassifier(n_estimators=120, random_state=42, n_jobs=-1, class_weight="balanced")
lr  = lambda: make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, class_weight="balanced"))

results = {"experiment": "CASAS hh101-hh110 leakage diagnostic + fair-baseline (reviewer points 1 & 3)",
           "protocol": f"leave-one-home-out CV; {WIN}-event non-overlapping episodes; primary macro-F1 over 3 supported classes (Normal, SensorDegradation, OccupancyModeConflict); 4-class value retained as sensitivity",
           "n_windows": int(len(allW)),
           "class_distribution": {c: int((allW.label == c).sum()) for c in CLASSES},
           "note_doorclass": ("AbnormalDoorEvent (outside-door open at 02-03h) is essentially absent in the RAW "
                              "hh101-hh110 streams (3 windows total), so it cannot be evaluated on this data; only "
                              "SensorDegradation and OccupancyModeConflict carry enough support.")}

print("\n=== A. Leakage diagnosis (GBT), macro-F1 (primary 3-class; 4-class sensitivity) ===")
leak = {}
ph_exposed, ph_blind = [], []   # per-home 3-class for Table 11 (rule-exposed=FULL, rule-blind=DECONF)
for name, cols in CONFIGS.items():
    ho = ph_exposed if name.startswith("FULL") else (ph_blind if name.startswith("DECONF") else None)
    macro3, macro4, pc = loho_macro(cols, gbt, home_out=ho)
    leak[name] = {"macro_f1": round(macro3,3), "macro_f1_4class": round(macro4,3), "per_class_f1": pc, "n_features": len(cols)}
    print(f"  {name:38s} macroF1(3)={macro3:.3f}  macroF1(4)={macro4:.3f}  {pc}")
macro3_nc, macro4_nc, pc_nc = loho_macro(CONFIGS["FULL (generic + all 3 rule features)"], gbt, permute=True)
negctrl = {"macro_f1": round(macro3_nc,3), "macro_f1_4class": round(macro4_nc,3), "per_class_f1": pc_nc}
print(f"  {'NEGATIVE_CONTROL (permuted labels)':38s} macroF1(3)={macro3_nc:.3f}  macroF1(4)={macro4_nc:.3f}")
results["leakage_diagnosis_GBT"] = leak
results["negative_control_permuted_labels"] = negctrl

print("\n=== B. Fair baseline: same DECONF features ===")
fair = {}
for mname, fac in [("GBT",gbt),("RandomForest",rf),("LogisticRegression",lr)]:
    macro3, macro4, pc = loho_macro(GENERIC, fac); fair[mname] = {"macro_f1": round(macro3,3), "macro_f1_4class": round(macro4,3), "per_class_f1": pc}
    print(f"  {mname:20s} macroF1(3)={macro3:.3f}  macroF1(4)={macro4:.3f}")
results["fair_baseline_same_DECONF_features"] = fair

print("\n=== C. Fair baseline on FULL (leaky) features ===")
fairf = {}
for mname, fac in [("GBT",gbt),("RandomForest",rf),("LogisticRegression",lr)]:
    macro3, macro4, pc = loho_macro(CONFIGS["FULL (generic + all 3 rule features)"], fac); fairf[mname] = {"macro_f1": round(macro3,3), "macro_f1_4class": round(macro4,3), "per_class_f1": pc}
    print(f"  {mname:20s} macroF1(3)={macro3:.3f}  macroF1(4)={macro4:.3f}")
results["fair_baseline_same_FULL_features"] = fairf

import os as _os; _os.makedirs(_ARGS.output_dir, exist_ok=True)
json.dump(results, open(_ARGS.output_dir + "/casas_leakage_results.json", "w"), indent=2)
print("\nsaved casas_leakage_results.json")

# ---- per-home 3-class breakdown (Table 11 source, regenerated so it is never stale) ----
exp_d = dict(ph_exposed); bl_d = dict(ph_blind); homes_o = [h for h, _ in ph_exposed]
drop_d = {h: round(exp_d[h] - bl_d[h], 3) for h in homes_o}
def _phstats(dd):
    a = np.array([dd[h] for h in homes_o]); rgb = np.random.default_rng(42)
    boot = [float(np.mean(rgb.choice(a, size=len(a), replace=True))) for _ in range(2000)]
    return {"mean": round(float(a.mean()), 3),
            "mean_ci": [round(float(np.percentile(boot, 2.5)), 3), round(float(np.percentile(boot, 97.5)), 3)],
            "median": round(float(np.median(a)), 3),
            "iqr": [round(float(np.percentile(a, 25)), 3), round(float(np.percentile(a, 75)), 3)]}
perhome = {"homes": homes_o, "n_class": 3, "rule_exposed": exp_d, "rule_blind": bl_d, "drop": drop_d,
           "agg": {"rule_exposed": _phstats(exp_d), "rule_blind": _phstats(bl_d), "drop": _phstats(drop_d)}}
json.dump(perhome, open(_ARGS.output_dir + "/casas_perhome.json", "w"), indent=2)
print("saved casas_perhome.json (3-class per-home, Table 11)")
