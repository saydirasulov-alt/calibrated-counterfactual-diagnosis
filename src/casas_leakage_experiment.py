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
    "FULL (generic + all rule features)": GENERIC + [F_TIME,F_INT,F_SPAN],
    "DECONF (generic only)":              GENERIC,
    "minus_time":                         GENERIC + [F_INT,F_SPAN],
    "minus_interval":                     GENERIC + [F_TIME,F_SPAN],
    "minus_span":                         GENERIC + [F_TIME,F_INT],
}

def loho_macro(cols, factory, permute=False):
    macros, perclass = [], {c: [] for c in CLASSES}
    for test_home in HOMES:
        tr = allW[allW.home != test_home]; te = allW[allW.home == test_home]
        Xtr, ytr = tr[cols].values, tr.label.values.copy()
        Xte, yte = te[cols].values, te.label.values
        if permute: ytr = rng.permutation(ytr)
        if len(np.unique(ytr)) < 2: continue
        m = factory(); m.fit(Xtr, ytr); pred = m.predict(Xte)
        macros.append(f1_score(yte, pred, labels=CLASSES, average="macro", zero_division=0))
        for c in CLASSES:
            if (yte == c).sum() > 0:
                perclass[c].append(f1_score(yte == c, pred == c, zero_division=0))
    return float(np.mean(macros)), {c: round(float(np.mean(v)),3) for c,v in perclass.items() if v}

gbt = lambda: HistGradientBoostingClassifier(max_iter=200, learning_rate=0.1, max_depth=6, random_state=42)
rf  = lambda: RandomForestClassifier(n_estimators=200, random_state=42, n_jobs=-1, class_weight="balanced")
lr  = lambda: make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, class_weight="balanced"))

results = {"protocol": f"leave-one-home-out CV over CASAS hh101-hh110, {WIN}-event episodes",
           "n_windows": int(len(allW)),
           "class_distribution": {c: int((allW.label == c).sum()) for c in CLASSES}}

print("\n=== A. Leakage diagnosis (GBT), macro-F1 ===")
leak = {}
for name, cols in CONFIGS.items():
    macro, pc = loho_macro(cols, gbt)
    leak[name] = {"macro_f1": round(macro,3), "per_class_f1": pc, "n_features": len(cols)}
    print(f"  {name:38s} macroF1={macro:.3f}  {pc}")
macro_nc, pc_nc = loho_macro(CONFIGS["FULL (generic + all rule features)"], gbt, permute=True)
leak["NEGATIVE_CONTROL (permuted labels)"] = {"macro_f1": round(macro_nc,3), "per_class_f1": pc_nc}
print(f"  {'NEGATIVE_CONTROL (permuted labels)':38s} macroF1={macro_nc:.3f}  {pc_nc}")
results["leakage_diagnosis_GBT"] = leak

print("\n=== B. Fair baseline: same DECONF features ===")
fair = {}
for mname, fac in [("GBT",gbt),("RandomForest",rf),("LogisticRegression",lr)]:
    macro, pc = loho_macro(GENERIC, fac); fair[mname] = {"macro_f1": round(macro,3), "per_class_f1": pc}
    print(f"  {mname:20s} macroF1={macro:.3f}  {pc}")
results["fair_baseline_DECONF"] = fair

print("\n=== C. Fair baseline on FULL (leaky) features ===")
fairf = {}
for mname, fac in [("GBT",gbt),("RandomForest",rf),("LogisticRegression",lr)]:
    macro, pc = loho_macro(CONFIGS["FULL (generic + all rule features)"], fac); fairf[mname] = {"macro_f1": round(macro,3), "per_class_f1": pc}
    print(f"  {mname:20s} macroF1={macro:.3f}  {pc}")
results["fair_baseline_FULL"] = fairf

json.dump(results, open("_ARGS.output_dir + "/casas_leakage_results.json"","w"), indent=2)
print("\nsaved casas_leakage_results.json")
