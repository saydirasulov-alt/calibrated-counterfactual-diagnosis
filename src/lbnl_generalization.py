"""LBNL FCU generalization under three train/test protocols (manuscript Section 5.6).

Addresses the concern that a temporal 70/30 split *within* each simulation scenario can
let scenario-specific operating trajectories persist across train and test. We re-evaluate
on the same seven-class FCU data under:

  within     temporal 70/30 split within each scenario file (the paper's protocol; baseline)
  scenario   held-out-scenario: entire scenario files go to either train or test
             (single-file classes such as FaultFree fall back to a temporal 70/30 split)
  severity   held-out-severity: the SensorBias class is trained only on the +/-2C files
             and tested on the unseen +/-4C files; all other classes use a temporal split

Balanced train and test of 5000 episodes per class (seed 42); GBT and RF configured as in
src/lbnl_experiment.py. Reads data/lbnl/*.csv (see extract_lbnl.ps1). Writes
results/lbnl_generalization_results.json.
"""
import json
import os
import pickle
import warnings

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score

warnings.filterwarnings("ignore")

D = "data/lbnl"
CACHE = "results/lbnl_perfile.pkl"

cls = {
    "FCU_FaultFree": "FaultFree",
    "FCU_SensorBias_RMTemp_+2C": "SensorBias", "FCU_SensorBias_RMTemp_-2C": "SensorBias",
    "FCU_SensorBias_RMTemp_+4C": "SensorBias", "FCU_SensorBias_RMTemp_-4C": "SensorBias",
    "FCU_VLVStuck_Cooling_0": "ValveStuck", "FCU_VLVStuck_Cooling_100": "ValveStuck",
    "FCU_VLVLeak_Cooling_50": "ValveLeak", "FCU_VLVLeak_Heating_50": "ValveLeak",
    "FCU_OADMPRStuck_0": "DamperStuck", "FCU_OADMPRStuck_100": "DamperStuck",
    "FCU_Fouling_Cooling_Waterside_Severe": "Fouling",
    "FCU_Fouling_Heating_Waterside_Severe": "Fouling",
    "FCU_FilterRestriction_50%": "AirflowRestriction", "FCU_FanOutletBlockage": "AirflowRestriction",
}
RAW = ["FCU_CTRL", "FAN_CTRL", "RM_TEMP", "RMCLGSPT", "RMHTGSPT", "FCU_MAT", "FCU_DAT",
       "FCU_RAT", "FCU_CVLV", "FCU_CVLV_DM", "FCU_CLG_GPM", "FCU_CLG_EWT", "FCU_CLG_RWT",
       "FCU_HVLV", "FCU_HVLV_DM", "FCU_HTG_GPM", "FCU_HTG_EWT", "FCU_HTG_RWT", "FCU_DA_CFM",
       "FCU_OA_CFM", "FCU_DMPR", "FCU_DMPR_DM", "FCU_SPD", "FCU_OAT", "FCU_WAT", "FCU_MA_HUMD",
       "FCU_OA_HUMD", "FCU_DA_HUMD", "FCU_RA_HUMD"]
ENG = ["dT_clg", "dT_htg", "clg_vlv_mismatch", "htg_vlv_mismatch", "dmpr_mismatch", "da_ra_dT", "ma_oa_dT"]
FEATS = RAW + ENG


def feats(df):
    df = df.copy()
    df["dT_clg"] = df.RM_TEMP - df.RMCLGSPT
    df["dT_htg"] = df.RM_TEMP - df.RMHTGSPT
    df["clg_vlv_mismatch"] = df.FCU_CVLV - df.FCU_CVLV_DM
    df["htg_vlv_mismatch"] = df.FCU_HVLV - df.FCU_HVLV_DM
    df["dmpr_mismatch"] = df.FCU_DMPR - df.FCU_DMPR_DM
    df["da_ra_dT"] = df.FCU_DAT - df.FCU_RAT
    df["ma_oa_dT"] = df.FCU_MAT - df.FCU_OAT
    return df


def load_perfile():
    # Read the 15 scenario files fresh each run (~1 min). We deliberately do not cache
    # the featurized arrays: the pickle would be ~1 GB, which does not belong in the repo.
    perfile = {}
    for fn, label in cls.items():
        path = os.path.join(D, fn + ".csv")
        if not os.path.exists(path):
            path = path + ".gz"  # pandas reads gzip transparently by extension
        df = pd.read_csv(path)
        for c in RAW:
            df[c] = pd.to_numeric(df[c], errors="coerce")
        df = df.dropna(subset=RAW).reset_index(drop=True)
        df = feats(df)
        perfile[fn] = (df[FEATS].values.astype("float32"), label)
        print(f"  read {fn}  {df.shape}", flush=True)
    return perfile


def ece(y, proba, classes, bins=15):
    conf = proba.max(1); pred = classes[proba.argmax(1)]; corr = (pred == y).astype(float)
    e, n = 0.0, len(y)
    for b in range(bins):
        lo, hi = b / bins, (b + 1) / bins
        m = (conf > lo) & (conf <= hi)
        if m.sum() > 0:
            e += abs(corr[m].mean() - conf[m].mean()) * m.sum() / n
    return float(e)


def brier(y, proba, classes):
    ci = {c: i for i, c in enumerate(classes)}
    oh = np.zeros_like(proba)
    for i, yy in enumerate(y):
        oh[i, ci[yy]] = 1
    return float(((proba - oh) ** 2).sum(1).mean())


def temporal(X, frac=0.7):
    c = int(len(X) * frac)
    return X[:c], X[c:]


def build(perfile, protocol):
    cf = {}
    for fn, (X, lab) in perfile.items():
        cf.setdefault(lab, []).append(fn)
    tr, te = [], []
    for lab, files in cf.items():
        files = sorted(files)
        if protocol == "within":
            for fn in files:
                a, b = temporal(perfile[fn][0]); tr.append((a, lab)); te.append((b, lab))
        elif protocol == "scenario":
            if len(files) == 1:
                a, b = temporal(perfile[files[0]][0]); tr.append((a, lab)); te.append((b, lab))
            else:
                hold = files[-1]
                for fn in files:
                    (te if fn == hold else tr).append((perfile[fn][0], lab))
        elif protocol == "severity":
            if lab == "SensorBias":
                for fn in files:
                    (te if "4C" in fn else tr).append((perfile[fn][0], lab))
            else:
                for fn in files:
                    a, b = temporal(perfile[fn][0]); tr.append((a, lab)); te.append((b, lab))
    return tr, te


def sample(parts, per_class, seed):
    r = np.random.default_rng(seed)
    byc = {}
    for X, lab in parts:
        byc.setdefault(lab, []).append(X)
    Xs, ys = [], []
    for lab, arrs in byc.items():
        A = np.concatenate(arrs, 0)
        n = min(per_class, len(A))
        idx = r.choice(len(A), n, replace=False)
        Xs.append(A[idx]); ys += [lab] * n
    return np.concatenate(Xs, 0), np.array(ys)


MODELS = {
    "GBT": lambda: HistGradientBoostingClassifier(max_iter=150, learning_rate=0.12, max_depth=6, random_state=42),
    "RF": lambda: RandomForestClassifier(n_estimators=80, max_depth=16, random_state=42, n_jobs=-1),
}


def main():
    perfile = load_perfile()
    out = {}
    for proto in ["within", "scenario", "severity"]:
        trp, tep = build(perfile, proto)
        Xtr, ytr = sample(trp, 5000, 1)
        Xte, yte = sample(tep, 5000, 2)
        out[proto] = {"n_train": int(len(Xtr)), "n_test": int(len(Xte)), "models": {}}
        print(f"\n=== {proto}  (train {len(Xtr)}, test {len(Xte)}) ===")
        for mn, mk in MODELS.items():
            m = mk().fit(Xtr, ytr)
            classes = np.array(m.classes_)
            proba = m.predict_proba(Xte)
            pred = classes[proba.argmax(1)]
            r = {
                "macro_f1": round(float(f1_score(yte, pred, average="macro")), 3),
                "accuracy": round(float(accuracy_score(yte, pred)), 3),
                "ece": round(ece(yte, proba, classes), 3),
                "brier": round(brier(yte, proba, classes), 3),
            }
            out[proto]["models"][mn] = r
            print(f"  {mn}: macroF1={r['macro_f1']}  acc={r['accuracy']}  ECE={r['ece']}  Brier={r['brier']}")
    os.makedirs("results", exist_ok=True)
    json.dump(out, open("results/lbnl_generalization_results.json", "w"), indent=2)
    print("\nsaved results/lbnl_generalization_results.json")


if __name__ == "__main__":
    main()
