"""
preprocess_casas.py  --  CASAS hh101-hh110 raw event stream -> windowed feature table.

This is the SINGLE documented preprocessing front-end for the CASAS leakage audit.
The functions below are byte-identical to those used inside
src/casas_leakage_experiment.py, so running this script reproduces
results/casas_windows.csv exactly (given the raw CASAS streams).

Pipeline (raw -> features):
  1. load()        parse raw "date,time,place,state,act" CSV; build a UTC-sorted
                   event table; derive clock-hour and epoch-second columns.
  2. event_flags() derive per-event boolean signatures used by the proxy rules:
                     - is_dooropen / night_door  (OutsideDoor OPEN at hours 2-3)
                     - reg2s                      (same-location bursts at ~2.0 s gap)
                     - away_motion                (motion inside a Leave->Enter span)
  3. windows()     50-event tumbling windows -> 13 generic count features
                   (per-location counts, n_events, n_uniq_loc, on/off/open/close,
                   duration) + 3 rule-signature features + the proxy label.

Proxy labels (disclosed in the manuscript; NOT ground-truth fault labels):
  AbnormalDoorEvent     = night_door  >= 1     (TIME rule)
  SensorDegradation     = reg2s       >= 4     (INTERVAL rule)
  OccupancyModeConflict = away_motion >= 3     (SPAN rule)
  Normal                = otherwise

Raw data: CASAS smart-home datasets, https://casas.wsu.edu/datasets/ (not redistributed).

Usage:
  python preprocess_casas.py --data-dir data/casas --out results/casas_windows.csv
  python preprocess_casas.py --selftest      # run on a tiny synthetic stream (no raw data)
"""
import argparse, os, numpy as np, pandas as pd

HOMES = [f"hh1{n:02d}" for n in range(1, 11)]
CLASSES = ["Normal", "AbnormalDoorEvent", "SensorDegradation", "OccupancyModeConflict"]
LOCS = ["Bedroom", "Kitchen", "LivingRoom", "Bathroom", "WorkArea", "OutsideDoor"]
WIN = 50


def load(path):
    dates, times, locs, states, acts = [], [], [], [], []
    with open(path) as fh:
        for ln in fh:
            p = ln.rstrip("\n").split(",")
            if len(p) < 4:
                continue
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
    df["is_open"] = s.str.contains("OPEN")
    df["is_close"] = s.str.contains("CLOSE")
    df["is_on"] = s.str.fullmatch("ON")
    df["is_off"] = s.str.fullmatch("OFF")
    df["night_door"] = df.is_dooropen & df.hour.isin([2, 3])
    gap_prev = df.sec.diff()
    same_loc = df["place"].eq(df["place"].shift())
    df["reg2s"] = same_loc & gap_prev.between(1.8, 2.2)
    base_act = df.act.str.replace(r'=.*', '', regex=True)
    away = np.zeros(len(df), dtype=bool); is_away = False
    for i, a in enumerate(base_act.values):
        if a == "Leave_Home":
            is_away = True
        elif a == "Enter_Home":
            is_away = False
        away[i] = is_away
    df["away_motion"] = away & (df.is_on | df.is_off) & (df["place"] != "OutsideDoor")
    df["gap"] = gap_prev.fillna(0.0)
    return df


def windows(df):
    n = (len(df) // WIN) * WIN
    df = df.iloc[:n].copy()
    df["wid"] = np.arange(n) // WIN
    g = df.groupby("wid")
    out = pd.DataFrame(index=g.size().index)
    for L in LOCS:
        out[f"cnt_{L}"] = df.assign(_x=(df["place"] == L).astype(int)).groupby("wid")["_x"].sum()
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
    out["label"] = np.where(nd >= 1, "AbnormalDoorEvent",
                    np.where(rb >= 4, "SensorDegradation",
                    np.where(aw >= 3, "OccupancyModeConflict", "Normal")))
    return out.reset_index(drop=True)


def preprocess(data_dir):
    frames = []
    for h in HOMES:
        path = os.path.join(data_dir, f"{h}.csv")
        if not os.path.exists(path):
            print(f"  [skip] {path} not found"); continue
        w = windows(event_flags(load(path)))
        w.insert(0, "home", h)
        frames.append(w)
        vc = w.label.value_counts()
        print(f"  {h}: {len(w)} windows | " + " ".join(f"{c}={int(vc.get(c,0))}" for c in CLASSES))
    if not frames:
        raise SystemExit("No CASAS home files found under --data-dir.")
    return pd.concat(frames, ignore_index=True)


def _selftest():
    import io, tempfile
    rng = np.random.default_rng(0)
    lines = []
    base = pd.Timestamp("2011-06-15 02:00:00")
    for i in range(120):
        t = base + pd.Timedelta(seconds=2 * i)
        place = "OutsideDoor" if i % 25 == 0 else rng.choice(LOCS[:-1])
        state = "OPEN" if place == "OutsideDoor" else rng.choice(["ON", "OFF"])
        lines.append(f"{t.date()},{t.time()},{place},{state},")
    d = tempfile.mkdtemp()
    with open(os.path.join(d, "hh101.csv"), "w") as f:
        f.write("\n".join(lines))
    out = preprocess(d)
    assert {"home", "label", "f_time_nightdoor"} <= set(out.columns)
    assert len(out) == 120 // WIN
    print("SELFTEST OK: produced", len(out), "windows with", len(out.columns), "columns")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="data/casas")
    ap.add_argument("--out", default="results/casas_windows.csv")
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if a.selftest:
        _selftest()
    else:
        print("Preprocessing CASAS hh101-hh110 ...")
        allW = preprocess(a.data_dir)
        os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
        allW.to_csv(a.out, index=False)
        print(f"\nwrote {a.out}: {len(allW)} windows, {allW.shape[1]} columns")
