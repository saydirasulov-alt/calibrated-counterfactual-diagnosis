"""
preprocess_lbnl.py  --  LBNL FDD Fan-Coil-Unit raw CSVs -> feature table with a
leakage-controlled temporal split. Logic is identical to the front-end of
src/lbnl_experiment.py, so it reproduces the features behind results/fcu_results.json.

Raw data: LBNL Fault Detection and Diagnostics datasets (HVACSIM+ simulation),
https://faultdetection.lbl.gov/data/ (not redistributed).

Pipeline (raw -> features):
  1. Read each FCU_<scenario>.csv and map it to one of 7 fault classes
     (FaultFree, SensorBias, ValveStuck, ValveLeak, DamperStuck, Fouling,
      AirflowRestriction) via the CLASS_MAP below.
  2. Coerce the 29 raw FCU channels to numeric and drop rows with missing channels.
  3. feats(): derive 7 physics-based features:
       dT_clg = RM_TEMP - RMCLGSPT ;  dT_htg = RM_TEMP - RMHTGSPT
       clg/htg valve mismatch = position - command   (actuator faults)
       damper mismatch        = FCU_DMPR - FCU_DMPR_DM
       da_ra_dT = FCU_DAT - FCU_RAT ;  ma_oa_dT = FCU_MAT - FCU_OAT
  4. Leakage-controlled temporal split: within each scenario, the first 70% of
     time steps are marked train, the last 30% test (no future leaks into the past).

Output column `split` in {train,test}; `label` is the fault class.
Note: per-class TRAIN balancing (subsampling) is a MODELING step and is left to
lbnl_experiment.py; this module stops at the documented feature table.

Usage:
  python preprocess_lbnl.py --data-dir data/lbnl --out results/lbnl_features.csv
  python preprocess_lbnl.py --selftest
"""
import argparse, os, numpy as np, pandas as pd

CLASS_MAP = {
    'FCU_FaultFree': 'FaultFree',
    'FCU_SensorBias_RMTemp_+2C': 'SensorBias', 'FCU_SensorBias_RMTemp_-2C': 'SensorBias',
    'FCU_SensorBias_RMTemp_+4C': 'SensorBias', 'FCU_SensorBias_RMTemp_-4C': 'SensorBias',
    'FCU_VLVStuck_Cooling_0': 'ValveStuck', 'FCU_VLVStuck_Cooling_100': 'ValveStuck',
    'FCU_VLVLeak_Cooling_50': 'ValveLeak', 'FCU_VLVLeak_Heating_50': 'ValveLeak',
    'FCU_OADMPRStuck_0': 'DamperStuck', 'FCU_OADMPRStuck_100': 'DamperStuck',
    'FCU_Fouling_Cooling_Waterside_Severe': 'Fouling', 'FCU_Fouling_Heating_Waterside_Severe': 'Fouling',
    'FCU_FilterRestriction_50%': 'AirflowRestriction', 'FCU_FanOutletBlockage': 'AirflowRestriction',
}
RAW = ['FCU_CTRL', 'FAN_CTRL', 'RM_TEMP', 'RMCLGSPT', 'RMHTGSPT', 'FCU_MAT', 'FCU_DAT', 'FCU_RAT', 'FCU_CVLV', 'FCU_CVLV_DM',
       'FCU_CLG_GPM', 'FCU_CLG_EWT', 'FCU_CLG_RWT', 'FCU_HVLV', 'FCU_HVLV_DM', 'FCU_HTG_GPM', 'FCU_HTG_EWT', 'FCU_HTG_RWT',
       'FCU_DA_CFM', 'FCU_OA_CFM', 'FCU_DMPR', 'FCU_DMPR_DM', 'FCU_SPD', 'FCU_OAT', 'FCU_WAT', 'FCU_MA_HUMD', 'FCU_OA_HUMD', 'FCU_DA_HUMD', 'FCU_RA_HUMD']
ENG = ['dT_clg', 'dT_htg', 'clg_vlv_mismatch', 'htg_vlv_mismatch', 'dmpr_mismatch', 'da_ra_dT', 'ma_oa_dT']
FEATS = RAW + ENG


def feats(df):
    df = df.copy()
    df['dT_clg'] = df.RM_TEMP - df.RMCLGSPT
    df['dT_htg'] = df.RM_TEMP - df.RMHTGSPT
    df['clg_vlv_mismatch'] = df.FCU_CVLV - df.FCU_CVLV_DM
    df['htg_vlv_mismatch'] = df.FCU_HVLV - df.FCU_HVLV_DM
    df['dmpr_mismatch'] = df.FCU_DMPR - df.FCU_DMPR_DM
    df['da_ra_dT'] = df.FCU_DAT - df.FCU_RAT
    df['ma_oa_dT'] = df.FCU_MAT - df.FCU_OAT
    return df


def preprocess(data_dir):
    out = []
    for fn, label in CLASS_MAP.items():
        path = os.path.join(data_dir, fn + '.csv')
        if not os.path.exists(path):
            print(f"  [skip] {path} not found"); continue
        df = pd.read_csv(path)
        for c in RAW:
            df[c] = pd.to_numeric(df[c], errors='coerce')
        df = df.dropna(subset=RAW).reset_index(drop=True)
        df = feats(df)
        n = len(df); cut = int(n * 0.70)
        sub = df[FEATS].copy()
        sub['label'] = label
        sub['scenario'] = fn
        sub['split'] = ['train'] * cut + ['test'] * (n - cut)
        out.append(sub)
        print(f"  {fn} -> {label}: {n} rows (train {cut}, test {n-cut})")
    if not out:
        raise SystemExit("No LBNL FCU scenario files found under --data-dir.")
    return pd.concat(out, ignore_index=True)


def _selftest():
    import tempfile
    rng = np.random.default_rng(0)
    d = tempfile.mkdtemp()
    for fn in ['FCU_FaultFree', 'FCU_VLVStuck_Cooling_0']:
        df = pd.DataFrame({c: rng.normal(size=200) for c in RAW})
        df.to_csv(os.path.join(d, fn + '.csv'), index=False)
    out = preprocess(d)
    assert set(ENG) <= set(out.columns) and {'label', 'split'} <= set(out.columns)
    assert set(out['split'].unique()) == {'train', 'test'}
    print("SELFTEST OK:", out.shape, "| classes:", sorted(out.label.unique()))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="data/lbnl")
    ap.add_argument("--out", default="results/lbnl_features.csv")
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if a.selftest:
        _selftest()
    else:
        print("Preprocessing LBNL FCU scenarios ...")
        tbl = preprocess(a.data_dir)
        os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
        tbl.to_csv(a.out, index=False)
        print(f"\nwrote {a.out}: {len(tbl)} rows, {tbl.shape[1]} columns")
