"""
preprocess_homec.py  --  HomeC (UMass Smart*) raw 1 Hz CSV -> 5-minute episode
feature table with physics-grounded anomaly labels. Logic mirrors the front-end
of src/homec_experiment.py (results/homec_results.json).

Raw data: UMass Smart* HomeC dataset (single home, 1 Hz). Not redistributed.

Pipeline (raw -> episodes):
  1. Read HomeC.csv; strip column names; coerce 11 appliance [kW] channels,
     House overall [kW], and temperature to numeric.
  2. Aggregate to 300 s (5-minute) episodes: per-appliance means, house mean/max/std,
     temperature mean.
  3. Physics-grounded 3-class label (priority EnergyAnomaly > Phantom > Normal):
       StandbyPhantomLoad : wine/office mean in (5 W, 15th-percentile idle band]
                            (LBNL One-Watt standby band)
       EnergyAnomaly      : house mean > mu + 2*sigma   (NREL building-performance)
       Normal             : otherwise
  4. Temporal split: first 70% of episodes train, last 30% test (single home, so
     temporal CV, NOT cross-home).

HONEST LEAKAGE CAVEAT (see manuscript Sec. 6.3 and docs_limitations):
  The idle-band quantiles and the house mu/sigma used for labeling are computed
  over the FULL episode set, including the test segment. HomeC is therefore an
  EXPLORATORY result; a fully leakage-free re-run must fit all thresholds on the
  training segment only. This module reproduces the published (exploratory)
  behavior; pass --train-frac to restrict threshold fitting to the train segment.

Usage:
  python preprocess_homec.py --csv HomeC.csv --out results/homec_episodes.csv
  python preprocess_homec.py --selftest
"""
import argparse, os, numpy as np, pandas as pd

WINDOW = 300            # 5-minute episodes at 1 Hz
LBNL_STANDBY = 0.005    # 5 W
APPLIANCES = ['Fridge', 'Furnace 1', 'Furnace 2', 'Wine cellar', 'Home office',
              'Microwave', 'Living room', 'Well', 'Garage door', 'Barn', 'Dishwasher']
FEATURE_COLS = ['fridge_mean', 'fridge_max', 'furnace1_mean', 'furnace2_mean',
                'wine_mean', 'office_mean', 'micro_mean', 'living_mean', 'well_mean',
                'house_mean', 'house_max', 'house_std', 'temp_mean']


def _aggregate(df):
    df = df.copy()
    df.columns = [c.strip() for c in df.columns]
    df['time'] = pd.to_numeric(df['time'], errors='coerce')
    for c in APPLIANCES:
        col = c + ' [kW]'
        df[col] = pd.to_numeric(df.get(col, 0), errors='coerce').fillna(0)
    df['House overall [kW]'] = pd.to_numeric(df['House overall [kW]'], errors='coerce').fillna(0)
    df['temperature'] = pd.to_numeric(df['temperature'], errors='coerce').ffill()
    df['episode'] = (df['time'] - df['time'].min()) // WINDOW
    agg = df.groupby('episode').agg(
        fridge_mean=('Fridge [kW]', 'mean'), fridge_max=('Fridge [kW]', 'max'),
        furnace1_mean=('Furnace 1 [kW]', 'mean'), furnace2_mean=('Furnace 2 [kW]', 'mean'),
        wine_mean=('Wine cellar [kW]', 'mean'), office_mean=('Home office [kW]', 'mean'),
        micro_mean=('Microwave [kW]', 'mean'), living_mean=('Living room [kW]', 'mean'),
        well_mean=('Well [kW]', 'mean'), house_mean=('House overall [kW]', 'mean'),
        house_max=('House overall [kW]', 'max'), house_std=('House overall [kW]', 'std'),
        temp_mean=('temperature', 'mean'),
    ).fillna(0)
    return agg


def _label(agg, fit_mask=None):
    # fit_mask selects the rows used to estimate thresholds (None = all rows, the
    # published exploratory behavior; train-only mask = leakage-free variant).
    f = agg if fit_mask is None else agg[fit_mask]
    wine_active = f['wine_mean'][f['wine_mean'] > 0.001]
    office_active = f['office_mean'][f['office_mean'] > 0.001]
    wine_idle_hi = wine_active.quantile(0.15)
    office_idle_hi = office_active.quantile(0.15)
    phantom = (((agg['wine_mean'] > LBNL_STANDBY) & (agg['wine_mean'] <= wine_idle_hi)) |
               ((agg['office_mean'] > LBNL_STANDBY) & (agg['office_mean'] <= office_idle_hi)))
    house_mu = f['house_mean'].mean(); house_sd = f['house_mean'].std()
    energy_anom = agg['house_mean'] > (house_mu + 2 * house_sd)
    label = np.zeros(len(agg), dtype=int)
    label[phantom.values] = 1
    label[energy_anom.values] = 2
    return label


def preprocess(csv_path, leakage_free=False):
    df = pd.read_csv(csv_path, low_memory=False)
    agg = _aggregate(df)
    n = len(agg); split = int(0.7 * n)
    fit_mask = None
    if leakage_free:
        fit_mask = np.arange(n) < split
    agg['label'] = _label(agg, fit_mask)
    agg['split'] = np.where(np.arange(n) < split, 'train', 'test')
    print(f"  {n} five-minute episodes | class counts: "
          f"Normal={int((agg.label==0).sum())} Phantom={int((agg.label==1).sum())} "
          f"Energy={int((agg.label==2).sum())}")
    return agg[FEATURE_COLS + ['label', 'split']].reset_index()


def _selftest():
    import tempfile
    rng = np.random.default_rng(0)
    n = 6000
    df = pd.DataFrame({'time': np.arange(n)})
    for c in APPLIANCES:
        df[c + ' [kW]'] = np.abs(rng.normal(0.05, 0.05, n))
    df['House overall [kW]'] = np.abs(rng.normal(1.0, 0.5, n))
    df['temperature'] = rng.normal(20, 3, n)
    p = os.path.join(tempfile.mkdtemp(), 'HomeC.csv'); df.to_csv(p, index=False)
    out = preprocess(p)
    assert set(FEATURE_COLS) <= set(out.columns) and {'label', 'split'} <= set(out.columns)
    print("SELFTEST OK:", out.shape, "| labels:", sorted(out.label.unique()))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default="HomeC.csv")
    ap.add_argument("--out", default="results/homec_episodes.csv")
    ap.add_argument("--leakage-free", action="store_true",
                    help="fit labeling thresholds on the train segment only")
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if a.selftest:
        _selftest()
    else:
        print("Preprocessing HomeC (UMass Smart*) ...")
        tbl = preprocess(a.csv, leakage_free=a.leakage_free)
        os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
        tbl.to_csv(a.out, index=False)
        print(f"\nwrote {a.out}: {len(tbl)} episodes, {tbl.shape[1]} columns")
