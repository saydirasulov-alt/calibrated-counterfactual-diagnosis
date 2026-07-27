import os
"""
HomeC leakage-CONTROLLED real-data experiment (honest version).

The naive run scored F1=0.991 because the label-generating channels (wine
cellar, home office, house overall) were also given to the classifier as
features -> trivial leakage. This mirrors EXACTLY the leakage critique in the
manuscript. Here we report the leakage-controlled estimator, which is the
honest figure: the classifier must detect each anomaly WITHOUT seeing the
channel that defined its label.
"""
import pandas as pd
import numpy as np
from sklearn.metrics import f1_score, brier_score_loss
from sklearn.preprocessing import StandardScaler, label_binarize
import xgboost as xgb
import json, warnings
warnings.filterwarnings('ignore')
np.random.seed(42)

print("="*70)
print("HomeC LEAKAGE-CONTROLLED real-data experiment (honest)")
print("="*70)

df = pd.read_csv('HomeC.csv', low_memory=False)
df.columns = [c.strip() for c in df.columns]
df['time'] = pd.to_numeric(df['time'], errors='coerce')
for c in ['Fridge','Furnace 1','Furnace 2','Wine cellar','Home office',
          'Microwave','Living room','Well','Garage door','Barn','Dishwasher',
          'House overall']:
    df[c+' [kW]'] = pd.to_numeric(df[c+' [kW]'], errors='coerce').fillna(0)
df['temperature'] = pd.to_numeric(df['temperature'], errors='coerce').ffill()

WINDOW = 300
df['episode'] = (df['time'] - df['time'].min()) // WINDOW
agg = df.groupby('episode').agg(
    fridge_mean=('Fridge [kW]','mean'), fridge_max=('Fridge [kW]','max'),
    furnace1_mean=('Furnace 1 [kW]','mean'), furnace2_mean=('Furnace 2 [kW]','mean'),
    wine_mean=('Wine cellar [kW]','mean'), office_mean=('Home office [kW]','mean'),
    micro_mean=('Microwave [kW]','mean'), living_mean=('Living room [kW]','mean'),
    well_mean=('Well [kW]','mean'), barn_mean=('Barn [kW]','mean'),
    dish_mean=('Dishwasher [kW]','mean'),
    house_mean=('House overall [kW]','mean'), house_max=('House overall [kW]','max'),
    house_std=('House overall [kW]','std'), temp_mean=('temperature','mean'),
).fillna(0)
n_ep = len(agg)

# Physics-grounded labels (same as before)
LBNL = 0.005
wine_hi = agg['wine_mean'][agg['wine_mean']>0.001].quantile(0.15)
office_hi = agg['office_mean'][agg['office_mean']>0.001].quantile(0.15)
phantom = (((agg['wine_mean']>LBNL)&(agg['wine_mean']<=wine_hi)) |
           ((agg['office_mean']>LBNL)&(agg['office_mean']<=office_hi)))
hmu, hsd = agg['house_mean'].mean(), agg['house_mean'].std()
energy_anom = agg['house_mean'] > (hmu + 2*hsd)
label = np.zeros(n_ep, dtype=int)
label[phantom.values] = 1
label[energy_anom.values] = 2
agg['label'] = label

print(f"\n{n_ep} episodes. Classes: Normal={int((label==0).sum())}, "
      f"Phantom={int((label==1).sum())}, EnergyAnom={int((label==2).sum())}")

split = int(0.7*n_ep)
y = agg['label'].values
y_train, y_test = y[:split], y[split:]

def run(feature_cols, name):
    X = agg[feature_cols].fillna(0).values
    Xtr, Xte = X[:split], X[split:]
    sc = StandardScaler(); Xtr_s = sc.fit_transform(Xtr); Xte_s = sc.transform(Xte)
    clf = xgb.XGBClassifier(n_estimators=100, max_depth=4, learning_rate=0.1,
                            n_jobs=1, random_state=42, eval_metric='mlogloss')
    clf.fit(Xtr_s, y_train)
    yp = clf.predict(Xte_s); ypr = clf.predict_proba(Xte_s)
    f1 = f1_score(y_test, yp, average='macro')
    classes = sorted(np.unique(y))
    yb = label_binarize(y_test, classes=classes)
    if yb.shape[1]==1: yb = np.hstack([1-yb, yb])
    brier = np.mean([brier_score_loss(yb[:,i], ypr[:,i])
                     for i in range(min(ypr.shape[1], yb.shape[1]))])
    br = np.bincount(y_train, minlength=len(classes))/len(y_train)
    yu = np.tile(br,(len(y_test),1))
    bru = np.mean([brier_score_loss(yb[:,i], yu[:,i])
                   for i in range(min(ypr.shape[1], yb.shape[1]))])
    bss = 1 - brier/bru if bru>0 else 0
    # bootstrap CI
    rng = np.random.RandomState(42); bf=[]
    for _ in range(1000):
        idx = rng.randint(0,len(y_test),len(y_test))
        if len(np.unique(y_test[idx]))>1:
            bf.append(f1_score(y_test[idx], yp[idx], average='macro'))
    lo,hi = np.percentile(bf,[2.5,97.5])
    return dict(name=name, f1=round(f1,3), ci_low=round(lo,3), ci_high=round(hi,3),
                brier=round(brier,3), bss=round(bss,3))

# ---- LEAKAGE-PERMITTING (naive): includes label-generating channels ----
leak_feats = ['fridge_mean','fridge_max','furnace1_mean','furnace2_mean',
              'wine_mean','office_mean','micro_mean','living_mean','well_mean',
              'house_mean','house_max','house_std','temp_mean']
r_leak = run(leak_feats, 'Leakage-permitting (naive)')

# ---- LEAKAGE-CONTROLLED (honest): drop wine, office, house_* ----
# Label came from wine/office (phantom) and house_mean (energy). Remove them.
# The classifier must detect anomalies from OTHER appliances + weather only.
ctrl_feats = ['fridge_mean','fridge_max','furnace1_mean','furnace2_mean',
              'micro_mean','living_mean','well_mean','barn_mean','dish_mean',
              'temp_mean']
r_ctrl = run(ctrl_feats, 'Leakage-controlled (honest)')

print("\n" + "="*70)
print("RESULTS: leakage-permitting vs leakage-controlled")
print("="*70)
for r in [r_leak, r_ctrl]:
    print(f"\n  {r['name']}:")
    print(f"    Macro F1:    {r['f1']:.3f}  [{r['ci_low']:.3f}, {r['ci_high']:.3f}]")
    print(f"    Brier:       {r['brier']:.3f}")
    print(f"    Brier skill: {r['bss']:.3f}")

retention = r_ctrl['f1']/r_leak['f1'] if r_leak['f1']>0 else 0
print(f"\n  Leakage premium: dF1 = {r_leak['f1']-r_ctrl['f1']:+.3f}")
print(f"  Retention: {100*retention:.1f}%")

results = {
    'dataset': 'HomeC (UMass Smart*)',
    'n_episodes': int(n_ep),
    'n_days': round(len(df)/86400,1),
    'leakage_permitting': r_leak,
    'leakage_controlled': r_ctrl,
    'leakage_premium_f1': round(r_leak['f1']-r_ctrl['f1'],3),
    'retention_pct': round(100*retention,1),
}
os.makedirs("results", exist_ok=True)
with open('results/homec_leakage_controlled.json','w') as f:
    json.dump(results, f, indent=2)
print("\nSaved homec_leakage_controlled.json")
