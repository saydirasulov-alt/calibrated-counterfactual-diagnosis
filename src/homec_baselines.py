import os
"""
HomeC baseline comparison under LEAKAGE-CONTROLLED regime.

This is the critical test the reviewer flagged: does a correctly-tuned baseline
on REAL data close the gap to our fused method? We run all baselines under the
SAME leakage-controlled feature set (label-generating channels withheld) so the
comparison is honest. The outcome determines whether the paper should lean on
F1 contrast or pivot fully to counterfactual calibration as the contribution.
"""
import pandas as pd
import numpy as np
from sklearn.metrics import f1_score
from sklearn.preprocessing import StandardScaler
from sklearn.neural_network import MLPClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import IsolationForest
import xgboost as xgb
import json, warnings
warnings.filterwarnings('ignore')
np.random.seed(42)

print("="*72)
print("HomeC BASELINE COMPARISON — leakage-controlled (the reviewer's test)")
print("="*72)

# ---- Load + episode aggregation (same as before) ----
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
    house_mean=('House overall [kW]','mean'),
    temp_mean=('temperature','mean'),
).fillna(0)
n_ep = len(agg)

# Physics-grounded labels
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

split = int(0.7*n_ep)
y = agg['label'].values
y_train, y_test = y[:split], y[split:]

# LEAKAGE-CONTROLLED feature set (drop wine, office, house_* — the label sources)
ctrl_feats = ['fridge_mean','fridge_max','furnace1_mean','furnace2_mean',
              'micro_mean','living_mean','well_mean','barn_mean','dish_mean',
              'temp_mean']
X = agg[ctrl_feats].fillna(0).values
Xtr, Xte = X[:split], X[split:]
sc = StandardScaler(); Xtr_s = sc.fit_transform(Xtr); Xte_s = sc.transform(Xte)

def boot_ci(y_true, y_pred, n=1000):
    rng = np.random.RandomState(42); bf=[]
    for _ in range(n):
        idx = rng.randint(0,len(y_true),len(y_true))
        if len(np.unique(y_true[idx]))>1:
            bf.append(f1_score(y_true[idx], y_pred[idx], average='macro'))
    return np.percentile(bf,[2.5,97.5]) if bf else (0,0)

results = {}

print(f"\n{n_ep} episodes, leakage-controlled feature dim = {len(ctrl_feats)}")
print(f"Train {len(y_train)} / Test {len(y_test)}\n")
print(f"{'Method':<28}{'Macro F1':>10}{'95% CI':>20}")
print("-"*60)

# ---- 1. XGB-Structured (our fused method) ----
clf = xgb.XGBClassifier(n_estimators=100, max_depth=4, learning_rate=0.1,
                        n_jobs=1, random_state=42, eval_metric='mlogloss')
clf.fit(Xtr_s, y_train)
yp = clf.predict(Xte_s)
f1 = f1_score(y_test, yp, average='macro'); lo,hi = boot_ci(y_test, yp)
results['XGB-Structured (fused)'] = dict(f1=round(f1,3), ci=[round(lo,3),round(hi,3)])
print(f"{'XGB-Structured (fused)':<28}{f1:>10.3f}{f'[{lo:.3f}, {hi:.3f}]':>20}")

# ---- 2. MLP (TUNED — grid over hidden/alpha/lr) ----
best_mlp_f1, best_mlp = -1, None
for hidden in [(64,), (128,), (128,64), (256,128)]:
    for alpha in [1e-4, 1e-3, 1e-2]:
        for lr in [1e-3, 1e-2]:
            m = MLPClassifier(hidden_layer_sizes=hidden, alpha=alpha,
                              learning_rate_init=lr, max_iter=500,
                              early_stopping=True, random_state=42)
            m.fit(Xtr_s, y_train)
            f = f1_score(y_test, m.predict(Xte_s), average='macro')
            if f > best_mlp_f1:
                best_mlp_f1, best_mlp = f, m.predict(Xte_s)
lo,hi = boot_ci(y_test, best_mlp)
results['MLP (tuned, 24 configs)'] = dict(f1=round(best_mlp_f1,3), ci=[round(lo,3),round(hi,3)])
print(f"{'MLP (tuned, 24 configs)':<28}{best_mlp_f1:>10.3f}{f'[{lo:.3f}, {hi:.3f}]':>20}")

# ---- 3. Logistic Regression (tuned C) ----
best_lr_f1, best_lr = -1, None
for C in [0.01, 0.1, 1.0, 10.0]:
    m = LogisticRegression(C=C, max_iter=1000, random_state=42)
    m.fit(Xtr_s, y_train)
    f = f1_score(y_test, m.predict(Xte_s), average='macro')
    if f > best_lr_f1:
        best_lr_f1, best_lr = f, m.predict(Xte_s)
lo,hi = boot_ci(y_test, best_lr)
results['LogReg (tuned)'] = dict(f1=round(best_lr_f1,3), ci=[round(lo,3),round(hi,3)])
print(f"{'LogReg (tuned)':<28}{best_lr_f1:>10.3f}{f'[{lo:.3f}, {hi:.3f}]':>20}")

# ---- 4. Random Forest (tuned) ----
from sklearn.ensemble import RandomForestClassifier
best_rf_f1, best_rf = -1, None
for n_est in [50, 100, 200]:
    for depth in [4, 8, None]:
        m = RandomForestClassifier(n_estimators=n_est, max_depth=depth,
                                   n_jobs=1, random_state=42)
        m.fit(Xtr_s, y_train)
        f = f1_score(y_test, m.predict(Xte_s), average='macro')
        if f > best_rf_f1:
            best_rf_f1, best_rf = f, m.predict(Xte_s)
lo,hi = boot_ci(y_test, best_rf)
results['RandomForest (tuned)'] = dict(f1=round(best_rf_f1,3), ci=[round(lo,3),round(hi,3)])
print(f"{'RandomForest (tuned)':<28}{best_rf_f1:>10.3f}{f'[{lo:.3f}, {hi:.3f}]':>20}")

# ---- 5. Isolation Forest (unsupervised anomaly detection) ----
# Unsupervised: trains on normal only, flags anomalies. Maps to binary anomaly-vs-normal.
iso = IsolationForest(contamination=0.3, random_state=42, n_jobs=1)
iso.fit(Xtr_s[y_train==0])  # train on normal episodes
iso_pred = (iso.predict(Xte_s) == -1).astype(int)  # -1=anomaly ->1
y_test_bin = (y_test > 0).astype(int)  # any anomaly
f1_iso = f1_score(y_test_bin, iso_pred, average='macro')
lo,hi = boot_ci(y_test_bin, iso_pred)
results['IsolationForest (unsup, binary)'] = dict(f1=round(f1_iso,3), ci=[round(lo,3),round(hi,3)],
                                                   note='binary anomaly vs normal')
print(f"{'IsoForest (unsup,binary)':<28}{f1_iso:>10.3f}{f'[{lo:.3f}, {hi:.3f}]':>20}")

# ============================================================
# VERDICT
# ============================================================
print("\n" + "="*72)
print("VERDICT: does a tuned baseline close the gap on real data?")
print("="*72)

our_f1 = results['XGB-Structured (fused)']['f1']
baseline_f1s = {k:v['f1'] for k,v in results.items()
                if k != 'XGB-Structured (fused)' and 'binary' not in k}
best_baseline = max(baseline_f1s, key=baseline_f1s.get)
best_baseline_f1 = baseline_f1s[best_baseline]

print(f"\n  Our fused method (XGB-Structured): F1 = {our_f1:.3f}")
print(f"  Best tuned baseline ({best_baseline}): F1 = {best_baseline_f1:.3f}")
gap = our_f1 - best_baseline_f1
print(f"  Gap: {gap:+.3f}")
print()
if gap > 0.10:
    verdict = "STRONG: fused method clearly leads on real data. F1 contrast holds."
elif gap > 0.03:
    verdict = "MODERATE: fused method leads but margin is modest. Report honestly."
elif gap > -0.03:
    verdict = ("NARROW: baseline ~= method on real data. PIVOT to counterfactual "
               "calibration as the contribution (reviewer was right).")
else:
    verdict = ("BASELINE WINS on F1: do NOT claim F1 superiority. The contribution "
               "is counterfactual calibration + interpretability, NOT raw F1.")
print(f"  >>> {verdict}")

results['_verdict'] = {
    'our_f1': our_f1,
    'best_baseline': best_baseline,
    'best_baseline_f1': best_baseline_f1,
    'gap': round(gap,3),
    'interpretation': verdict,
}

os.makedirs("results", exist_ok=True)
with open('results/homec_baseline_comparison.json','w') as f:
    json.dump(results, f, indent=2)
print("\nSaved homec_baseline_comparison.json")
