import os, numpy as np, pandas as pd, json, warnings; warnings.filterwarnings("ignore")
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import f1_score
import xgboost as xgb
# Episode aggregation built from the raw CSV with exactly the same rules as
# homec_leakage_audit.py. Cached to agg.pkl so repeated runs are fast; delete the
# cache to force a rebuild.
WINDOW=300; _CACHE="agg.pkl"
if os.path.exists(_CACHE):
    agg=pd.read_pickle(_CACHE)
else:
    _df=pd.read_csv("HomeC.csv",low_memory=False); _df.columns=[c.strip() for c in _df.columns]
    _df['time']=pd.to_numeric(_df['time'],errors='coerce')
    for _c in ['Fridge','Furnace 1','Furnace 2','Wine cellar','Home office','Microwave','Living room','Well','Garage door','Barn','Dishwasher']:
        _df[_c+' [kW]']=pd.to_numeric(_df.get(_c+' [kW]',0),errors='coerce').fillna(0)
    _df['House overall [kW]']=pd.to_numeric(_df['House overall [kW]'],errors='coerce').fillna(0)
    _df['temperature']=pd.to_numeric(_df['temperature'],errors='coerce').ffill()
    _df['episode']=(_df['time']-_df['time'].min())//WINDOW
    agg=_df.groupby('episode').agg(
     fridge_mean=('Fridge [kW]','mean'),fridge_max=('Fridge [kW]','max'),
     furnace1_mean=('Furnace 1 [kW]','mean'),furnace2_mean=('Furnace 2 [kW]','mean'),
     wine_mean=('Wine cellar [kW]','mean'),office_mean=('Home office [kW]','mean'),
     micro_mean=('Microwave [kW]','mean'),living_mean=('Living room [kW]','mean'),
     well_mean=('Well [kW]','mean'),house_mean=('House overall [kW]','mean'),
     house_max=('House overall [kW]','max'),house_std=('House overall [kW]','std'),
     temp_mean=('temperature','mean')).fillna(0)
    agg.to_pickle(_CACHE)
n=len(agg); split=int(0.7*n)
FEAT=list(agg.columns); RULE=['house_mean','house_max','wine_mean','office_mean']; BLIND=[c for c in FEAT if c not in RULE]
LBNL_STANDBY=0.005
def phys_labels():
    f=agg.iloc[:split]
    wi=f['wine_mean'][f['wine_mean']>0.001].quantile(0.15); oi=f['office_mean'][f['office_mean']>0.001].quantile(0.15)
    ph=(((agg['wine_mean']>LBNL_STANDBY)&(agg['wine_mean']<=wi))|((agg['office_mean']>LBNL_STANDBY)&(agg['office_mean']<=oi)))
    mu=f['house_mean'].mean(); sd=f['house_mean'].std(); en=agg['house_mean']>(mu+2*sd)
    y=np.zeros(n,int); y[ph.values]=1; y[en.values]=2; return y
y=phys_labels(); ytr,yte=y[:split],y[split:]
def M(seed,w): return HistGradientBoostingClassifier(random_state=seed,max_depth=4) if w=="hgb" else xgb.XGBClassifier(n_estimators=100,max_depth=4,learning_rate=0.1,random_state=seed,n_jobs=1,eval_metric='mlogloss',verbosity=0)
def run(cols,seed,w,yv=None,perm=False):
    yt=(yv if yv is not None else y)[:split]; ye=(yv if yv is not None else y)[split:]
    Xa=agg[cols].values; sc=StandardScaler().fit(Xa[:split])
    yy=np.random.default_rng(seed).permutation(yt) if perm else yt
    m=M(seed,w).fit(sc.transform(Xa[:split]),yy); return f1_score(ye,m.predict(sc.transform(Xa[split:])),average='macro')

SEEDS=[42,1,7,123,2024,77,3,11,99,256,5,88,17,404,63,900,31,7777,50,12]
res={}
for w in ("hgb","xgb"):
    ex=[run(FEAT,s,w) for s in SEEDS]; bl=[run(BLIND,s,w) for s in SEEDS]; pm=[run(FEAT,s,w,perm=True) for s in SEEDS]
    gap=np.array(bl)-np.array(pm)
    res[w]=dict(exposed=(float(np.median(ex)),[float(np.percentile(ex,25)),float(np.percentile(ex,75))]),
                blind=(float(np.median(bl)),[float(np.percentile(bl,25)),float(np.percentile(bl,75))]),
                permuted=(float(np.median(pm)),[float(np.percentile(pm,25)),float(np.percentile(pm,75))]),
                gap=dict(mean=float(gap.mean()),sd=float(gap.std()),median=float(np.median(gap)),iqr=[float(np.percentile(gap,25)),float(np.percentile(gap,75))],min=float(gap.min()),max=float(gap.max())))
# bootstrap CI on gap over TEST resamples at seed 42 (fixed models)
Xb=agg[BLIND].values; Xf=agg[FEAT].values; sb=StandardScaler().fit(Xb[:split]); sf=StandardScaler().fit(Xf[:split])
pb=M(42,"hgb").fit(sb.transform(Xb[:split]),ytr).predict(sb.transform(Xb[split:]))
pp=M(42,"hgb").fit(sf.transform(Xf[:split]),np.random.default_rng(42).permutation(ytr)).predict(sf.transform(Xf[split:]))
r=np.random.default_rng(7); bs=[f1_score(yte[i],pb[i],average='macro')-f1_score(yte[i],pp[i],average='macro') for i in (r.integers(0,len(yte),len(yte)) for _ in range(3000))]
boot_ci=[float(np.percentile(bs,2.5)),float(np.percentile(bs,97.5))]

# ARBITRARY proxy: same prevalence as physics, but thresholds on UNRELATED features (fridge, furnace)
prev=np.bincount(y,minlength=3)/n  # [~0.766,0.205,0.029]
f=agg.iloc[:split]
# class2 = top prev[2] of fridge_mean ; class1 = next prev[1] of furnace1_mean (arbitrary, physically meaningless)
fr_thr=np.quantile(f['fridge_mean'],1-prev[2]); fu_thr=np.quantile(f['furnace1_mean'],1-prev[2]-prev[1])
ya=np.zeros(n,int); ya[(agg['furnace1_mean'].values>fu_thr)]=1; ya[(agg['fridge_mean'].values>fr_thr)]=2
ARB_RULE=['fridge_mean','fridge_max','furnace1_mean','furnace2_mean']; ARB_BLIND=[c for c in FEAT if c not in ARB_RULE]
arb=dict(prevalence={int(k):round(float(v),3) for k,v in enumerate(np.bincount(ya,minlength=3)/n)},
         exposed=round(run(FEAT,42,"hgb",yv=ya),3), blind=round(run(ARB_BLIND,42,"hgb",yv=ya),3),
         permuted=round(run(FEAT,42,"hgb",yv=ya,perm=True),3))
out=dict(n=n,test=n-split,seeds=len(SEEDS),class_prevalence={int(k):round(float(v),3) for k,v in enumerate(prev)},
         per_model=res, gap_bootstrap_ci_seed42=boot_ci, arbitrary_proxy=arb)
os.makedirs("results", exist_ok=True); print(json.dumps(out,indent=1)); json.dump(out,open("results/homec_robust_results.json","w"),indent=1)
