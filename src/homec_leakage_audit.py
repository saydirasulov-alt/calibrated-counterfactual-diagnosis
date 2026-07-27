import os
import numpy as np, pandas as pd, json, warnings; warnings.filterwarnings("ignore")
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import f1_score
SEED=42; WINDOW=300; LBNL_STANDBY=0.005
df=pd.read_csv("HomeC.csv",low_memory=False); df.columns=[c.strip() for c in df.columns]
df['time']=pd.to_numeric(df['time'],errors='coerce')
for c in ['Fridge','Furnace 1','Furnace 2','Wine cellar','Home office','Microwave','Living room','Well','Garage door','Barn','Dishwasher']:
    df[c+' [kW]']=pd.to_numeric(df.get(c+' [kW]',0),errors='coerce').fillna(0)
df['House overall [kW]']=pd.to_numeric(df['House overall [kW]'],errors='coerce').fillna(0)
df['temperature']=pd.to_numeric(df['temperature'],errors='coerce').ffill()
df['episode']=(df['time']-df['time'].min())//WINDOW
agg=df.groupby('episode').agg(
 fridge_mean=('Fridge [kW]','mean'),fridge_max=('Fridge [kW]','max'),
 furnace1_mean=('Furnace 1 [kW]','mean'),furnace2_mean=('Furnace 2 [kW]','mean'),
 wine_mean=('Wine cellar [kW]','mean'),office_mean=('Home office [kW]','mean'),
 micro_mean=('Microwave [kW]','mean'),living_mean=('Living room [kW]','mean'),
 well_mean=('Well [kW]','mean'),house_mean=('House overall [kW]','mean'),
 house_max=('House overall [kW]','max'),house_std=('House overall [kW]','std'),
 temp_mean=('temperature','mean')).fillna(0)
n=len(agg); split=int(0.7*n)
FEAT=['fridge_mean','fridge_max','furnace1_mean','furnace2_mean','wine_mean','office_mean','micro_mean','living_mean','well_mean','house_mean','house_max','house_std','temp_mean']
RULE=['house_mean','house_max','wine_mean','office_mean']; BLIND=[c for c in FEAT if c not in RULE]
# leakage-free labels: thresholds fit on TRAIN only
f=agg.iloc[:split]
wi=f['wine_mean'][f['wine_mean']>0.001].quantile(0.15); oi=f['office_mean'][f['office_mean']>0.001].quantile(0.15)
ph=(((agg['wine_mean']>LBNL_STANDBY)&(agg['wine_mean']<=wi))|((agg['office_mean']>LBNL_STANDBY)&(agg['office_mean']<=oi)))
mu=f['house_mean'].mean(); sd=f['house_mean'].std(); en=agg['house_mean']>(mu+2*sd)
y=np.zeros(n,int); y[ph.values]=1; y[en.values]=2
ytr,yte=y[:split],y[split:]
def fitpred(cols,perm=False):
    Xa=agg[cols].values; sc=StandardScaler().fit(Xa[:split])
    yt=np.random.default_rng(0).permutation(ytr) if perm else ytr
    m=HistGradientBoostingClassifier(random_state=SEED,max_depth=4).fit(sc.transform(Xa[:split]),yt)
    return m.predict(sc.transform(Xa[split:]))
def mf(yt,yp): return f1_score(yt,yp,average='macro')
def boot_ci(yt,yp,nb=3000,seed=7):
    r=np.random.default_rng(seed); v=[]
    for _ in range(nb):
        idx=r.integers(0,len(yt),len(yt)); v.append(f1_score(yt[idx],yp[idx],average='macro'))
    return float(np.percentile(v,2.5)),float(np.percentile(v,97.5))
pe=fitpred(FEAT); pb=fitpred(BLIND); pp=fitpred(FEAT,perm=True)
me,mb,mp=mf(yte,pe),mf(yte,pb),mf(yte,pp)
cie,cib,cip=boot_ci(yte,pe),boot_ci(yte,pb),boot_ci(yte,pp)
# bootstrap CI on the gap rule-blind minus permuted (paired over same test resample)
r=np.random.default_rng(11); gaps=[]
for _ in range(3000):
    idx=r.integers(0,len(yte),len(yte)); gaps.append(f1_score(yte[idx],pb[idx],average='macro')-f1_score(yte[idx],pp[idx],average='macro'))
gap_ci=(float(np.percentile(gaps,2.5)),float(np.percentile(gaps,97.5))); gap_mean=float(np.mean(gaps))
def dist(yy): return {int(k):int(v) for k,v in zip(*np.unique(yy,return_counts=True))}
out=dict(episodes=n,train=split,test=n-split,seed=SEED,window_s=WINDOW,
    features_rule_exposed=FEAT,features_rule_blind=BLIND,dropped=RULE,
    class_dist_all=dist(y),class_dist_train=dist(ytr),class_dist_test=dist(yte),
    rule_exposed=dict(macro_f1=round(me,3),ci=[round(cie[0],3),round(cie[1],3)]),
    rule_blind=dict(macro_f1=round(mb,3),ci=[round(cib[0],3),round(cib[1],3)]),
    permuted=dict(macro_f1=round(mp,3),ci=[round(cip[0],3),round(cip[1],3)]),
    blind_minus_permuted=dict(mean=round(gap_mean,3),ci=[round(gap_ci[0],3),round(gap_ci[1],3)]))
print(json.dumps(out,indent=1))
os.makedirs("results", exist_ok=True); json.dump(out,open("results/homec_audit_results.json","w"),indent=1)
