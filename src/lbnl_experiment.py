import os, json, numpy as np, pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import f1_score, accuracy_score
rng=np.random.default_rng(42)
D="data/lbnl"

cls={
 'FCU_FaultFree':'FaultFree',
 'FCU_SensorBias_RMTemp_+2C':'SensorBias','FCU_SensorBias_RMTemp_-2C':'SensorBias',
 'FCU_SensorBias_RMTemp_+4C':'SensorBias','FCU_SensorBias_RMTemp_-4C':'SensorBias',
 'FCU_VLVStuck_Cooling_0':'ValveStuck','FCU_VLVStuck_Cooling_100':'ValveStuck',
 'FCU_VLVLeak_Cooling_50':'ValveLeak','FCU_VLVLeak_Heating_50':'ValveLeak',
 'FCU_OADMPRStuck_0':'DamperStuck','FCU_OADMPRStuck_100':'DamperStuck',
 'FCU_Fouling_Cooling_Waterside_Severe':'Fouling','FCU_Fouling_Heating_Waterside_Severe':'Fouling',
 'FCU_FilterRestriction_50%':'AirflowRestriction','FCU_FanOutletBlockage':'AirflowRestriction',
}
RAW=['FCU_CTRL','FAN_CTRL','RM_TEMP','RMCLGSPT','RMHTGSPT','FCU_MAT','FCU_DAT','FCU_RAT','FCU_CVLV','FCU_CVLV_DM',
 'FCU_CLG_GPM','FCU_CLG_EWT','FCU_CLG_RWT','FCU_HVLV','FCU_HVLV_DM','FCU_HTG_GPM','FCU_HTG_EWT','FCU_HTG_RWT',
 'FCU_DA_CFM','FCU_OA_CFM','FCU_DMPR','FCU_DMPR_DM','FCU_SPD','FCU_OAT','FCU_WAT','FCU_MA_HUMD','FCU_OA_HUMD','FCU_DA_HUMD','FCU_RA_HUMD']

def feats(df):
    df=df.copy()
    df['dT_clg']=df.RM_TEMP-df.RMCLGSPT
    df['dT_htg']=df.RM_TEMP-df.RMHTGSPT
    df['clg_vlv_mismatch']=df.FCU_CVLV-df.FCU_CVLV_DM   # position vs command (actuator faults)
    df['htg_vlv_mismatch']=df.FCU_HVLV-df.FCU_HVLV_DM
    df['dmpr_mismatch']=df.FCU_DMPR-df.FCU_DMPR_DM
    df['da_ra_dT']=df.FCU_DAT-df.FCU_RAT
    df['ma_oa_dT']=df.FCU_MAT-df.FCU_OAT
    return df
FEATS=RAW+['dT_clg','dT_htg','clg_vlv_mismatch','htg_vlv_mismatch','dmpr_mismatch','da_ra_dT','ma_oa_dT']

Xtr_l,ytr_l,Xte_l,yte_l,blk_l=[],[],[],[],[]
for si,(fn,label) in enumerate(cls.items()):
    p=os.path.join(D,fn+'.csv')
    if not os.path.exists(p): p=p+'.gz'   # pandas reads gzip transparently by extension
    df=pd.read_csv(p)
    for c in RAW: df[c]=pd.to_numeric(df[c],errors='coerce')
    df=df.dropna(subset=RAW).reset_index(drop=True)
    df=df.groupby(np.arange(len(df))//30).mean(numeric_only=True).reset_index(drop=True)  # 30-min block-mean downsample (1-min -> 30-min; manuscript protocol, n_test=78,840)
    df=feats(df)
    n=len(df); cut=int(n*0.70)   # temporal split: first 70% train, last 30% test (leakage-controlled)
    Xtr_l.append(df.iloc[:cut][FEATS].values); ytr_l.append([label]*cut)
    Xte_l.append(df.iloc[cut:][FEATS].values); yte_l.append([label]*(n-cut))
    blk_l.append([si*1000+(k//48) for k in range(n-cut)])   # scenario-day blocks (48 half-hours/day) for block-bootstrap CIs

Xtr=np.vstack(Xtr_l); ytr=np.array([x for s in ytr_l for x in s])
Xte=np.vstack(Xte_l); yte=np.array([x for s in yte_l for x in s])
blk=np.array([x for s in blk_l for x in s])

# balance TRAIN per class (subsample to min class count) for a fair multi-class problem
labels=sorted(set(ytr))
mincount=min(min((ytr==l).sum() for l in labels),5000)
idx=[]
for l in labels:
    li=np.where(ytr==l)[0]; idx.extend(rng.choice(li,size=mincount,replace=False))
idx=np.array(idx); rng.shuffle(idx)
Xtr_b,ytr_b=Xtr[idx],ytr[idx]
print(f"classes={labels}\ntrain(balanced)={Xtr_b.shape}, test={Xte.shape}, per-class train={mincount}")

def ece(y_true,proba,classes,bins=15):
    conf=proba.max(1); pred=classes[proba.argmax(1)]; corr=(pred==y_true).astype(float)
    e=0.0; N=len(y_true)
    for b in range(bins):
        lo,hi=b/bins,(b+1)/bins
        m=(conf>lo)&(conf<=hi)
        if m.sum()>0: e+=abs(corr[m].mean()-conf[m].mean())*m.sum()/N
    return e
def brier(y_true,proba,classes):
    oh=np.zeros_like(proba); ci={c:i for i,c in enumerate(classes)}
    for i,y in enumerate(y_true): oh[i,ci[y]]=1
    return float(((proba-oh)**2).sum(1).mean())
def reliability(y_true,proba,classes,bins=10):
    conf=proba.max(1); pred=classes[proba.argmax(1)]; corr=(pred==y_true).astype(float)
    out=[]
    for b in range(bins):
        lo,hi=b/bins,(b+1)/bins; m=(conf>lo)&(conf<=hi)
        if m.sum()>0: out.append([round(float(conf[m].mean()),4),round(float(corr[m].mean()),4),int(m.sum())])
    return out

models={
 'GBT (ours, gradient-boosted trees)':HistGradientBoostingClassifier(max_iter=150,learning_rate=0.12,max_depth=6,random_state=42),
 'RandomForest':RandomForestClassifier(n_estimators=80,max_depth=16,random_state=42,n_jobs=-1),
 'LogisticRegression':make_pipeline(StandardScaler(),LogisticRegression(max_iter=800)),
}
res={}
relig=None
relall={}
proba_store={}
for name,m in models.items():
    m.fit(Xtr_b,ytr_b)
    classes=np.array(m.classes_)
    proba=m.predict_proba(Xte); pred=classes[proba.argmax(1)]
    macro=f1_score(yte,pred,average='macro'); acc=accuracy_score(yte,pred)
    perclass={c:round(float(f1_score(yte==c,pred==c)),3) for c in labels}
    res[name]={'macro_f1':round(float(macro),3),'accuracy':round(float(acc),3),
               'brier':round(brier(yte,proba,classes),3),'ece':round(ece(yte,proba,classes),3),
               'per_class_f1':perclass}
    relall[name]=reliability(yte,proba,classes)
    proba_store[name]=(proba,classes)
    if name.startswith("GBT"): relig=reliability(yte,proba,classes)
    json.dump(res,open("results/fcu_partial.json","w"))
    print(f"{name}: macroF1={macro:.3f} acc={acc:.3f} brier={res[name]['brier']} ece={res[name]['ece']}")

# ---- scenario-day block-bootstrap 95% CIs (500 resamples, seed 42) for GBT vs RF ----
def _ece(y,conf,corr):
    e=0.0; N=len(y)
    for b in range(15):
        lo,hi=b/15,(b+1)/15; mm=(conf>lo)&(conf<=hi)
        if mm.sum()>0: e+=abs(corr[mm].mean()-conf[mm].mean())*mm.sum()/N
    return e
def _mf1(y,pred,K):
    cm=np.bincount(y*K+pred,minlength=K*K).reshape(K,K).astype(float)
    tp=np.diag(cm); fp=cm.sum(0)-tp; fn=cm.sum(1)-tp
    f=np.where((2*tp+fp+fn)>0,2*tp/(2*tp+fp+fn),0.0); return float(f.mean())
K=len(labels); lab2i={c:i for i,c in enumerate(labels)}; yci=np.array([lab2i[v] for v in yte])
gp,gcl=proba_store['GBT (ours, gradient-boosted trees)']; rp,rcl=proba_store['RandomForest']
gconf=gp.max(1); gpred=np.array([lab2i[gcl[j]] for j in gp.argmax(1)])
rconf=rp.max(1); rpred=np.array([lab2i[rcl[j]] for j in rp.argmax(1)])
ub=np.unique(blk); byid={b:np.where(blk==b)[0] for b in ub}
bg=np.random.default_rng(42); B={'gE':[],'rE':[],'gF':[],'rF':[],'gapE':[],'gapF':[]}
for _ in range(500):
    s=bg.choice(ub,size=len(ub),replace=True); ii=np.concatenate([byid[b] for b in s]); y=yci[ii]
    B['gE'].append(_ece(y,gconf[ii],(gpred[ii]==y).astype(float)))
    B['rE'].append(_ece(y,rconf[ii],(rpred[ii]==y).astype(float)))
    B['gF'].append(_mf1(y,gpred[ii],K)); B['rF'].append(_mf1(y,rpred[ii],K))
    B['gapE'].append(B['rE'][-1]-B['gE'][-1]); B['gapF'].append(B['gF'][-1]-B['rF'][-1])
def _ci(a): lo,hi=np.percentile(a,[2.5,97.5]); return [round(float(lo),3),round(float(hi),3)]
bootstrap_ci={'GBT_ECE':_ci(B['gE']),'RF_ECE':_ci(B['rE']),'GBT_macroF1':_ci(B['gF']),'RF_macroF1':_ci(B['rF']),
              'ECE_gap_RF_minus_GBT':{'mean':round(float(np.mean(B['gapE'])),3),'ci':_ci(B['gapE'])},
              'F1_gap_GBT_minus_RF':{'mean':round(float(np.mean(B['gapF'])),3),'ci':_ci(B['gapF'])}}
print("block-bootstrap 95% CI:",json.dumps(bootstrap_ci))

out={'dataset':'LBNL FDD FCU (HVACSIM+ simulation, ground-truth labels)','n_classes':len(labels),'classes':labels,
     'protocol':'temporal 70/30 split per scenario (leakage-controlled), 30-min block-mean resolution, 1 year',
     'n_train_balanced':int(Xtr_b.shape[0]),'n_test':int(Xte.shape[0]),'n_features':len(FEATS),
     'results':res,'bootstrap_ci':bootstrap_ci,'reliability_GBT':relig}
json.dump(out,open('results/fcu_results.json','w'),indent=2)
json.dump(relall,open('results/reliability_compare.json','w'),indent=2)
print("saved fcu_results.json")
