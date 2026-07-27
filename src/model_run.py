import json, numpy as np, pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import f1_score
rng=np.random.default_rng(42)
allW=pd.read_csv('results/casas_windows.csv')
HOMES=sorted(allW.home.unique())
CLASSES=["Normal","AbnormalDoorEvent","SensorDegradation","OccupancyModeConflict"]
LOCS=["Bedroom","Kitchen","LivingRoom","Bathroom","WorkArea","OutsideDoor"]
GENERIC=[f"cnt_{L}" for L in LOCS]+["n_events","n_uniq_loc","n_on","n_off","n_open","n_close","dur_s"]
F_TIME,F_INT,F_SPAN="f_time_nightdoor","f_interval_burst2s","f_span_awaymotion"
FULL=GENERIC+[F_TIME,F_INT,F_SPAN]
def loho(cols,fac,permute=False):
    macros,pc=[],{c:[] for c in CLASSES}
    for th in HOMES:
        tr=allW[allW.home!=th]; te=allW[allW.home==th]
        Xtr,ytr=tr[cols].values,tr.label.values.copy(); Xte,yte=te[cols].values,te.label.values
        if permute: ytr=rng.permutation(ytr)
        if len(np.unique(ytr))<2: continue
        m=fac(); m.fit(Xtr,ytr); pred=m.predict(Xte)
        macros.append(f1_score(yte,pred,labels=CLASSES,average="macro",zero_division=0))
        for c in CLASSES:
            if (yte==c).sum()>0: pc[c].append(f1_score(yte==c,pred==c,zero_division=0))
    return round(float(np.mean(macros)),3),{c:round(float(np.mean(v)),3) for c,v in pc.items() if v}
gbt=lambda:HistGradientBoostingClassifier(max_iter=200,learning_rate=0.1,max_depth=6,random_state=42)
rf =lambda:RandomForestClassifier(n_estimators=120,random_state=42,n_jobs=-1,class_weight="balanced")
lr =lambda:make_pipeline(StandardScaler(),LogisticRegression(max_iter=1000,class_weight="balanced"))
res=json.load(open('results/casas_partial.json')) if __import__('os').path.exists('results/casas_partial.json') else {}
# negative control
m,pc=loho(FULL,gbt,permute=True); res["negctrl"]={"macro_f1":m,"per_class_f1":pc}
json.dump(res,open('results/casas_partial.json','w'),indent=2); print("negctrl",m,pc)
# fair baseline DECONF
res["fair_DECONF"]={}
for n,f in [("GBT",gbt),("RandomForest",rf),("LogisticRegression",lr)]:
    m,pc=loho(GENERIC,f); res["fair_DECONF"][n]={"macro_f1":m,"per_class_f1":pc}
    json.dump(res,open('results/casas_partial.json','w'),indent=2); print("DECONF",n,m,pc)
# fair baseline FULL
res["fair_FULL"]={}
for n,f in [("GBT",gbt),("RandomForest",rf),("LogisticRegression",lr)]:
    m,pc=loho(FULL,f); res["fair_FULL"][n]={"macro_f1":m,"per_class_f1":pc}
    json.dump(res,open('results/casas_partial.json','w'),indent=2); print("FULL",n,m,pc)
print("DONE")
