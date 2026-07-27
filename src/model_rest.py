import json, numpy as np, pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import f1_score
allW=pd.read_csv('results/casas_windows.csv'); HOMES=sorted(allW.home.unique())
CLASSES=["Normal","AbnormalDoorEvent","SensorDegradation","OccupancyModeConflict"]
LOCS=["Bedroom","Kitchen","LivingRoom","Bathroom","WorkArea","OutsideDoor"]
GENERIC=[f"cnt_{L}" for L in LOCS]+["n_events","n_uniq_loc","n_on","n_off","n_open","n_close","dur_s"]
FULL=GENERIC+["f_time_nightdoor","f_interval_burst2s","f_span_awaymotion"]
def loho(cols,fac):
    macros,pc=[],{c:[] for c in CLASSES}
    for th in HOMES:
        tr=allW[allW.home!=th]; te=allW[allW.home==th]
        m=fac(); m.fit(tr[cols].values,tr.label.values); pred=m.predict(te[cols].values)
        yte=te.label.values
        macros.append(f1_score(yte,pred,labels=CLASSES,average="macro",zero_division=0))
        for c in CLASSES:
            if (yte==c).sum()>0: pc[c].append(f1_score(yte==c,pred==c,zero_division=0))
    return round(float(np.mean(macros)),3),{c:round(float(np.mean(v)),3) for c,v in pc.items() if v}
gbt=lambda:HistGradientBoostingClassifier(max_iter=200,learning_rate=0.1,max_depth=6,random_state=42)
rf =lambda:RandomForestClassifier(n_estimators=120,random_state=42,n_jobs=-1,class_weight="balanced")
lr =lambda:make_pipeline(StandardScaler(),LogisticRegression(max_iter=1000,class_weight="balanced"))
import sys
VALID = ("lrdeconf", "full")
if len(sys.argv) < 2 or sys.argv[1] not in VALID:
    print(__doc__ or "")
    print("usage: python src/model_rest.py {lrdeconf|full}")
    print()
    print("  lrdeconf  add the LogisticRegression rule-blind (DECONF) baseline")
    print("  full      add GBT / RandomForest / LogisticRegression on the FULL")
    print("            (rule-exposed) feature set")
    print()
    print("Both stages append to results/casas_partial.json, which is created by")
    print("src/model_run.py -- run that first.")
    sys.exit(1)
which = sys.argv[1]
res=json.load(open('results/casas_partial.json'))
if which=="lrdeconf":
    m,pc=loho(GENERIC,lr); res["fair_DECONF"]["LogisticRegression"]={"macro_f1":m,"per_class_f1":pc}; print("DECONF LR",m,pc)
elif which=="full":
    res.setdefault("fair_FULL",{})
    for n,f in [("GBT",gbt),("RandomForest",rf),("LogisticRegression",lr)]:
        if n in res["fair_FULL"]: continue
        m,pc=loho(FULL,f); res["fair_FULL"][n]={"macro_f1":m,"per_class_f1":pc}
        json.dump(res,open('results/casas_partial.json','w'),indent=2); print("FULL",n,m,pc)
json.dump(res,open('results/casas_partial.json','w'),indent=2); print("ok")
