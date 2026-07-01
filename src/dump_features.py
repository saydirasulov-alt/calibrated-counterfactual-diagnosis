exec(open('casas_leakage_experiment.py').read().split('print("loading')[0])
import pandas as pd
ph={}
for h in HOMES:
    ph[h]=windows(event_flags(load(h)))
allW=pd.concat(ph,names=["home"]).reset_index(level=0)
allW.to_csv('casas_windows.csv',index=False)
print("saved", len(allW), "windows")
