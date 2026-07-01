"""Leave-one-home-out cross-home fault diagnosis (controlled injection; author-defined gold).
Optimized: per-episode diagnosis + candidate interventions precomputed once; 24 shuffle perms evaluated cheaply.
Hierarchical (home+episode) bootstrap CIs; cause acc, per-class, abstention, normal-FP. NOT real faults."""
import json,os,sys,collections,itertools
import numpy as np
sys.path.insert(0,os.path.dirname(__file__)); from ontology_engine import OntologyEngine
from sklearn.metrics import f1_score
ROOT=os.path.dirname(os.path.dirname(os.path.abspath(__file__))); os.chdir(ROOT)
bank=json.load(open("scenarios/fault_bank.json")); EP=bank["episodes"]; GI=bank["gold_intervention_map"]
homes=sorted({e["home"] for e in EP})
ALL=["CloseWindowI","RaiseSetpointI","InvalidateSensorI","CorrectOccupancyModeI"]
CLASSES=["Normal","CoolingLossI","SensorDegradationI","OccupancyModeConflictI","AbnormalDoorEventI"]
lab=lambda a: a or "Normal"
eng=OntologyEngine("ontology/causal_home_ontology.ttl",mappings_dir="mappings").load_event_map("configs/event_evidence.csv")
causes_of={a:[c for (c,) in eng.q(f"SELECT ?c WHERE {{ ?c chfd:causes chfd:{a} }}")] for a in CLASSES if a!="Normal"}
tc={i:(eng.q(f"SELECT ?c WHERE {{ chfd:{i} chfd:targetsCause ?c }}") or [["?"]])[0][0] for i in ALL}
prevents={a:[i for (i,) in eng.q(f"SELECT ?i WHERE {{ ?i chfd:prevents chfd:{a} }}")] for a in CLASSES if a!="Normal"}
reqev={i:[r for (r,) in eng.q(f"SELECT ?r WHERE {{ chfd:{i} chfd:requiresEvidence ?r }}")] for i in ALL}

# precompute per-episode ontology facts ONCE
def evid(e): return eng.events_to_evidence(e["home"],e["raw_events"])
PRE=[]
for e in EP:
    ev=evid(e); d=eng.decide(ev,e["mapping_confidence"]); abn=d.get("abnormality") or "Normal"
    cand=[i for i in prevents.get(abn,[]) if all(r in ev for r in reqev[i])]
    og_off=[a["intervention"] for a in eng.admissible_interventions(abn,ev)] if abn!="Normal" else []
    rec={"home":e["home"],"ev":ev,"y_true":lab(e["gold"]["abnormality"]),"og_abn":abn}
    rec["og_cause"]=d.get("cause"); rec["og_chosen"]=d.get("intervention"); rec["og_offered"]=og_off
    rec["cand"]=cand; rec["gold_causes"]=e["gold"]["causes"]; rec["gold_interv"]=set(e["gold"]["interventions"])
    rec["is_act"]=e["gold"]["decision"]=="act"; rec["is_normal"]=(e["gold"]["abnormality"] is None and e["gold"].get("observable",True)); rec["observable"]=e["gold"].get("observable",True); rec["raw"]=e["raw_events"]
    PRE.append(rec)
def metrics(rows):
    obs=[r for r in rows if r.get("observable",True)]
    yt=[r["y_true"] for r in obs]; yp=[r["yp"] for r in obs]
    f1=f1_score(yt,yp,labels=CLASSES,average="macro",zero_division=0) if obs else 0.0
    unobs=[r for r in rows if not r.get("observable",True)]
    abst_acc=sum(1 for r in unobs if r["yp"]=="Normal" or not r.get("offered"))/max(len(unobs),1)
    act=[r for r in rows if r["is_act"]]
    cz=sum(1 for r in act if r.get("cause") in (r["gold_causes"] or []))/max(len(act),1)
    iv=sum(1 for r in act if r.get("chosen") in r["gold_interv"])/max(len(act),1)
    off=sum(len(r.get("offered",[])) for r in act); inv=sum(1 for r in act for i in r.get("offered",[]) if i not in r["gold_interv"])
    nm=[r for r in rows if r["is_normal"]]; nfp=sum(1 for r in nm if r["yp"]!="Normal")/max(len(nm),1)
    pair=sum(1 for r in act if (r.get("cause") in (r["gold_causes"] or [])) and (r.get("chosen") in r["gold_interv"]))/max(len(act),1)
    return dict(macroF1=f1,cause_acc=cz,intervention_acc=iv,cause_interv_pair_acc=pair,invalid_rate=inv/max(off,1),normal_fp=nfp,abstention_acc_unobservable=abst_acc)

# build per-variant per-episode prediction rows from precomputed facts + learned tables (train-only)
def rows_for(variant,test_home,perm=None):
    train=[p for p in PRE if p["home"]!=test_home]; test=[p for p in PRE if p["home"]==test_home]
    raw_tab=collections.defaultdict(collections.Counter); sem_tab=collections.defaultdict(collections.Counter); act_tab=collections.defaultdict(collections.Counter)
    # need raw events for raw-ID: stored in PRE['raw']
    for p,e in zip([x for x in PRE if x["home"]!=test_home],[x for x in EP if x["home"]!=test_home]):
        y=p["y_true"]
        for rid,val in e["raw_events"]: raw_tab[(rid,val)][y]+=1
        for x in p["ev"]: sem_tab[x][y]+=1
        if e["gold"]["interventions"]: act_tab[y][e["gold"]["interventions"][0]]+=1
    res=[]
    for p,e in zip(test,[x for x in EP if x["home"]==test_home]):
        base=dict(y_true=p["y_true"],gold_causes=p["gold_causes"],gold_interv=p["gold_interv"],is_act=p["is_act"],is_normal=p["is_normal"],observable=p["observable"])
        if variant=="raw-ID":
            v=collections.Counter()
            for k in e["raw_events"]:
                if tuple(k) in raw_tab: v+=raw_tab[tuple(k)]
            base.update(yp=v.most_common(1)[0][0] if v else "Normal",cause=None,chosen=None,offered=[])
        elif variant=="semantic-relation-free":
            v=collections.Counter()
            for x in p["ev"]: v+=sem_tab[x]
            yp=v.most_common(1)[0][0] if v else "Normal"; ch=act_tab[yp].most_common(1)[0][0] if act_tab[yp] else None
            base.update(yp=yp,cause=None,chosen=ch,offered=[ch] if ch else [])
        elif variant=="shuffled":
            stc={i:tc[s] for i,s in zip(ALL,perm)}
            off=[i for i in p["cand"] if stc[i] in causes_of.get(p["og_abn"],[])]
            base.update(yp=p["og_abn"],cause=p["og_cause"],chosen=off[0] if off else None,offered=off)
        else:
            base.update(yp=p["og_abn"],cause=p["og_cause"],chosen=p["og_chosen"],offered=p["og_offered"])
        res.append(base)
    return res
def run(variant,perm=None): return {h:rows_for(variant,h,perm) for h in homes}
def hci(per_home,nboot=600):
    base=metrics([r for h in homes for r in per_home[h]]); rng=np.random.default_rng(0); f1=[]
    for _ in range(nboot):
        rows=[]
        for h in rng.choice(homes,len(homes)):
            pool=per_home[h]; idx=rng.integers(0,len(pool),len(pool)); rows+=[pool[i] for i in idx]
        f1.append(metrics(rows)["macroF1"])
    return base,[float(np.percentile(f1,2.5)),float(np.percentile(f1,97.5))]

# ---- strong ML baselines on shared SEMANTIC features (multi-hot over evidence vocabulary) ----
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
VOCAB=sorted({x for p in PRE for x in p["ev"]})
def feat(ev): return [1 if v in ev else 0 for v in VOCAB]
ACTLOOKUP={}  # filled per fold
def ml_rows(model_name,test_home):
    tr=[p for p in PRE if p["home"]!=test_home]; te=[p for p in PRE if p["home"]==test_home]
    X=[feat(p["ev"]) for p in tr]; y=[p["y_true"] for p in tr]
    act=collections.defaultdict(collections.Counter)
    for p in tr:
        if p["gold_interv"]: act[p["y_true"]][list(p["gold_interv"])[0]]+=1
    M={"logistic":LogisticRegression(max_iter=500),"random-forest":RandomForestClassifier(n_estimators=80,random_state=42),
       "gbt":HistGradientBoostingClassifier(random_state=42)}[model_name]
    M.fit(X,y); res=[]
    for p in te:
        yp=M.predict([feat(p["ev"])])[0]; ch=act[yp].most_common(1)[0][0] if act[yp] else None
        res.append(dict(y_true=p["y_true"],yp=yp,cause=None,chosen=ch,offered=[ch] if ch else [],
                        gold_causes=p["gold_causes"],gold_interv=p["gold_interv"],is_act=p["is_act"],is_normal=p["is_normal"],observable=p["observable"]))
    return res

out={"protocol":"LOHO, 5 homes, unseen raw IDs, 200 controlled episodes, hierarchical (home+episode) bootstrap",
     "caveat":"controlled fault injection, author-defined gold; NOT real faults; cross-home variation is identifier-level only","results":{}}
for v in ["raw-ID","semantic-relation-free","logistic","random-forest","gbt","ontology-guided"]:
    ph={h:(ml_rows(v,h) if v in ("logistic","random-forest","gbt") else rows_for(v,h)) for h in homes}
    base,ci=hci(ph); out["results"][v]={**{k:round(x,3) for k,x in base.items()},"macroF1_hCI":[round(ci[0],3),round(ci[1],3)]}
    if v=="ontology-guided": out["per_home_macroF1"]={h:round(metrics(ph[h])["macroF1"],3) for h in homes}
covs=[metrics([r for h in homes for r in run("shuffled",list(perm)).get(h,[])])["intervention_acc"] for perm in itertools.permutations(ALL)]
import numpy as _n; c=_n.array(covs)
og_cov=out["results"]["ontology-guided"]["intervention_acc"]
out["shuffled_cause_consistent_coverage_24perms"]={"min":float(c.min()),"mean":round(float(c.mean()),3),"median":float(_n.median(c)),"max":float(c.max()),"p_value_ge_ontology":round(float((c>=og_cov).mean()),3),"n_perms":len(c)}
os.makedirs("results",exist_ok=True); json.dump(out,open("results/loho_results.json","w"),indent=2)
r=out["results"]
print("=== LOHO (controlled, hierarchical CI) ===")
print(f"  {'variant':24s} {'F1':>6} {'hCI':>16} {'cause':>6} {'interv':>7} {'pair':>6} {'normFP':>7}")
for v in r: print(f"  {v:24s} {r[v]['macroF1']:>6} {str(r[v]['macroF1_hCI']):>16} {r[v]['cause_acc']:>6} {r[v]['intervention_acc']:>7} {r[v]['cause_interv_pair_acc']:>6} {r[v]['normal_fp']:>7}")
print("  per-home ontology-guided macro-F1:",out["per_home_macroF1"])
print("  shuffled cause-consistent intervention coverage (24 perms): "+str(out["shuffled_cause_consistent_coverage_24perms"]))
