"""Unit/integration tests for CHFD v0.3."""
import os,sys,subprocess
sys.path.insert(0,os.path.join(os.path.dirname(__file__),"..","src"))
ROOT=os.path.join(os.path.dirname(__file__),"..")
from ontology_engine import OntologyEngine
E=OntologyEngine(os.path.join(ROOT,"ontology","causal_home_ontology.ttl"),
                 mappings_dir=os.path.join(ROOT,"mappings")).load_event_map(os.path.join(ROOT,"configs","event_evidence.csv"))
def test_loads(): assert len(E.g)>150
def test_cross_home_norm(): assert E.normalize_sensor("hh103","PIR_K")["sensor_type"]=="MotionSensor"
def test_events_to_evidence():
    assert E.events_to_evidence("hh102",[("M014","present"),("Mode","away")])==["OccupancyObs","AwayModeState"]
def test_cross_home_end_to_end_identical():
    outs=set()
    for h,mid in [("hh101","M001"),("hh102","M014"),("hh103","PIR_K")]:
        d=E.decide(E.events_to_evidence(h,[(mid,"present"),("Mode","away")]),0.9)
        outs.add((d.get("abnormality"),d.get("intervention")))
    assert len(outs)==1   # same diagnosis from different raw IDs
def test_cause_specific_ranking():
    assert E.rank_causes("CoolingLossI",["WindowOpenState"])[0][0]=="OpenWindowCauseI"
    assert E.rank_causes("CoolingLossI",["CoolingActiveState"])[0][0]=="ExcessiveCoolingDemandI"
def test_admissibility_ontology_driven():
    inv=[a["intervention"] for a in E.admissible_interventions("SensorDegradationI",["BurstObs"])]
    assert inv==["InvalidateSensorI"]
def test_requires_evidence_blocks(): assert E.decide(["OccupancyObs"],0.9)["decision"]=="abstain"
def test_low_conf_abstain(): assert E.decide(["TempDeltaObs","WindowOpenState"],0.3)["decision"]=="abstain"
def test_loho_raw_id_collapses():
    import json,subprocess as sp
    sp.run([sys.executable,os.path.join(ROOT,"src","make_fault_bank.py")],cwd=ROOT,check=True,capture_output=True)
    sp.run([sys.executable,os.path.join(ROOT,"src","loho_experiment.py")],cwd=ROOT,check=True,capture_output=True)
    r=json.load(open(os.path.join(ROOT,"results","loho_results.json")))["results"]
    assert r["raw-ID"]["macroF1"] < 0.3                       # raw-ID fails on unseen homes
    assert r["random-forest"]["macroF1"] > 0.6               # strong semantic baseline transfers
    assert r["ontology-guided"]["cause_interv_pair_acc"] > max(r[b]["cause_interv_pair_acc"] for b in ["logistic","random-forest","gbt"])  # ontology unique on cause-intervention pairing
def test_pipeline():
    r=subprocess.run([sys.executable,os.path.join(ROOT,"src","run_all.py")],cwd=ROOT,capture_output=True,text=True)
    assert r.returncode==0 and "14/14" in r.stdout and "ontology-guided" in r.stdout
if __name__=="__main__":
    fns=[v for k,v in sorted(globals().items()) if k.startswith("test_")]; p=0
    for fn in fns:
        try: fn(); p+=1; print("PASS",fn.__name__)
        except AssertionError: print("FAIL",fn.__name__)
    print(f"{p}/{len(fns)} passed")
