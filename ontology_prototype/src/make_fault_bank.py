"""Single controlled fault bank across HETEROGENEOUS homes. Missing-instrumentation episodes are KEPT
(gold = abstain/unobservable), not skipped. Gold by independent domain rules. Seed=42. ONE source of truth."""
import json, random, os
random.seed(42)
H=json.load(open("scenarios/home_raw_ids.json"))
def g(h,e): return H[h].get(e)
# fault TYPE -> needed sensors to OBSERVE+ACT, and the gold cause/intervention if fully observable
TYPES={
 "cooling_window": dict(temp=1,need=["Window"],val_window="open",abn="CoolingLossI",cause="OpenWindowCauseI",interv="CloseWindowI"),
 "cooling_demand": dict(temp=1,need=["Cooling"],val_cooling="active",abn="CoolingLossI",cause="ExcessiveCoolingDemandI",interv="RaiseSetpointI"),
 "degradation":    dict(need=["Motion"],val_motion="burst",abn="SensorDegradationI",cause="DegradedSensorI",interv="InvalidateSensorI"),
 "occupancy":      dict(need=["Motion","Mode"],val_motion="present",val_mode="away",abn="OccupancyModeConflictI",cause="AwayMotionI",interv="CorrectOccupancyModeI"),
 "door":           dict(need=["Door","NightDoor"],abn="AbnormalDoorEventI",cause="NightDoorOpenI",interv=None),  # no intervention -> abstain even if observable
}
def build(h,t):
    c=TYPES[t]; ev=[]
    if c.get("temp") and g(h,"Temp"): ev.append([g(h,"Temp"),"high"])
    observable=True
    for ent in c["need"]:
        rid=g(h,ent)
        if rid is None: observable=False; continue
        val={"Window":"open","Cooling":"active","Motion":c.get("val_motion","present"),"Mode":"away","Door":"open","NightDoor":"open"}[ent]
        ev.append([rid,val])
    if not observable:                          # fault present but unobservable (missing sensor)
        return ev,{"decision":"abstain","abnormality":None,"true_fault":c["abn"],"observable":False,"causes":[],"interventions":[],"reason":"insufficient instrumentation"}
    if c["interv"] is None:                      # observable but no automated intervention -> abstain
        return ev,{"decision":"abstain","abnormality":c["abn"],"observable":True,"causes":[c["cause"]],"interventions":[]}
    return ev,{"decision":"act","abnormality":c["abn"],"observable":True,"causes":[c["cause"]],"interventions":[c["interv"]]}
def special(h,kind):
    if kind=="normal":    return [[g(h,"Motion"),"present"]] if g(h,"Motion") else None,{"decision":"abstain","abnormality":None,"observable":True,"causes":[],"interventions":[]}
    if kind=="ambiguous": 
        if g(h,"Temp") and g(h,"Motion"): return [[g(h,"Temp"),"high"],[g(h,"Motion"),"burst"]],{"decision":"abstain","abnormality":None,"observable":False,"causes":[],"interventions":[],"reason":"ambiguous"}
        return None,None
bank=[]
for h in H:
    for t in TYPES:
        for rep in range(6):
            ev,gold=build(h,t)
            bank.append({"home":h,"kind":t,"raw_events":[list(x) for x in ev],"mapping_confidence":round(random.uniform(0.7,1.0),2),"gold":gold})
    for kind in ["normal","ambiguous"]:
        for rep in range(6):
            r=special(h,kind)
            if r and r[0] is not None: bank.append({"home":h,"kind":kind,"raw_events":[list(x) for x in r[0]],"mapping_confidence":round(random.uniform(0.7,1.0),2),"gold":r[1]})
GI={"CoolingLossI":["CloseWindowI","RaiseSetpointI"],"SensorDegradationI":["InvalidateSensorI"],
    "OccupancyModeConflictI":["CorrectOccupancyModeI"],"AbnormalDoorEventI":[]}
json.dump({"gold_intervention_map":GI,"episodes":bank},open("scenarios/fault_bank.json","w"),indent=2)
from collections import Counter
print(f"{len(bank)} episodes; decisions:",dict(Counter(e['gold']['decision'] for e in bank)))
print("  per-home:",dict(Counter(e['home'] for e in bank)))
