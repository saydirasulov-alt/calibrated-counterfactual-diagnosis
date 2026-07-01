"""Competency questions (SPARQL) for CHFD v0.2 -> results/competency_questions.json. Positive + negative."""
import argparse, json, os, rdflib
ap=argparse.ArgumentParser(); ap.add_argument("--ontology",default="ontology/causal_home_ontology.ttl")
ap.add_argument("--out",default="results/competency_questions.json"); A=ap.parse_args()
os.makedirs(os.path.dirname(A.out) or ".",exist_ok=True)
g=rdflib.Graph(); g.parse(A.ontology,format="turtle")
PFX=("PREFIX chfd: <https://w3id.org/chfd#>\nPREFIX rdf: <http://www.w3.org/1999/02/22-rdf-syntax-ns#>\n"
     "PREFIX rdfs: <http://www.w3.org/2000/01/rdf-schema#>\nPREFIX sosa: <http://www.w3.org/ns/sosa/>\n")
def ask(q): return {str(r[0]).split('#')[-1] for r in g.query(PFX+q)}
CQ=[
 ("Which causes lead to CoolingLoss?","SELECT ?c WHERE { ?c chfd:causes chfd:CoolingLossI }",{"OpenWindowCauseI","ExcessiveCoolingDemandI"}),
 ("Which interventions prevent CoolingLoss?","SELECT ?i WHERE { ?i chfd:prevents chfd:CoolingLossI }",{"CloseWindowI","RaiseSetpointI"}),
 ("Which cause does CloseWindow target?","SELECT ?c WHERE { chfd:CloseWindowI chfd:targetsCause ?c }",{"OpenWindowCauseI"}),
 ("What evidence does CloseWindow require?","SELECT ?e WHERE { chfd:CloseWindowI chfd:requiresEvidence ?e }",{"WindowOpenState"}),
 ("Which observations indicate SensorDegradation?","SELECT ?o WHERE { ?o chfd:indicates chfd:SensorDegradationI }",{"BurstObs"}),
 ("Which evidence supports the OpenWindow cause specifically?","SELECT ?e WHERE { ?e chfd:supportsCause chfd:OpenWindowCauseI }",{"WindowOpenState"}),
 ("Which conditions enable CoolingLoss?","SELECT ?e WHERE { ?e chfd:enables chfd:CoolingLossI }",{"WindowOpenState","CoolingActiveState"}),
 ("Which sensors observe occupancy in hh101?","SELECT ?s WHERE { ?s chfd:deployedIn chfd:hh101 ; chfd:observes chfd:OccupancyObs }",{"M001"}),
 ("Which room is D002 in?","SELECT ?r WHERE { chfd:D002 chfd:locatedIn ?r }",{"LivingRoom"}),
 ("Which CHFD sensor classes align to sosa:Sensor?","SELECT ?c WHERE { ?c rdfs:subClassOf sosa:Sensor }",
   {"Sensor","MotionSensor"}),
 # negative tests
 ("NEG: any intervention that both causes and prevents the same abnormality?","SELECT ?i WHERE { ?i chfd:prevents ?a . ?i chfd:causes ?a }",set()),
 ("NEG: does CloseWindow target a cause of SensorDegradation? (must be empty)","SELECT ?c WHERE { chfd:CloseWindowI chfd:targetsCause ?c . ?c chfd:causes chfd:SensorDegradationI }",set()),
 ("NEG: any Observation asserted to cause an abnormality? (must be empty)","SELECT ?o WHERE { ?o rdf:type chfd:Observation . ?o chfd:causes ?a }",set()),
 ("NEG: any sensor with no deployment home? (must be empty)","SELECT ?s WHERE { ?s rdf:type chfd:Sensor . FILTER NOT EXISTS { ?s chfd:deployedIn ?h } }",set()),
]
res=[];npass=0
for t,q,exp in CQ:
    got=ask(q);ok=(got==exp);npass+=ok
    res.append({"question":t,"sparql":q,"expected":sorted(exp),"actual":sorted(got),"pass":bool(ok)})
json.dump({"total":len(CQ),"passed":npass,"failed":len(CQ)-npass,"questions":res},open(A.out,"w"),indent=2)
print(f"competency: {npass}/{len(CQ)}")
for r in res:
    if not r["pass"]: print("  FAIL:",r["question"],"exp",r["expected"],"got",r["actual"])
