"""Reasoner + SHACL validation of the CHFD ontology -> results/ontology_validation.json.
Uses rdflib + owlrl (pure-Python OWL-RL) + pyshacl. No Java required."""
import argparse, json, os, rdflib
from rdflib.namespace import RDF, RDFS, OWL
import owlrl, pyshacl
CHFD=rdflib.Namespace("https://w3id.org/chfd#")
ap=argparse.ArgumentParser()
ap.add_argument("--ontology",default="ontology/causal_home_ontology.ttl")
ap.add_argument("--shapes",default="ontology/causal_home_shapes.ttl")
ap.add_argument("--out",default="results/ontology_validation.json")
A=ap.parse_args(); os.makedirs(os.path.dirname(A.out) or ".",exist_ok=True)

g=rdflib.Graph(); g.parse(A.ontology,format="turtle")
n_classes=len(set(g.subjects(RDF.type,OWL.Class)))
n_obj=len(set(g.subjects(RDF.type,OWL.ObjectProperty)))
n_ind=len(set(s for s in g.subjects(RDF.type,None) if (s,RDF.type,OWL.Class) not in g and isinstance(s,rdflib.URIRef)))

# OWL-RL closure (materialize inferences)
owlrl.DeductiveClosure(owlrl.OWLRL_Semantics).expand(g)

# consistency: disjointness violations (an individual typed in two owl:disjointWith classes)
disjoint_pairs=[(a,b) for a,b in g.subject_objects(OWL.disjointWith)]
violations=[]
for a,b in disjoint_pairs:
    inter=set(g.subjects(RDF.type,a)) & set(g.subjects(RDF.type,b))
    for x in inter: violations.append(f"{x.split('#')[-1]} is both {a.split('#')[-1]} and {b.split('#')[-1]}")
# unsatisfiable classes (equivalent to owl:Nothing)
unsat=len([c for c in set(g.subjects(OWL.equivalentClass,OWL.Nothing)) if c!=OWL.Nothing])
# property disjointness check: causes vs prevents on same (s,o)
pd=[]
for s,o in g.subject_objects(CHFD.causes):
    if (s,CHFD.prevents,o) in g: pd.append(f"{s.split('#')[-1]}->{o.split('#')[-1]}")
consistent = (len(violations)==0 and unsat==0 and len(pd)==0)

# SHACL validation on the (un-inflated) data graph
data=rdflib.Graph(); data.parse(A.ontology,format="turtle")
conforms,_,shtext=pyshacl.validate(data,shacl_graph=A.shapes,inference="rdfs",abort_on_first=False)
shacl_violations = 0 if conforms else shtext.count("Constraint Violation")

# inferred subclass count (transitive, via reasoning)
inferred_sub=len(set(g.subject_objects(RDFS.subClassOf)))

ver=str(next(g.objects(None,OWL.versionInfo),"unknown"))
out={"ontology": A.ontology, "version":ver,
     "consistent": bool(consistent and conforms),
     "classes": n_classes, "object_properties": n_obj, "individuals": n_ind,
     "unsatisfiable_classes": unsat,
     "disjointness_violations": violations,
     "property_disjointness_violations": pd,
     "inferred_subclass_axioms": inferred_sub,
     "shacl_conforms": bool(conforms), "shacl_violations": shacl_violations}
json.dump(out,open(A.out,"w"),indent=2)
print(json.dumps(out,indent=2))
