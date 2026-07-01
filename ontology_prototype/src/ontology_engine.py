"""Ontology-driven engine v0.2: admissibility and diagnosis come from the ontology, not Python.
Pipeline: cross-home mapping -> active evidence -> abnormality (indicates/enables) -> cause -> admissible intervention."""
import csv, glob, os, rdflib, networkx as nx
P=("PREFIX chfd: <https://w3id.org/chfd#>\nPREFIX rdf: <http://www.w3.org/1999/02/22-rdf-syntax-ns#>\n")
def _l(u): return str(u).split('#')[-1]

class OntologyEngine:
    def __init__(self, ttl, mappings_dir=None):
        self.g=rdflib.Graph(); self.g.parse(ttl,format="turtle")
        self.maps={}            # (home,raw_id) -> dict
        self.evmap={}           # (key,value) -> ontology evidence individual
        # --- cache ALL relation triples once (no per-episode SPARQL) ---
        import collections as _c
        self.R=_c.defaultdict(list)
        for rel in ["indicates","enables","requiresContext","causes","prevents","targetsCause","requiresEvidence","supportsCause","hasRecommendedIntervention"]:
            for srow in self.q(f"SELECT ?s ?o WHERE {{ ?s chfd:{rel} ?o }}"):
                self.R[rel].append((srow[0],srow[1]))
        self._by={rel:_c.defaultdict(list) for rel in self.R}
        self._inv={rel:_c.defaultdict(list) for rel in self.R}
        for rel,pairs in self.R.items():
            for s_,o_ in pairs:
                self._by[rel][s_].append(o_); self._inv[rel][o_].append(s_)
        if mappings_dir:
            for fp in sorted(glob.glob(os.path.join(mappings_dir,"*.csv"))):
                for row in csv.DictReader(open(fp)):
                    self.maps[(row["home_id"],row["raw_sensor_id"])]=row
    def load_event_map(self, csv_path):
        import csv as _c
        for r in _c.DictReader(open(csv_path)): self.evmap[(r["key"],r["value"])]=r["evidence"]
        return self

    def events_to_evidence(self, home, raw_events):
        """raw_events: list of (raw_id_or_entity, value) -> list of ontology evidence individuals."""
        ev=[]
        for ent,val in raw_events:
            m=self.maps.get((home,ent))
            key=m["observed_property"] if m else ent      # sensor -> its property; else direct entity
            e=self.evmap.get((key,val))
            if e: ev.append(e)
        return ev

    def q(self,sparql): return [tuple(_l(x) for x in row) for row in self.g.query(P+sparql)]

    # (1) cross-home semantic normalization: raw (home,id) -> ontology semantic type, via mapping table
    def normalize_sensor(self, home, raw_id):
        m=self.maps.get((home,raw_id))
        if not m: return None
        return {"home":home,"raw_id":raw_id,"sensor_type":m["sensor_type"],
                "room":m["room"],"observed_property":m["observed_property"],
                "confidence":float(m["confidence"])}

    # (2) DIAGNOSIS: active evidence -> ranked abnormalities (ontology indicates/enables)
    def diagnose(self, active_evidence):
        ae=set(active_evidence); scores={}
        for e,a in self.R["indicates"]:
            if e in ae: scores[a]=scores.get(a,0)+2.0
        for e,a in self.R["enables"]:
            if e in ae: scores[a]=scores.get(a,0)+1.0
        out={a:sc for a,sc in scores.items() if all(r in ae for r in self._by["requiresContext"].get(a,[]))}
        return sorted(out.items(), key=lambda kv:-kv[1])

    # (3) candidate causes for an abnormality (from ontology)
    def candidate_causes(self, abnormality):
        return list(self._inv["causes"].get(abnormality,[]))

    def rank_causes(self, abnormality, active_evidence):
        causes=self.candidate_causes(abnormality); ranked={}
        ae=set(active_evidence)
        for c in causes:
            ranked[c]=sum(1 for e in self._inv["supportsCause"].get(c,[]) if e in ae)
        # keep only causes with positive support if any has support; else all (base selectable)
        if any(v>0 for v in ranked.values()):
            ranked={c:v for c,v in ranked.items() if v>0}
        return sorted(ranked.items(), key=lambda kv:-kv[1])

    # (4) ADMISSIBLE interventions -- PURELY ontology-driven (no hardcoded fault/intervention names)
    def admissible_interventions(self, abnormality, active_evidence):
        ae=set(active_evidence); causes_set=set(self._inv["causes"].get(abnormality,[])); adm=[]
        for i in self._inv["prevents"].get(abnormality,[]):
            tcs=[c for c in self._by["targetsCause"].get(i,[]) if c in causes_set]
            if not tcs: continue
            req=self._by["requiresEvidence"].get(i,[])
            if not all(r in ae for r in req): continue
            adm.append({"intervention":i,"targets_cause":tcs[0],"requires":req})
        return adm

    def build_graph(self, abnormality):
        G=nx.DiGraph(); G.add_node(abnormality,kind="abnormality")
        for pred in ("causes","enables","indicates","prevents"):
            for (s,) in self.q(f"SELECT ?s WHERE {{ ?s chfd:{pred} chfd:{abnormality} }}"):
                G.add_node(s,kind=pred); G.add_edge(s,abnormality,rel=pred)
        return G

    # (5) END-TO-END ontology-guided decision from raw evidence, with abstention + margin
    def decide(self, active_evidence, mapping_confidence=1.0, margin_thresh=0.5):
        if mapping_confidence<0.5:
            return {"decision":"abstain","reason":"low mapping confidence","mapping_confidence":mapping_confidence}
        ab=self.diagnose(active_evidence)
        if not ab:
            return {"decision":"abstain","reason":"no abnormality indicated by evidence"}
        if len(ab)>1 and (ab[0][1]-ab[1][1])<margin_thresh:
            return {"decision":"abstain","reason":"ambiguous abnormality (low margin)","top":ab[:2]}
        abn=ab[0][0]
        causes=self.rank_causes(abn,active_evidence)
        if not causes:
            return {"decision":"abstain","reason":"no candidate cause in ontology","abnormality":abn}
        if len(causes)>1 and causes[0][1]==causes[1][1]:
            return {"decision":"abstain","reason":"cause tie (undetermined)","abnormality":abn,"tied_causes":[c for c,_ in causes if causes[0][1]==_]}
        sel_cause=causes[0][0]
        adm=self.admissible_interventions(abn,active_evidence)
        matching=[a for a in adm if a["targets_cause"]==sel_cause]   # #6: intervention must target the SELECTED cause
        if not matching:
            return {"decision":"abstain","reason":"no admissible intervention for selected cause","abnormality":abn,"cause":sel_cause}
        return {"decision":"act","abnormality":abn,"cause":sel_cause,
                "intervention":matching[0]["intervention"],"targets_cause":matching[0]["targets_cause"],
                "n_admissible":len(matching),"mapping_confidence":mapping_confidence}
