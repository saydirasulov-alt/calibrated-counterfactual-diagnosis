# CHFD — Executable Causal Home Fault-Diagnosis Ontology (prototype v0.3.0)

A machine-readable, reasoner-validated ontology that operationally drives diagnosis.
Admissibility and diagnosis are decided by SPARQL queries over the ontology; the engine has
**no hardcoded fault- or intervention-specific rules** (removing the relevant TTL relations
changes or disables the engine's output — verified by tests).

## Run everything (one command)
```
pip install -r requirements.txt
python src/run_all.py
python tests/test_ontology.py
```

## What the ontology drives
- **Cross-home normalization + raw event ingestion.** `events_to_evidence(home, raw_events)` maps raw
  `(sensor-id, value)` events to ontology evidence using per-home mapping tables
  (`mappings/hh101|hh102|hh103.csv`) and `configs/event_evidence.csv`. The SAME raw events in three
  homes with DIFFERENT raw IDs (M001 / M014 / PIR_K) yield the **identical** diagnosis (tested).
- **Diagnosis.** active evidence -> abnormality via `indicates`/`enables` (the abnormality is inferred,
  not given).
- **Cause-specific ranking.** causes ranked by `supportsCause` evidence specific to each cause
  (WindowOpen -> OpenWindowCause; CoolingActive -> ExcessiveCoolingDemand).
- **Admissible intervention.** admissible iff `targetsCause` actually `causes` the abnormality AND all
  `requiresEvidence` are active — both encoded in the TTL.
- **Abstention** on low confidence / ambiguous abnormality / no cause / no admissible intervention.

## Canonical results -> see RESULTS.md (auto-generated)
`python src/run_all.py` (~14 s) writes `RESULTS.md`, `tables/loho_results.tex`, and `results/*.json`
from a SINGLE fault bank. **README intentionally does not hardcode the numbers** so they can never drift;
read the current values in `RESULTS.md` after running the pipeline. Qualitative findings (stable):

- Ontology v0.3.0 is consistent under OWL-RL + SHACL (0 violations); competency questions all pass.
- **Leave-one-home-out (5 heterogeneous homes, unseen raw IDs, controlled fault injection):** macro-F1 is
  scored on OBSERVABLE episodes only; unobservable (missing-instrumentation) and ambiguous episodes are
  scored by a separate abstention accuracy.
  - raw identifiers do not transfer across homes (macro-F1 near chance);
  - strong ML classifiers on the SAME semantic features (logistic / random-forest / GBT) match the
    ontology on abnormality classification — the ontology's value is NOT classification accuracy;
  - the ontology is the ONLY method with cause inference and **cause-intervention pair accuracy = 1.00
    (all ML/relation-free baselines = 0.00)** — its distinctive contribution;
  - relation-shuffle control: cause-consistent intervention coverage over all 4!=24 permutations with a
    permutation p-value for matching the ontology (reported in RESULTS.md);
  - ontology-guided reaching high scores on this benchmark is a **constraint-satisfaction** result on
    controlled scenarios the ontology was built to encode — NOT real-world generalization.

## Brick/SAREF/SOSA alignment
8 `rdfs:subClassOf` axioms (`chfd:Sensor ⊑ sosa:Sensor`, `chfd:Room/Home ⊑ brick:Location`,
`chfd:Device ⊑ saref:Device`, …) — an alignment, not an `owl:imports` of the full external ontologies.

## Defensible manuscript claim
> We implement an executable machine-readable ontology prototype that performs cross-home identifier
> normalization, infers candidate abnormalities and causes from semantic evidence, and constrains
> recommended interventions through ontology-encoded admissibility relations. It is validated with
> OWL-RL reasoning, SHACL constraints, SPARQL competency questions, controlled diagnostic scenarios,
> and ontology-removal (relation-shuffling) tests.

## NOT claimed (honest scope / future work)
Real-world accuracy gains, robust cross-home generalization on REAL (non-injected) streams, causal correctness
guarantees, deployment readiness; large CASAS-derived scenario bank, two-annotator mapping kappa,
adversarial/robustness degradation curves, real interventional-effect validation.
