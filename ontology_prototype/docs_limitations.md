# Limitations (CHFD v0.2.0)
- Worked single-deployment ontology (hh101) with the four study abnormalities; illustrative, not exhaustive.
- Validation is OWL-RL (owlrl) + SHACL, NOT a full OWL-DL consistency proof.
- Scenario bank is 29 controlled cases with an independent gold; real CASAS-derived scenarios and
  two-annotator kappa are future work.
- Ontology-guided ablation invalid-rate of 0.0 follows from admissibility being defined as
  cause-targeting; the reported, non-circular evidence is the naive baseline (65.8%) and the
  candidate-space reduction (4.0 -> 1.11).
- Cross-home mappings cover 3 homes (engine loads the CSVs); broader coverage/quality metrics are future work.
