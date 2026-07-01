# LBP convergence characterization (manuscript Appendix G)
Loopy belief propagation (sum-product, binary, pairwise) on synthetic factor graphs
representative of the causal structure (ontology-layered + random ER control), 10/30/60 vars,
damping {0,0.25,0.5,0.75}, 6 inits, convergence at max message change < 1e-5.
Result: moderate-coupling regime converges 100% (all 24 configs), fastest at alpha in [0.25,0.5];
strong coupling oscillates at all damping. Real-stream end-to-end remains future work.
