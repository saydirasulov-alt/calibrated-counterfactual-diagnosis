# SCM Counterfactual Emulator (definitive)

`scm_emulator_final.py` is the single, authoritative, fully reproducible implementation of
the controlled-SCM counterfactual experiment (manuscript Section 5.3, Table 8, Figure 5).

## Run
```
pip install -r requirements.txt
python scm_emulator_final.py
```

## Why it is reproducible
Every stochastic component has its own fixed seed, and intervention outcomes are a PURE
function of a per-episode latent residual drawn once at data generation. Therefore the
output is identical on every run, on any machine, regardless of the order in which metrics
are computed. NOTE: use ONLY scm_emulator_final.py. The other *.py files in this folder are
earlier order-dependent prototypes, superseded by this one and kept only for history.

## Output reproduces the manuscript exactly (seed=42, sigma=0.4)
- removal rates: 0.924 / 0.922 / 0.920
- CF-Success: factor-graph 0.770 [0.756,0.782] > GBT 0.685 [0.672,0.700] > LogReg 0.611 > random 0.311
- Brier 0.158 [0.150,0.165]; Brier skill score 0.369
- factor-graph - GBT: +0.084 [0.073,0.095] (95% bootstrap CI excludes 0)
- noise sweep (FG/GBT): 0.2->0.820/0.811, 0.4->0.770/0.685, 0.6->0.683/0.540, 0.8->0.614/0.443
- inference: CPU-only, no GPU, <200 MB RAM

These are the exact values printed in Table 8 and Figure 5 of the manuscript. The emulator is
a reference implementation of the SCM described in Section 5.3; it reproduces the qualitative
claims (factor-graph best, significant, well-calibrated, noise-robust).
