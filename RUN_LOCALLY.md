# Reproduce everything locally (Windows / PowerShell)

End-to-end guide for the **revised** manuscript: reproduce every experiment, regenerate
Figure 1, verify the numbers, and (optionally) compile the PDF. Numbers below are the values
that appear in the revised manuscript.

All commands run from the repository root:

```powershell
cd D:\projectlar\calibrated-counterfactual-diagnosis\3_CODE_REPO\calibrated-counterfactual-diagnosis
conda activate ccd
```

---

## 0. One-time setup (already done, listed for completeness)

```powershell
conda create -n ccd python=3.10 -y
conda activate ccd
pip install -r environment-lock.txt
```

Data expected on disk (you already have these):

| Dataset | Location | Notes |
|---|---|---|
| CASAS hh101–hh110 | `data\casas\hh1*.csv` | 10 files |
| HomeC | `HomeC.csv` (repo root) | UMass Smart\* |
| LBNL FCU | `data\lbnl\*.csv.gz` | 15 gzip files (pandas reads them directly) |

Snapshot the published results once, so you can compare after re-running:

```powershell
Copy-Item -Recurse results results_reference
```

---

## 1. Experiments that need no raw data

```powershell
python -u src\scm_emulator\scm_emulator_final.py
python -u src\scm_emulator\scm_ablation.py
python -u ontology_prototype\src\run_all.py
```

Expected (revised manuscript):

| Result | Value |
|---|---|
| SCM factor-graph Brier / skill | **0.158 / 0.369** |
| SCM calibrated-GBT baseline Brier / skill | **0.204 / 0.183** |
| SCM ablation: ontology-guided CF / Brier / inadm / diagF1 | **0.770 / 0.158 / 0.000 / 0.831** |
| SCM ablation: flat classifier CF / inadm / diagF1 | **0.685 / 0.201 / 0.558** |
| Ontology: cause / pair accuracy (ontology-guided) | **1.0 / 1.0** (flat baselines: not produced) |
| Ontology: competency questions | **14/14** |

> Note: in the revised manuscript the flat-classifier inadmissible rate is **0.201** (`n/p` in the
> cause/pair columns of Table 22), not the old hand-entered 0.156.

---

## 2. CASAS benchmark-validity audit (now 3-class primary)

```powershell
python -u src\casas_leakage_experiment.py --data-dir data\casas --output-dir results
python -u src\model_run.py
python -u src\model_rest.py full
```

Expected console (primary 3-class / 4-class sensitivity):

```
FULL             macroF1(3)=0.936  macroF1(4)=0.702
DECONF           macroF1(3)=0.383  macroF1(4)=0.287
minus_interval   macroF1(3)=0.598  macroF1(4)=0.448
minus_span       macroF1(3)=0.703  macroF1(4)=0.527
permuted         macroF1(3)=0.263  macroF1(4)=0.197
fair FULL:   GBT 0.936 / RF 0.967 / LR 0.921   (3-class)
fair DECONF: GBT 0.383 / RF 0.36  / LR 0.383   (3-class)
```

These are the numbers in Tables 10–12 of the revised paper (per-home values in Table 11).

---

## 3. HomeC audit (real appliance data)

```powershell
python -u src\homec_leakage_audit.py
python -u src\homec_robustness.py
```

Expected: rule-exposed **0.963** → rule-blind **0.445**, permuted floor **0.355**; seed-median
gap **0.120 / 0.128** (GBT/XGB), bootstrap CI **[-0.078, 0.199]**; arbitrary-proxy control
**0.980 → 0.553**.

---

## 4. LBNL FCU: classification + the new generalization study

```powershell
python -u src\lbnl_experiment.py
python -u src\lbnl_generalization.py
```

Expected `lbnl_experiment.py` (30-min block-mean, `n_test=78,840`): GBT **0.862**/ECE **0.026**,
RF **0.846**/**0.159**, LR **0.548**/**0.043**; scenario-day block-bootstrap CIs printed
(GBT ECE [0.019,0.032], RF ECE [0.148,0.170]).

Expected `lbnl_generalization.py` (the new held-out study, Table 20):

```
within     GBT: macroF1=0.840  ECE=0.029   |  RF: ECE=0.152
scenario   GBT: macroF1=0.332  ECE=0.372   |  RF: ECE=0.142
severity   GBT: macroF1=0.841  ECE=0.026   |  RF: ECE=0.117
```

The held-out-scenario collapse (ECE 0.029 → 0.372) is the honest negative result now in the
abstract and Section 5.6.

---

## 5. Figure 1 (now native TikZ, inline in manuscript.tex)

Figure 1 is now inline TikZ (no external file). `make_fig1.py` is retained only for the legacy raster version; the manuscript needs no `figure1_architecture.pdf`.

### (legacy) regenerate the raster version

```powershell
cd src
python make_fig1.py
Move-Item -Force figure1_architecture.pdf ..\..\..\2_FIGURES\figure1_architecture.pdf
cd ..
```

(`make_fig1.py` writes `figure1_architecture.pdf` in the current folder; move it into `2_FIGURES`.)

---

## 6. Verify everything against the manuscript — one command

```powershell
python check_all.py          # re-runs every source experiment, then checks each number vs the paper
python check_all.py --no-run # instant: just check the JSONs already on disk
python check_all.py --only lbnl,casas   # a subset
```

This runs all eight manuscript-source scripts and compares **47 headline + secondary numbers** against the exact
values in the revised manuscript, printing `[OK]`/`[FAIL]` per number and an overall
`47/47 ... Nothing is fabricated.` A `[FAIL]` means the paper and the code disagree — investigate
before submitting. Third-decimal bootstrap/BLAS jitter is tolerated; a real shift is not.

(The older `python verify_reproduction.py` compares `results/` against a snapshot in
`results_reference/`; `check_all.py` supersedes it by checking against the paper directly.)

---

## 7. Compile the manuscript (optional — you need a LaTeX engine)

You do **not** need this to submit: MDPI's system compiles the LaTeX you upload. Compile locally
only if you want to see the PDF yourself.

1. Install **MiKTeX** (Windows): https://miktex.org/download → run the installer → let it
   install missing packages on first use.
2. Then:

```powershell
cd D:\projectlar\calibrated-counterfactual-diagnosis\1_SUBMISSION
pdflatex -interaction=nonstopmode manuscript.tex
pdflatex -interaction=nonstopmode manuscript.tex
pdflatex -interaction=nonstopmode manuscript.tex
```

Run pdflatex three times so cross-references and the bibliography resolve. Expected: **38 pages,
0 errors**. The figures in `1_SUBMISSION\figures\` and the `Definitions\` folder must be present
(they are in the repo / submission zip).

---

## 8. Script roles — what feeds the manuscript vs. what is auxiliary

The repo ships more scripts than the manuscript cites. Some are exploratory or variant
configurations kept for transparency. **A number that appears in a script but not in the
manuscript is not a discrepancy** — use this map. Manuscript numbers come only from the
"manuscript source" scripts.

| Script | Role | Output |
|---|---|---|
| `src\casas_leakage_experiment.py` | **Manuscript source** — Tables 10–12 (3-class primary + 4-class sensitivity) | `casas_leakage_results.json` |
| `src\homec_leakage_audit.py`, `src\homec_robustness.py` | **Manuscript source** — Table 15/§5.5 (rule-exposed 0.963 → rule-blind 0.445, permuted 0.355) | `homec_audit_results.json`, `homec_robust_results.json` |
| `src\lbnl_experiment.py`, `src\lbnl_generalization.py` | **Manuscript source** — Tables 18, 20 | `fcu_results.json`, `lbnl_generalization_results.json` |
| `src\scm_emulator\scm_emulator_final.py`, `scm_ablation.py` | **Manuscript source** — Table 13, §6.1 | `scm_results.json`, `scm_ablation.json` |
| `ontology_prototype\src\run_all.py` | **Manuscript source** — Table 22 | ontology results |
| `src\homec_leakage.py` | **Auxiliary variant** — the rule-blind score **0.656** discussed in §5.5: excludes all four threshold features but over a wider appliance set (adds barn + dishwasher, drops house-power variance). Reproducible; **not** a manuscript headline. | `homec_leakage_controlled.json` |
| `src\homec_baselines.py` | **Auxiliary** — baseline sweep on the 0.656 (wider) feature set; confirms a tuned baseline ≈ the fused method on that set. Not cited numerically. | `homec_baseline_comparison.json` |
| `src\homec_experiment.py` | **Auxiliary / exploratory** — leakage-**permitting** full-feature run (macro-F1 **0.991**); this is the rule-exposed extreme, superseded by the audit's 0.963. Not cited. | `homec_results.json` |
| `src\model_run.py`, `src\model_rest.py` | **Auxiliary** — 4-class CASAS partial (`casas_partial.json`). The manuscript's fair-baseline block comes from `casas_leakage_experiment.py` section C (3-class), **not** these. | `casas_partial.json` |

Why `homec_leakage.py` gives 0.656 while the audit gives 0.445: both exclude the four
threshold-defining features, but `homec_leakage.py` admits two extra appliance channels (barn,
dishwasher) that the audit's feature list omits, and drops house-power variance. The rule-blind
score is thus feature-set dependent (0.445–0.656); both sit far below the rule-exposed 0.963.
§5.5 now states this explicitly, so the manuscript and repo agree.

---

## Troubleshooting

- **`pdflatex` not recognized** — MiKTeX is not installed or not on PATH; reopen PowerShell after
  installing.
- **CASAS numbers differ** — confirm you pulled the updated `src\casas_leakage_experiment.py`
  (it now prints `macroF1(3)` and `macroF1(4)`).
- **LBNL script can't find data** — it reads `data\lbnl\*.csv` or `*.csv.gz`; the gzip files are
  read directly, no need to unzip.
- **Figure 1 still shows the old title** — you are viewing the old PDF; re-run `make_fig1.py` and
  move the output into `2_FIGURES`.
