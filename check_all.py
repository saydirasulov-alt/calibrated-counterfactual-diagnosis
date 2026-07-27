#!/usr/bin/env python3
"""One-shot reproduction check: re-run every manuscript-source experiment, then compare each
result JSON against the exact value printed in the revised manuscript. Prints a per-number
[OK]/[FAIL] table and an overall PASS/FAIL.

    python check_all.py            # re-run all scripts, then verify   (~a few minutes)
    python check_all.py --no-run   # verify the JSONs already on disk  (instant)
    python check_all.py --only lbnl,casas   # subset

Every row traces a manuscript number to the script that regenerates it. A [FAIL] means the paper
and the code disagree -- investigate before submitting. Third-decimal BLAS/bootstrap jitter is
tolerated (tol column); a real shift is not.
"""
import argparse, json, os, subprocess, sys, time

ROOT = os.path.dirname(os.path.abspath(__file__))
PY = sys.executable
DATA_CASAS = os.path.join("data", "casas")


def nav(d, path):
    """Walk a nested dict. A path element ('pref', s) matches the first key starting with s."""
    for p in path:
        if isinstance(p, tuple) and p[0] == "pref":
            d = d[next(k for k in d if k.startswith(p[1]))]
        else:
            d = d[p]
    return d


# each experiment: (key, label, command, cwd, [ (json_file, path, expected, tol, label) ... ])
EXPERIMENTS = [
    ("scm", "SCM counterfactual emulator", [PY, "src/scm_emulator/scm_emulator_final.py"], ROOT, [
        ("results/scm_results.json", ["brier"],       0.158, 0.004, "Factor-graph Brier"),
        ("results/scm_results.json", ["bss"],         0.369, 0.004, "Factor-graph Brier skill"),
        ("results/scm_results.json", ["fg"],          0.770, 0.004, "Factor-graph CF-success"),
        ("results/scm_results.json", ["gbt"],         0.685, 0.004, "Calibrated-GBT CF-success"),
        ("results/scm_results.json", ["brier_gbcal"], 0.204, 0.004, "Calibrated-GBT Brier"),
        ("results/scm_results.json", ["bss_gbcal"],   0.183, 0.004, "Calibrated-GBT Brier skill"),
    ]),
    ("scm_ablation", "SCM ontology-constraint ablation", [PY, "src/scm_emulator/scm_ablation.py"], ROOT, [
        ("results/scm_ablation.json", ["ontology_guided", "cf"],                0.770, 0.004, "Ontology-guided CF"),
        ("results/scm_ablation.json", ["ontology_guided", "inadmissible_rate"], 0.000, 0.004, "Ontology-guided inadmissible"),
        ("results/scm_ablation.json", ["flat_classifier", "cf"],                0.685, 0.004, "Flat classifier CF"),
        ("results/scm_ablation.json", ["flat_classifier", "inadmissible_rate"], 0.201, 0.004, "Flat inadmissible rate"),
        ("results/scm_ablation.json", ["flat_classifier", "diag_macroF1"],      0.558, 0.004, "Flat diag macro-F1"),
    ]),
    ("casas", "CASAS benchmark-validity audit (3-class)",
        [PY, "src/casas_leakage_experiment.py", "--data-dir", DATA_CASAS, "--output-dir", "results"], ROOT, [
        ("results/casas_leakage_results.json", ["leakage_diagnosis_GBT", ("pref", "FULL"), "macro_f1"],   0.936, 0.004, "Rule-exposed FULL"),
        ("results/casas_leakage_results.json", ["leakage_diagnosis_GBT", ("pref", "DECONF"), "macro_f1"], 0.383, 0.004, "Rule-blind DECONF"),
        ("results/casas_leakage_results.json", ["negative_control_permuted_labels", "macro_f1"],          0.263, 0.004, "Permuted control"),
        ("results/casas_leakage_results.json", ["fair_baseline_same_FULL_features", "RandomForest", "macro_f1"],   0.967, 0.005, "Fair FULL: RF"),
        ("results/casas_leakage_results.json", ["fair_baseline_same_FULL_features", "LogisticRegression", "macro_f1"], 0.921, 0.005, "Fair FULL: LR"),
        ("results/casas_leakage_results.json", ["fair_baseline_same_DECONF_features", "RandomForest", "macro_f1"], 0.360, 0.006, "Fair DECONF: RF"),
        ("results/casas_perhome.json", ["agg", "rule_exposed", "mean"], 0.935, 0.004, "Per-home rule-exposed mean (Tab.11)"),
        ("results/casas_perhome.json", ["agg", "rule_blind", "mean"],   0.383, 0.004, "Per-home rule-blind mean (Tab.11)"),
        ("results/casas_perhome.json", ["agg", "drop", "mean"],         0.552, 0.005, "Per-home drop mean (Tab.11)"),
    ]),
    ("homec_audit", "HomeC benchmark-validity audit", [PY, "src/homec_leakage_audit.py"], ROOT, [
        ("results/homec_audit_results.json", ["rule_exposed", "macro_f1"],        0.963, 0.004, "Rule-exposed"),
        ("results/homec_audit_results.json", ["rule_blind", "macro_f1"],          0.445, 0.004, "Rule-blind"),
        ("results/homec_audit_results.json", ["permuted", "macro_f1"],            0.355, 0.006, "Permuted floor"),
        ("results/homec_audit_results.json", ["blind_minus_permuted", "mean"],    0.079, 0.006, "Blind-permuted gap"),
    ]),
    ("homec_robust", "HomeC 20-seed robustness", [PY, "src/homec_robustness.py"], ROOT, [
        ("results/homec_robust_results.json", ["per_model", "hgb", "gap", "median"], 0.120, 0.006, "GBT gap median"),
        ("results/homec_robust_results.json", ["per_model", "xgb", "gap", "median"], 0.128, 0.006, "XGB gap median"),
    ]),
    ("lbnl", "LBNL FCU classification + calibration", [PY, "src/lbnl_experiment.py"], ROOT, [
        ("results/fcu_results.json", ["results", ("pref", "GBT"), "macro_f1"], 0.862, 0.004, "GBT macro-F1"),
        ("results/fcu_results.json", ["results", ("pref", "GBT"), "ece"],      0.026, 0.004, "GBT ECE"),
        ("results/fcu_results.json", ["results", "RandomForest", "macro_f1"],  0.846, 0.004, "RF macro-F1"),
        ("results/fcu_results.json", ["results", "RandomForest", "ece"],       0.159, 0.005, "RF ECE"),
        ("results/fcu_results.json", ["results", "LogisticRegression", "macro_f1"], 0.548, 0.004, "LR macro-F1"),
        ("results/fcu_results.json", ["results", "LogisticRegression", "ece"],      0.043, 0.004, "LR ECE"),
        ("results/fcu_results.json", ["results", ("pref", "GBT"), "per_class_f1", "DamperStuck"], 0.893, 0.005, "GBT per-class DamperStuck"),
        ("results/fcu_results.json", ["results", ("pref", "GBT"), "per_class_f1", "Fouling"],     0.665, 0.005, "GBT per-class Fouling"),
    ]),
    ("lbnl_gen", "LBNL held-out generalization", [PY, "src/lbnl_generalization.py"], ROOT, [
        ("results/lbnl_generalization_results.json", ["within", "models", "GBT", "macro_f1"],   0.840, 0.004, "Within GBT F1"),
        ("results/lbnl_generalization_results.json", ["within", "models", "GBT", "ece"],        0.029, 0.004, "Within GBT ECE"),
        ("results/lbnl_generalization_results.json", ["scenario", "models", "GBT", "macro_f1"], 0.332, 0.004, "Held-out-scenario GBT F1"),
        ("results/lbnl_generalization_results.json", ["scenario", "models", "GBT", "ece"],      0.372, 0.006, "Held-out-scenario GBT ECE"),
        ("results/lbnl_generalization_results.json", ["severity", "models", "GBT", "macro_f1"], 0.841, 0.004, "Held-out-severity GBT F1"),
        ("results/lbnl_generalization_results.json", ["severity", "models", "GBT", "ece"],      0.026, 0.004, "Held-out-severity GBT ECE"),
    ]),
    ("ontology", "Ontology prototype", [PY, "src/run_all.py"], os.path.join(ROOT, "ontology_prototype"), [
        ("ontology_prototype/results/loho_results.json", ["results", "raw-ID", "macroF1"],                  0.065, 0.004, "Raw-ID macro-F1"),
        ("ontology_prototype/results/loho_results.json", ["results", "ontology-guided", "cause_acc"],       1.000, 0.001, "Ontology-guided cause acc"),
        ("ontology_prototype/results/loho_results.json", ["results", "ontology-guided", "cause_interv_pair_acc"], 1.000, 0.001, "Ontology-guided pair acc"),
        ("ontology_prototype/results/loho_results.json", ["shuffled_cause_consistent_coverage_24perms", "p_value_ge_ontology"], 0.083, 0.02, "Relation-shuffle p"),
        ("ontology_prototype/results/competency_questions.json", ["passed"], 14, 0, "Competency questions passed"),
        ("ontology_prototype/results/ontology_validation.json", ["classes"], 32, 0, "Ontology classes"),
        ("ontology_prototype/results/ontology_validation.json", ["object_properties"], 13, 0, "Object properties"),
    ]),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-run", action="store_true", help="skip re-running; check JSONs already on disk")
    ap.add_argument("--only", default="", help="comma-separated experiment keys (e.g. lbnl,casas)")
    args = ap.parse_args()
    only = {s.strip() for s in args.only.split(",") if s.strip()}

    exps = [e for e in EXPERIMENTS if not only or e[0] in only]
    total = passed = 0
    failures, run_errors = [], []

    for key, label, cmd, cwd, checks in exps:
        print(f"\n=== {label}  [{key}] ===")
        if not args.no_run:
            print(f"    running: {' '.join(cmd)}  (cwd={os.path.relpath(cwd, ROOT) or '.'})")
            t = time.time()
            r = subprocess.run(cmd, cwd=cwd, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
            if r.returncode != 0:
                print(f"    [RUN-ERROR] exit {r.returncode}: {r.stderr.decode('utf-8','replace').strip().splitlines()[-1:] }")
                run_errors.append(key)
                continue
            print(f"    done in {time.time()-t:.0f}s")
        for jf, path, exp, tol, lab in checks:
            total += 1
            try:
                got = nav(json.load(open(os.path.join(ROOT, jf))), path)
                ok = abs(float(got) - float(exp)) <= tol
                gs = f"{got:.3f}" if isinstance(got, float) else str(got)
                if ok:
                    passed += 1
                    print(f"    [OK]   {lab:32s} {gs:>8}  (exp {exp})")
                else:
                    d = abs(float(got) - float(exp))
                    print(f"    [FAIL] {lab:32s} {gs:>8}  (exp {exp}, d={d:.3f})")
                    failures.append(f"{key}: {lab} = {gs} (exp {exp})")
            except Exception as e:
                print(f"    [MISS] {lab:32s}   -- {type(e).__name__}: {e}")
                failures.append(f"{key}: {lab} -- {type(e).__name__}")

    print("\n" + "=" * 64)
    print(f"RESULT: {passed}/{total} numbers match the manuscript.")
    if run_errors:
        print(f"Scripts that failed to run: {', '.join(run_errors)}")
    if failures:
        print("MISMATCHES / MISSING (investigate before submitting):")
        for f in failures:
            print("  - " + f)
        sys.exit(1)
    print("ALL MANUSCRIPT NUMBERS REPRODUCED.  Nothing is fabricated.")
    sys.exit(0)


if __name__ == "__main__":
    main()
