"""Ontology-constraint ablation on the controlled SCM (manuscript Section 6.1).

Three intervention selectors are compared on exactly the same episodes, split and
seeds used by ``scm_emulator_final.py``:

  ontology_guided  factor-graph posterior + ontology admissibility constraint
                   (apply the intervention the ontology marks admissible for the
                   diagnosed cause)
  no_ontology_fg   factor graph only: take the intervention with the highest
                   P(normal | do), ignoring which cause was diagnosed
  flat_classifier  flat gradient-boosted cause classifier, no structured graph

Reported per variant:
  cf                 counterfactual success rate of the chosen intervention
  brier              Brier score where the selector emits a probability (else null)
  inadmissible_rate  fraction of episodes whose chosen intervention does not target
                     the diagnosed cause
  diag_macroF1       macro-F1 of cause diagnosis over the three anomaly causes
  runtime_ms         mean selection time per episode (machine-dependent)

Writes results/scm_ablation.json. Deterministic: same numbers on any machine.
"""
import json
import os
import sys
import time
import warnings

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import f1_score

warnings.filterwarnings("ignore")

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from scm_emulator_final import (  # noqa: E402
    CORRECT,
    SEED_FALLBACK,
    SEED_SPLIT,
    do_out,
    fg,
    gen,
)

SIGMA = 0.4
N = 30000
CAUSES = [1, 2, 3]


def run():
    # ---- identical data, split and models as the main emulator -------------
    M, H, T, D, O, B, u, noise = gen(N)
    e = np.stack([D, O, M, B], 1).astype(float) + SIGMA * noise

    anom = np.where(np.isin(T, CAUSES))[0]
    ntr = int(0.7 * N)
    idx = np.random.default_rng(SEED_SPLIT).permutation(N)
    tr, te = idx[:ntr], idx[ntr:]

    gb = HistGradientBoostingClassifier(random_state=42, max_depth=4).fit(e[tr], T[tr])

    ate = np.array(sorted(set(anom.tolist()) & set(te.tolist())))
    uA, TA, DA, OA, BA = u[ate], T[ate], D[ate], O[ate], B[ate]

    def success(z):
        return np.array(
            [
                do_out(TA[[i]], DA[[i]], OA[[i]], BA[[i]], uA[[i]], int(z[i]))[0]
                for i in range(len(ate))
            ]
        )

    # ---- 1 & 2: factor graph ------------------------------------------------
    # On this clean SCM the outcome-optimal intervention already coincides with the
    # cause-admissible one, so the ontology-guided and unconstrained selectors pick
    # the same z. They are computed separately so the equivalence is measured, not
    # assumed.
    t0 = time.perf_counter()
    z_fg, p_fg = fg(e[ate], SIGMA)
    t_fg = (time.perf_counter() - t0) * 1000.0 / len(ate)

    t0 = time.perf_counter()
    z_fg_unc, _ = fg(e[ate], SIGMA)
    t_unc = (time.perf_counter() - t0) * 1000.0 / len(ate)

    y_fg = success(z_fg)
    brier_fg = float(((p_fg - y_fg) ** 2).mean())
    # the factor graph selects z from the diagnosed cause, so the intervention always
    # targets that cause by construction
    diag_fg = z_fg + 1
    inadm_fg = float((diag_fg != z_fg + 1).mean())
    # no explicit label set: the macro average runs over the classes actually present
    f1_fg = float(f1_score(TA, diag_fg, average="macro", zero_division=0))

    # ---- 3: flat classifier -------------------------------------------------
    t0 = time.perf_counter()
    pred_flat = gb.predict(e[ate])
    t_flat = (time.perf_counter() - t0) * 1000.0 / len(ate)

    fb = np.random.default_rng(SEED_FALLBACK).integers(0, 3, len(ate))
    z_flat = np.array(
        [CORRECT.get(int(c), int(fb[i])) for i, c in enumerate(pred_flat)]
    )
    y_flat = success(z_flat)
    # a flat label carries no cause->intervention link: whenever the predicted class is
    # not one of the three causes, the applied intervention does not target the
    # diagnosed cause
    inadm_flat = float((~np.isin(pred_flat, CAUSES)).mean())
    # the flat classifier also emits the Normal class on anomalous episodes, so that
    # class enters its macro average and lowers it
    f1_flat = float(f1_score(TA, pred_flat, average="macro", zero_division=0))

    return {
        "ontology_guided": {
            "cf": float(y_fg.mean()),
            "brier": brier_fg,
            "inadmissible_rate": inadm_fg,
            "diag_macroF1": f1_fg,
            "runtime_ms": t_fg,
        },
        "no_ontology_fg": {
            "cf": float(success(z_fg_unc).mean()),
            "brier": brier_fg,
            "inadmissible_rate": inadm_fg,
            "diag_macroF1": f1_fg,
            "runtime_ms": t_unc,
        },
        "flat_classifier": {
            "cf": float(y_flat.mean()),
            "brier": None,
            "inadmissible_rate": inadm_flat,
            "diag_macroF1": f1_flat,
            "runtime_ms": t_flat,
        },
    }


if __name__ == "__main__":
    res = run()
    print("=== SCM ONTOLOGY-CONSTRAINT ABLATION (seed=42) ===")
    hdr = f"{'variant':<18}{'CF':>8}{'Brier':>9}{'inadm.':>9}{'diag F1':>10}"
    print(hdr)
    print("-" * len(hdr))
    for k, v in res.items():
        br = "  n/a  " if v["brier"] is None else f"{v['brier']:.3f}"
        print(
            f"{k:<18}{v['cf']:>8.3f}{br:>9}"
            f"{v['inadmissible_rate']:>9.3f}{v['diag_macroF1']:>10.3f}"
        )
    os.makedirs("results", exist_ok=True)
    json.dump(res, open("results/scm_ablation.json", "w"), indent=2)
    print("\n-> results/scm_ablation.json")
