#!/usr/bin/env python3
"""Compare a fresh local run against the published result files.

Usage
-----
    # once, before re-running anything:
    #   Windows : Copy-Item -Recurse results results_reference
    #   Linux   : cp -r results results_reference
    python verify_reproduction.py [--tol 0.002]

Walks every JSON file present in both directories, flattens it, and reports
numeric fields whose values differ by more than --tol. Exit code is 0 when
everything matches within tolerance, 1 otherwise.
"""
import argparse
import json
import sys
from pathlib import Path

REF_DIR = Path("results_reference")
NEW_DIR = Path("results")


def flatten(obj, prefix=""):
    """Flatten nested dicts/lists into {dotted.path: value}."""
    out = {}
    if isinstance(obj, dict):
        for k, v in obj.items():
            out.update(flatten(v, f"{prefix}.{k}" if prefix else str(k)))
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            out.update(flatten(v, f"{prefix}[{i}]"))
    else:
        out[prefix] = obj
    return out


def compare_file(name, tol):
    """Return (n_checked, list_of_mismatch_strings) for one JSON file."""
    try:
        ref = flatten(json.loads((REF_DIR / name).read_text()))
        new = flatten(json.loads((NEW_DIR / name).read_text()))
    except json.JSONDecodeError as exc:
        return 0, [f"  ! {name}: could not parse JSON ({exc})"]

    # timings depend on the machine, not on the science
    ignore = ("runtime", "elapsed", "_ms", "seconds", "duration")

    problems, checked = [], 0
    for key, rv in ref.items():
        if any(tok in key.lower() for tok in ignore):
            continue
        if key not in new:
            problems.append(f"  - missing in new run: {key}")
            continue
        nv = new[key]
        if isinstance(rv, bool) or isinstance(nv, bool):
            if rv != nv:
                problems.append(f"  ~ {key}: published={rv} yours={nv}")
            checked += 1
        elif isinstance(rv, (int, float)) and isinstance(nv, (int, float)):
            checked += 1
            delta = abs(float(rv) - float(nv))
            if delta > tol:
                problems.append(
                    f"  ~ {key}: published={rv} yours={nv} (delta={delta:.4f})"
                )
        elif rv != nv:
            problems.append(f"  ~ {key}: published={rv!r} yours={nv!r}")
    return checked, problems


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--tol",
        type=float,
        default=0.002,
        help="absolute tolerance for numeric fields (default 0.002)",
    )
    args = ap.parse_args()

    if not REF_DIR.is_dir():
        sys.exit(
            f"'{REF_DIR}' not found. Snapshot the published results before re-running:\n"
            "  Windows : Copy-Item -Recurse results results_reference\n"
            "  Linux   : cp -r results results_reference"
        )

    names = sorted(p.name for p in REF_DIR.glob("*.json"))
    if not names:
        sys.exit(f"No JSON files in '{REF_DIR}'.")

    total_checked, total_problems, skipped = 0, 0, []
    stale, reproduced_fields, reproduced_files = [], 0, 0

    for name in names:
        if not (NEW_DIR / name).exists():
            skipped.append(name)
            continue
        checked, problems = compare_file(name, args.tol)
        total_checked += checked
        total_problems += len(problems)

        # A file that is not newer than its snapshot was never regenerated:
        # it is still the copied reference, so "matching" proves nothing.
        was_rerun = (NEW_DIR / name).stat().st_mtime > (REF_DIR / name).stat().st_mtime
        if was_rerun:
            reproduced_files += 1
            reproduced_fields += checked
        else:
            stale.append(name)

        if problems:
            status = "DIFF"
        elif was_rerun:
            status = "OK  "
        else:
            status = "COPY"
        print(f"[{status}] {name}  ({checked} numeric fields)")
        for line in problems:
            print(line)

    print("-" * 64)
    if skipped:
        print(f"not present in new run ({len(skipped)}): {', '.join(skipped)}")
    if stale:
        print(f"COPY = not regenerated on this machine ({len(stale)}): {', '.join(stale)}")
        print("      run the matching experiment script to actually reproduce these.")
    print(f"checked {total_checked} numeric fields, {total_problems} outside tol={args.tol}")
    print(
        f"genuinely reproduced here: {reproduced_files} file(s), "
        f"{reproduced_fields} numeric field(s)"
    )

    if total_problems == 0:
        if reproduced_files == 0:
            print("Nothing was regenerated, so this run verifies nothing yet.")
            return 1
        print("Every regenerated value matches the published results.")
        return 0
    print("Some values differ. Small BLAS-level noise is expected; a shifted")
    print("third decimal on a headline metric is not -- check data and seeds.")
    return 1


if __name__ == "__main__":
    sys.exit(main())
