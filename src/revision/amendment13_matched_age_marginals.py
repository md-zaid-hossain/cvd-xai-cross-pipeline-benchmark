#!/usr/bin/env python3
"""Protocol Amendment 13 (POST HOC, pushed alone in 71407e1): matched-age development-cohort marginals.

Amendment 10 restricts both NHANES cohorts to ages 40-65 inclusive; the development cohort carries no age filter
(`build_cohort` excludes only BMI outside [10, 60] and SBP - DBP <= 0, leaving 68,534 records aged 30 to 65). Every
development figure in Table S15 and Section 4.7 is therefore computed over all ages against NHANES figures computed
over 40-65. This script recomputes those marginals, and the outcome prevalence, on the development cohort restricted
to ages 40-65, and reports them beside the originals and the NHANES primary (2013-2016) figures.

Descriptive only: no model is refitted, no record is scored, and no AUC, calibration or Brier value is computed.

Statistics, as in revision-results/nhanes/feature_marginals.csv: n, mean, SD (ddof=1), 25th percentile, median, 75th
percentile; and the share at each observed level for Gender, Cholesterol, Glucose, Smoking, Alcohol and Active, in the
protocol Section 1.1 feature order. The original development figures are recomputed here and checked against the
deposited file before anything else is reported.

Gap = development value minus NHANES primary value, on the mean for continuous features and on each category share
for categorical features. Change in gap = |matched-age gap| - |original gap| (negative = the gap narrowed).

Materiality, fixed by the amendment before the run: a marginal moved materially if the matched-age value differs from
the original by more than 1 percentage point for a category share, or by more than 0.1 development-cohort standard
deviations for a continuous feature.

Run from the repository root:
    python src/revision/amendment13_matched_age_marginals.py --data-file <stage-1 CSV>
Writes: revision-results/nhanes/matched_age_marginals.csv
        revision-results/nhanes/amendment13_summary.json
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import sys

sys.dont_write_bytecode = True

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "revision-results" / "nhanes"
DEPOSITED = OUT / "feature_marginals.csv"
FEAT_NAMES = ["Gender", "Age", "BMI", "SBP", "DBP", "Cholesterol", "Glucose", "Smoking", "Alcohol", "Active",
              "PP", "MAP", "RiskCount"]
CATEGORICAL = ("Gender", "Cholesterol", "Glucose", "Smoking", "Alcohol", "Active")
DERIVED = ("PP", "MAP", "RiskCount")          # reported, never counted separately (amendment clause (iii))
AGE_LO, AGE_HI = 40, 65
PP_TOL = 0.01                                  # 1 percentage point, category shares
SD_TOL = 0.1                                   # 0.1 development-cohort SD, continuous features
DEV_LABEL = "primary cohort (68,534)"
TOL_DEPOSITED = 5e-9                           # agreement required against the deposited original figures


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod); return mod


def marginals(X: np.ndarray, label: str, levels: dict) -> list[dict]:
    rows = []
    for j, f in enumerate(FEAT_NAMES):
        v = X[:, j].astype(float)
        row = {"cohort": label, "feature": f, "n": len(v), "mean": float(v.mean()), "sd": float(v.std(ddof=1)),
               "p25": float(np.percentile(v, 25)), "median": float(np.median(v)), "p75": float(np.percentile(v, 75))}
        if f in CATEGORICAL:
            row.update({f"share_{int(k)}": float((v == k).mean()) for k in levels[f]})
        rows.append(row)
    return rows


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data-file", type=Path, required=True)
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    s3 = _load("s3", ROOT / "src" / "revision" / "section3_retraining_fidelity.py")

    X, y = s3.build_cohort(a.data_file)
    if len(X) != 68534:
        raise SystemExit(f"development cohort has {len(X)} rows, expected 68,534")
    levels = {f: np.unique(X[:, FEAT_NAMES.index(f)].astype(float)) for f in CATEGORICAL}

    age = X[:, FEAT_NAMES.index("Age")].astype(float)
    keep = (age >= AGE_LO) & (age <= AGE_HI)
    Xm, ym = X[keep], y[keep]
    dropped = int((~keep).sum())
    print(f"development cohort {len(X):,} (ages {age.min():.0f}-{age.max():.0f}) -> "
          f"{len(Xm):,} at {AGE_LO}-{AGE_HI} inclusive; {dropped:,} dropped ({dropped / len(X):.4%}), "
          f"all below {AGE_LO}: {bool((age[~keep] < AGE_LO).all())}")

    orig = pd.DataFrame(marginals(X, DEV_LABEL, levels)).set_index("feature")
    matched = pd.DataFrame(marginals(Xm, f"development cohort, ages {AGE_LO}-{AGE_HI} (n = {len(Xm):,})",
                                     levels)).set_index("feature")

    # the recomputed originals must reproduce the deposited file before anything is reported
    dep = pd.read_csv(DEPOSITED)
    dev_dep = dep[dep["cohort"] == DEV_LABEL].set_index("feature")
    nh_dep = dep[dep["cohort"] == "NHANES primary"].set_index("feature")
    cols = [c for c in dev_dep.columns if c != "cohort"]
    worst = 0.0
    for f in FEAT_NAMES:
        for c in cols:
            d, o = dev_dep.at[f, c], orig.at[f, c] if c in orig.columns else np.nan
            if pd.isna(d) and pd.isna(o):
                continue
            if pd.isna(d) or pd.isna(o):
                raise SystemExit(f"deposited/recomputed mismatch (one missing) at {f}.{c}")
            worst = max(worst, abs(float(d) - float(o)))
    if worst > TOL_DEPOSITED:
        raise SystemExit(f"recomputed original marginals differ from the deposited file by {worst:.3g}")
    print(f"original development marginals reproduce {DEPOSITED.name}: max |difference| {worst:.3g}")

    # ---------------- comparison, one line per reported quantity
    rows = []
    for f in FEAT_NAMES:
        quantities = [("mean", "mean")] if f not in CATEGORICAL else \
            [(c, c) for c in orig.columns if c.startswith("share_") and not pd.isna(orig.at[f, c])]
        sd_dev = float(orig.at[f, "sd"])
        for q, _ in quantities:
            o, m, nh = float(orig.at[f, q]), float(matched.at[f, q]), float(nh_dep.at[f, q])
            move = m - o
            tol = PP_TOL if q.startswith("share_") else SD_TOL * sd_dev
            rows.append({
                "feature": f, "quantity": q, "derived": f in DERIVED,
                "development_original": o, "development_matched_age": m, "nhanes_primary": nh,
                "development_shift": move, "materiality_threshold": tol, "moved_materially": bool(abs(move) > tol),
                "gap_original": o - nh, "gap_matched_age": m - nh,
                "gap_change_abs": abs(m - nh) - abs(o - nh)})
    comp = pd.DataFrame(rows)

    # ---------------- outcome prevalence
    prev = {"original": {"numerator": int(y.sum()), "denominator": int(len(y)), "proportion": float(y.mean())},
            f"ages_{AGE_LO}_{AGE_HI}": {"numerator": int(ym.sum()), "denominator": int(len(ym)),
                                        "proportion": float(ym.mean())}}
    prev["shift"] = prev[f"ages_{AGE_LO}_{AGE_HI}"]["proportion"] - prev["original"]["proportion"]

    out_csv = pd.concat([orig.reset_index().assign(cohort=DEV_LABEL),
                         matched.reset_index(),
                         nh_dep.reset_index().assign(cohort="NHANES primary")], ignore_index=True)
    out_csv.to_csv(OUT / "matched_age_marginals.csv", index=False, lineterminator="\n")
    comp.to_csv(OUT / "matched_age_comparison.csv", index=False, lineterminator="\n")

    material = comp[comp["moved_materially"]]
    summary = {
        "protocol_section": "Amendment 13 (POST HOC)",
        "amendment_commit": "71407e1",
        "status": "post hoc: the age restriction was chosen after the original comparison was seen",
        "development_cohort": {"n_original": int(len(X)), "n_matched_age": int(len(Xm)), "n_dropped": dropped,
                               "share_dropped": dropped / len(X), "age_min": float(age.min()), "age_max": float(age.max()),
                               "all_dropped_below_40": bool((age[~keep] < AGE_LO).all())},
        "deposited_reproduction_max_abs_diff": worst,
        "materiality": {"category_share_pp": PP_TOL, "continuous_sd_multiple": SD_TOL},
        "n_quantities_compared": int(len(comp)),
        "n_moved_materially": int(len(material)),
        "moved_materially": material[["feature", "quantity", "development_shift", "materiality_threshold"]]
            .to_dict("records"),
        "largest_development_shift": comp.loc[comp["development_shift"].abs().idxmax(),
                                              ["feature", "quantity", "development_shift"]].to_dict(),
        "max_abs_gap_change": float(comp["gap_change_abs"].abs().max()),
        "outcome_prevalence": prev,
        "derived_excluded_from_counts": list(DERIVED),
        "outputs_beyond_run_specification": {
            "files": ["revision-results/nhanes/matched_age_comparison.csv"],
            "note": "The Amendment 13 run specification names matched_age_marginals.csv and "
                    "amendment13_summary.json only. The per-quantity comparison table is written as a third file "
                    "for convenience; it contains no quantity not already derivable from the other two, and no "
                    "analysis choice differs from the amendment."},
        "survey_weights": "not applied; see Amendment 13 (iv). No NHANES figure in this paper is a population estimate.",
        "notes": ["Descriptive only: no model refitted or scored; the Section 4.7 performance figures are untouched.",
                  "Gap = development minus NHANES primary (2013-2016); gap_change_abs < 0 means the gap narrowed."]}
    with open(OUT / "amendment13_summary.json", "w", encoding="utf-8", newline="\n") as fh:
        json.dump(summary, fh, indent=2); fh.write("\n")

    pd.set_option("display.width", 250)
    show = comp[["feature", "quantity", "development_original", "development_matched_age", "nhanes_primary",
                 "development_shift", "moved_materially", "gap_original", "gap_matched_age", "gap_change_abs"]]
    print(show.round(6).to_string(index=False))
    print(f"\nquantities compared: {len(comp)} | moved materially: {len(material)} | "
          f"largest |development shift|: {comp['development_shift'].abs().max():.6f} | "
          f"largest |gap change|: {comp['gap_change_abs'].abs().max():.6f}")
    print(f"outcome prevalence: original {prev['original']['numerator']:,}/{prev['original']['denominator']:,} = "
          f"{prev['original']['proportion']:.6f} | ages {AGE_LO}-{AGE_HI} "
          f"{prev[f'ages_{AGE_LO}_{AGE_HI}']['numerator']:,}/{prev[f'ages_{AGE_LO}_{AGE_HI}']['denominator']:,} = "
          f"{prev[f'ages_{AGE_LO}_{AGE_HI}']['proportion']:.6f} | shift {prev['shift']:+.6f}")


if __name__ == "__main__":
    main()
