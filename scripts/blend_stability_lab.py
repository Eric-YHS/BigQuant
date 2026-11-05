"""Blend-weight stability lab: sweep the tree:base ratio with ic_ir as the target.

Why this exists
---------------
scripts/member_lab.py (2024Q1) showed that W070's `base` member alone has
essentially the SAME rank IC as the full blend (0.061713 vs 0.061653) but a
much LOWER ic_ir (0.6926 vs 0.8231), while the individual tree components have
much lower standalone IC (0.0407 / 0.0438) and ic_ir (0.4963 / 0.4435). In
other words the six tree members are a DIVERSIFIER: they buy IC stability, not
IC level. That makes the tree:base ratio the most direct structural lever on
ic_ir, the dominant composite-score driver.

W070 ships BLEND_WEIGHTS = {base: 1.0, six trees: 0.3333 each}. This lab scales
all six tree weights by a common factor, keeping base at 1.0, and evaluates
ic_ir FIRST, then rank IC, turnover, and (from the 12:12 regime analysis) the
joint direction: ic_ir UP, turnover DOWN, rank IC not materially down.

CAVEAT on the 12:12 regime correction
-------------------------------------
experiments/metric-weight-regimes-20261105.json shows that in the COMPETITIVE
band (score>0.80) turnover beta is -0.3684 and sharpe_ratio +0.3072, not the
near-zero weights seen on the full 56-row set. Offline proxies CANNOT measure
sharpe_ratio or max_drawdown (calibration_pass=false). So a variant that raises
ic_ir while RAISING turnover is NOT a win; it must be treated as unresolved and
requires official five metrics. Never submit on one offline metric.

Causality: only the module-level BLEND_WEIGHTS dict is rebound. NO new data
source, NO query, NO label in the factor, NO in-notebook fit. Inherits W070's
dual-gate PASS.

This is a FEASIBILITY PROBE. Any winner must replicate in at least two
independent quarters AND pass both gates before a candidate is derived.

Usage (cloud terminal, cwd ~/work):
    python3 blend_stability_lab.py round13_zr/W070.ipynb
    LAB_START=2024-04-01 LAB_END=2024-06-28 BLEND_OUT=blend_lab_oos.json \
        BLEND_SCALES=0.50,0.75,1.00,1.50,2.00 \
        python3 blend_stability_lab.py round13_zr/W070.ipynb
"""
from __future__ import annotations

import json
import os
import sys
import time
import traceback

import pandas as pd

from band_lab import evaluate, label_frame

DATASOURCES = {"bar1m": "cpt_gifp_2026_stock_bar1m"}
START = os.environ.get("LAB_START", "2024-01-01 00:00:00")
END = os.environ.get("LAB_END", "2024-03-29 23:59:59")
OUT = os.environ.get("BLEND_OUT", "blend_stability_lab.json")
SCALES = [float(x) for x in os.environ.get(
    "BLEND_SCALES", "0.50,0.75,1.00,1.50,2.00").split(",")]
TREE_MEMBERS = ["c_lin", "c_gb", "c_clf5", "c_clf12", "c_clf25", "c_book"]
SHIPPED_TREE_W = 0.3333

# Independent Q1 baseline, experiments/stability-lab-20261105-q1.json.
Q1_REFERENCE = {
    "overall_rank_ic": 0.061652670732032025,
    "mean_rank_ic_ir": 0.823079861632559,
    "turnover_membership": 0.7293136963031714,
}
REPRO_TOL_PCT = 0.2


def load(nb_path):
    nb = json.loads(open(nb_path, encoding="utf-8").read())
    cells = [c for c in nb["cells"] if c.get("cell_type") == "code"]
    ns = {"__name__": "__main__"}
    for i, c in enumerate(cells):
        exec(compile("".join(c["source"]), "<cell%d>" % i, "exec"), ns)
    return ns


def clean(f):
    f = f[["date", "instrument", "factor"]].copy()
    f["date"] = pd.to_datetime(f["date"])
    f["instrument"] = f["instrument"].astype(str)
    return f.sort_values(["date", "instrument"], kind="mergesort").reset_index(drop=True)


def main():
    path = sys.argv[1]
    rep = {
        "candidate": path, "window": [START, END],
        "started_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "target_metric": "mean_rank_ic_ir (dominant composite driver); joint rule: ic_ir UP, turnover DOWN, rank IC not materially down",
        "question": "does raising or lowering the tree:base blend ratio buy IC stability?",
        "motivation": "member_lab Q1: base alone ic 0.061713 / icir 0.6926 vs full blend ic 0.061653 / icir 0.8231; trees are a diversifier, not an IC source",
        "causality": "only module-level BLEND_WEIGHTS rebound; no new data source, no query, no label in the factor, no in-notebook fit; inherits W070 dual-gate PASS",
        "label_source": "cpt_gifp_2026_return (retrospective diagnostics only)",
        "caveat": "FEASIBILITY ONLY. Offline proxies cannot measure sharpe_ratio or max_drawdown (calibration_pass=false); in the competitive band turnover beta is -0.3684, so an ic_ir gain paired with a turnover RISE is NOT a win. A winner must replicate in two independent quarters AND pass both gates.",
        "reproduction_reference": Q1_REFERENCE, "reproduction_tol_pct": REPRO_TOL_PCT,
        "scales": SCALES, "variants": {}, "errors": {},
    }
    try:
        ns = load(path)
        original = dict(ns["BLEND_WEIGHTS"])
        rep["shipped_weights"] = original
        lab = label_frame()
        for scale in SCALES:
            key = "scale%.2f" % scale
            try:
                weights = dict(original)
                for m in TREE_MEMBERS:
                    weights[m] = SHIPPED_TREE_W * scale
                ns["BLEND_WEIGHTS"].clear()
                ns["BLEND_WEIGHTS"].update(weights)
                t0 = time.time()
                f = clean(ns["main"](DATASOURCES, START, END))
                ev = evaluate(f, lab)
                ev["factor_rows"] = int(len(f))
                ev["seconds"] = round(time.time() - t0, 1)
                ev["scale"] = scale
                ev["tree_weight_each"] = SHIPPED_TREE_W * scale
                rep["variants"][key] = ev
                print("VARIANT %-12s tree_w=%.4f ic=%.6f ICIR=%.4f to=%.5f rows=%d %.1fs"
                      % (key, SHIPPED_TREE_W * scale, ev["overall_rank_ic"],
                         ev["mean_rank_ic_ir"], ev["turnover_membership"],
                         len(f), ev["seconds"]), flush=True)
            except Exception:
                rep["errors"][key] = traceback.format_exc()[-1500:]
                print("VARIANT", key, "ERROR", flush=True)
        ns["BLEND_WEIGHTS"].clear()
        ns["BLEND_WEIGHTS"].update(original)

        ship = rep["variants"].get("scale1.00")
        if START.startswith("2024-01") and ship:
            diffs = {m: 100.0 * (ship[m] / Q1_REFERENCE[m] - 1) for m in Q1_REFERENCE}
            rep["reproduction_check"] = {
                "shipped_variant": "scale1.00",
                "d_pct": {m: round(v, 6) for m, v in diffs.items()},
                "pass": all(abs(v) <= REPRO_TOL_PCT for v in diffs.values()),
            }
            if not rep["reproduction_check"]["pass"]:
                rep["verdict"] = "INVALID: shipped blend does not reproduce the independent baseline; ALL results void"
                print("REPRODUCTION FAIL", diffs, flush=True)
        if ship:
            rep["baseline"] = {"variant": "scale1.00", **ship}
            for k, v in rep["variants"].items():
                for src, dst in (("mean_rank_ic_ir", "d_icir_pct"),
                                 ("overall_rank_ic", "d_ic_pct"),
                                 ("turnover_membership", "d_turnover_pct")):
                    if ship.get(src) and v.get(src) is not None:
                        v[dst] = 100.0 * (v[src] / ship[src] - 1)
                v["joint_rule_pass"] = bool(
                    v.get("d_icir_pct", -1) > 0
                    and v.get("d_turnover_pct", 1) <= 0
                    and v.get("d_ic_pct", -99) > -1.0)
            ranked = sorted(((v["mean_rank_ic_ir"], k) for k, v in rep["variants"].items()
                             if v["mean_rank_ic_ir"] is not None), reverse=True)
            rep["best_by_icir"] = {"variant": ranked[0][1], "mean_rank_ic_ir": ranked[0][0]}
            rep["joint_winners"] = [k for k, v in rep["variants"].items()
                                    if v.get("joint_rule_pass")]
        rep["finished_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
    except Exception:
        rep["errors"]["fatal"] = traceback.format_exc()[-3000:]
    with open(OUT, "w", encoding="utf-8") as fh:
        json.dump(rep, fh, ensure_ascii=False, indent=1)
    print("WROTE", OUT, "repro", rep.get("reproduction_check"),
          "best_by_icir", rep.get("best_by_icir"),
          "joint_winners", rep.get("joint_winners"),
          "errors", sorted(rep["errors"]), flush=True)


if __name__ == "__main__":
    main()
