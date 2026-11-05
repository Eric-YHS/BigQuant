"""Combined blend-scale x cross-day-smoothing stability lab.

Why
---
Three independent Q1 sweeps all found the SAME coupling:
  * POWER (0.75..2.00)      : ic_ir rises with turnover, peaks at shipped 1.25
  * TILT_K (-1.20..0.00)    : ic_ir and turnover rise together
  * blend scale (0.50..1.50): lowering scale raises ic_ir AND turnover;
                              raising scale lowers turnover AND ic_ir
So W070 sits on a Pareto frontier and NO single constant can satisfy the
12:20 four-way joint rule (ic_ir UP + turnover DOWN + rank IC not down).

Cross-day smoothing reduces turnover BY CONSTRUCTION (it is a causal low-pass
filter on the factor), while a lower tree:base scale raises ic_ir. Combining
the two can in principle move both metrics in the favourable directions at
once. This lab searches that 2-D grid.

Causality: only BLEND_WEIGHTS is rebound and a strictly trailing rolling mean
is applied to the already-computed final factor. NO new data source, NO query,
NO label in the factor, NO in-notebook fit. Inherits W070's dual-gate PASS.

REPRODUCTION GUARD: scale=1.00, days=1 must reproduce the independent Q1
baseline (ic 0.0616526707 / icir 0.8230798616 / turnover 0.7293136963) within
0.2%, or the entire report is VOID.

SUBMITTABLE-VERSION CAVEAT: a real candidate must call the inner main with an
explicit fixed lookback warmup rather than min_periods=1 inside the window,
and must pass all three boundary request gates. This lab is feasibility only.

Usage (cloud terminal, cwd ~/work):
    python3 combo_stability_lab.py round13_zr/W070.ipynb
    LAB_START=2024-04-01 LAB_END=2024-06-28 COMBO_OUT=combo_lab_oos.json \
        COMBO_SCALES=0.75,1.00 COMBO_DAYS=1,2,3 COMBO_WEIGHTS=0.50,1.00 \
        python3 combo_stability_lab.py round13_zr/W070.ipynb
"""
from __future__ import annotations

import json
import os
import sys
import time
import traceback

import pandas as pd

from band_lab import evaluate, label_frame
from day_smooth_lab import smooth

DATASOURCES = {"bar1m": "cpt_gifp_2026_stock_bar1m"}
START = os.environ.get("LAB_START", "2024-01-01 00:00:00")
END = os.environ.get("LAB_END", "2024-03-29 23:59:59")
OUT = os.environ.get("COMBO_OUT", "combo_stability_lab.json")
SCALES = [float(x) for x in os.environ.get("COMBO_SCALES", "0.50,0.75,1.00").split(",")]
DAYS = [int(x) for x in os.environ.get("COMBO_DAYS", "1,2,3,5,8").split(",")]
WEIGHTS = [float(x) for x in os.environ.get("COMBO_WEIGHTS", "0.50,1.00").split(",")]
TREE_MEMBERS = ["c_lin", "c_gb", "c_clf5", "c_clf12", "c_clf25", "c_book"]
SHIPPED_TREE_W = 0.3333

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
        "target_metric": "mean_rank_ic_ir; joint rule ic_ir UP + turnover DOWN + rank IC not materially down",
        "question": "can lowering the tree:base scale (raises ic_ir) combined with causal cross-day smoothing (lowers turnover) break the ic_ir/turnover coupling?",
        "motivation": "POWER, TILT_K and blend-scale Q1 sweeps all showed ic_ir and turnover moving in the same direction; W070 sits on a Pareto frontier",
        "causality": "only BLEND_WEIGHTS rebound plus a strictly trailing rolling mean on the already-computed factor; no new data source, no query, no label in the factor, no in-notebook fit; inherits W070 dual-gate PASS",
        "label_source": "cpt_gifp_2026_return (retrospective diagnostics only)",
        "caveat": "FEASIBILITY ONLY. Offline proxies cannot measure sharpe_ratio / max_drawdown. A submittable version needs an explicit fixed lookback warmup and three-boundary gates. Any winner must replicate in two independent quarters.",
        "reproduction_reference": Q1_REFERENCE, "reproduction_tol_pct": REPRO_TOL_PCT,
        "scales": SCALES, "days": DAYS, "weights": WEIGHTS,
        "variants": {}, "errors": {},
    }
    try:
        ns = load(path)
        original = dict(ns["BLEND_WEIGHTS"])
        rep["shipped_weights"] = original
        lab = label_frame()
        for scale in SCALES:
            weights = dict(original)
            for m in TREE_MEMBERS:
                weights[m] = SHIPPED_TREE_W * scale
            ns["BLEND_WEIGHTS"].clear()
            ns["BLEND_WEIGHTS"].update(weights)
            try:
                t0 = time.time()
                base = clean(ns["main"](DATASOURCES, START, END))
                rep.setdefault("base_seconds", {})["scale%.2f" % scale] = round(time.time() - t0, 1)
                print("BASE scale=%.2f rows=%d %.1fs"
                      % (scale, len(base), time.time() - t0), flush=True)
            except Exception:
                rep["errors"]["base_scale%.2f" % scale] = traceback.format_exc()[-1500:]
                print("BASE scale=%.2f ERROR" % scale, flush=True)
                continue
            for days in DAYS:
                for w in WEIGHTS:
                    key = "scale%.2f__d%d__w%.2f" % (scale, days, w)
                    try:
                        f = smooth(base, days, w)
                        ev = evaluate(f, lab)
                        ev["factor_rows"] = int(len(f))
                        ev["scale"] = scale
                        ev["days"] = days
                        ev["weight"] = w
                        rep["variants"][key] = ev
                        print("VARIANT %-24s ic=%.6f ICIR=%.4f to=%.5f rows=%d"
                              % (key, ev["overall_rank_ic"], ev["mean_rank_ic_ir"],
                                 ev["turnover_membership"], len(f)), flush=True)
                    except Exception:
                        rep["errors"][key] = traceback.format_exc()[-1500:]
                        print("VARIANT", key, "ERROR", flush=True)
        ns["BLEND_WEIGHTS"].clear()
        ns["BLEND_WEIGHTS"].update(original)

        ctrl_key = next((k for k in rep["variants"]
                         if k.startswith("scale1.00__d1__")), None)
        ctrl = rep["variants"].get(ctrl_key)
        if START.startswith("2024-01") and ctrl:
            diffs = {m: 100.0 * (ctrl[m] / Q1_REFERENCE[m] - 1) for m in Q1_REFERENCE}
            rep["reproduction_check"] = {
                "control_variant": ctrl_key,
                "d_pct": {m: round(v, 6) for m, v in diffs.items()},
                "pass": all(abs(v) <= REPRO_TOL_PCT for v in diffs.values())}
            if not rep["reproduction_check"]["pass"]:
                rep["verdict"] = "INVALID: shipped control does not reproduce the independent baseline; ALL results void"
                print("REPRODUCTION FAIL", diffs, flush=True)
        if ctrl:
            rep["baseline"] = {"variant": ctrl_key, **ctrl}
            for k, v in rep["variants"].items():
                for src, dst in (("mean_rank_ic_ir", "d_icir_pct"),
                                 ("overall_rank_ic", "d_ic_pct"),
                                 ("turnover_membership", "d_turnover_pct")):
                    if ctrl.get(src) and v.get(src) is not None:
                        v[dst] = 100.0 * (v[src] / ctrl[src] - 1)
                v["joint_rule_pass"] = bool(
                    v.get("d_icir_pct", -1) > 0
                    and v.get("d_turnover_pct", 1) <= 0
                    and v.get("d_ic_pct", -99) > -3.0)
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
