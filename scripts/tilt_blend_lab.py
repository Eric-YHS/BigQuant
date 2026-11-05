"""2-D TILT_K x blend-scale stability lab: search for a four-way joint winner.

Why
---
Three independent Q1 sweeps (POWER, TILT_K, blend scale) all showed ic_ir and
turnover moving in the SAME direction, i.e. W070 sits on a Pareto frontier and
no single constant can satisfy the 12:20 joint rule (ic_ir UP + turnover DOWN
+ rank IC not materially down).

But the single-axis deltas suggest the frontier can be BROKEN by combining two
axes whose effects have opposite turnover signs:
  at K=-0.90, scale 0.75 : d_ic +2.216%, d_icir +1.217%, d_to +0.575%
  at scale 1.00, K=-1.20 : d_ic -2.216%, d_icir -0.680%, d_to -1.468%
  additive estimate       : d_ic ~0%,    d_icir +0.54%,   d_to -0.89%
That would be a genuine joint winner. Effects are NOT guaranteed additive
(the tilt acts on the blended factor), so this must be measured.

Cross-day smoothing (day_smooth_lab.py Q1) was a clear negative: ICIR -9.7% to
-31% and turnover mostly UP, so it cannot break the frontier. This lab uses
the TILT_K axis instead, which is the only other lever with a large negative
turnover delta.

How it stays cheap
------------------
Cell 3's main (the frozen model forward pass, ~2-4 min) is computed ONCE per
blend scale and cached. Then `_tilt_inner_main` (the global cell 4 reads) is
patched to return that frame, so each TILT_K variant only re-runs the cheap
tilt / slot-repair / EWMA tail (~4 s). Verified exact on the shipped grid
point by tilt_stability_lab.py (0.0% reproduction error).

Causality: only module-level TILT_K and BLEND_WEIGHTS are rebound and an
already-computed frame is reused. NO new data source, NO extra query, NO label
in the factor, NO in-notebook fit. Inherits W070's dual-gate PASS.

REPRODUCTION GUARD: scale=1.00, K=-0.90 must reproduce the independent Q1
baseline (ic 0.0616526707 / icir 0.8230798616 / turnover 0.7293136963) within
0.2%, or the entire report is VOID.

Any winner must replicate in two independent quarters AND pass both gates.

Usage (cloud terminal, cwd ~/work):
    python3 tilt_blend_lab.py round13_zr/W070.ipynb
    LAB_START=2024-04-01 LAB_END=2024-06-28 TB_OUT=tilt_blend_oos.json \
        TB_SCALES=0.50,0.75,1.00 TB_KS=-1.20,-0.90,-0.60 \
        python3 tilt_blend_lab.py round13_zr/W070.ipynb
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
OUT = os.environ.get("TB_OUT", "tilt_blend_lab.json")
SCALES = [float(x) for x in os.environ.get("TB_SCALES", "0.50,0.75,1.00").split(",")]
KS = [float(x) for x in os.environ.get(
    "TB_KS", "-1.20,-1.05,-0.90,-0.75,-0.60").split(",")]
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
        "question": "can combining a lower tree:base scale (raises ic_ir) with a stronger volatility tilt (lowers turnover) break the Pareto frontier?",
        "additive_hypothesis": "scale0.75 (+1.217% icir, +0.575% turnover) plus K=-1.20 (-0.680% icir, -1.468% turnover) ~ +0.54% icir and -0.89% turnover",
        "causality": "only module-level TILT_K and BLEND_WEIGHTS rebound plus reuse of an already-computed cell-3 frame; no new data source, no extra query, no label in the factor, no in-notebook fit; inherits W070 dual-gate PASS",
        "label_source": "cpt_gifp_2026_return (retrospective diagnostics only)",
        "caveat": "FEASIBILITY ONLY. Offline proxies cannot measure sharpe_ratio / max_drawdown. Winner must replicate in two independent quarters AND pass both gates.",
        "reproduction_reference": Q1_REFERENCE, "reproduction_tol_pct": REPRO_TOL_PCT,
        "scales": SCALES, "tilt_ks": KS, "variants": {}, "errors": {},
    }
    try:
        ns = load(path)
        orig_cell3 = ns["_tilt_inner_main"]
        orig_k = float(ns["TILT_K"])
        original = dict(ns["BLEND_WEIGHTS"])
        rep["shipped_weights"] = original
        lab = label_frame()
        holder = {"pre": None}

        def patched(datasources, start_date, end_date):
            return holder["pre"].copy()

        ns["_tilt_inner_main"] = patched
        for scale in SCALES:
            weights = dict(original)
            for m in TREE_MEMBERS:
                weights[m] = SHIPPED_TREE_W * scale
            ns["BLEND_WEIGHTS"].clear()
            ns["BLEND_WEIGHTS"].update(weights)
            try:
                t0 = time.time()
                holder["pre"] = clean(orig_cell3(DATASOURCES, START, END))
                rep.setdefault("cell3_seconds", {})["scale%.2f" % scale] = round(time.time() - t0, 1)
                print("CELL3 scale=%.2f rows=%d %.1fs"
                      % (scale, len(holder["pre"]), time.time() - t0), flush=True)
            except Exception:
                rep["errors"]["cell3_scale%.2f" % scale] = traceback.format_exc()[-1500:]
                print("CELL3 scale=%.2f ERROR" % scale, flush=True)
                continue
            for k in KS:
                key = "scale%.2f__k%+.2f" % (scale, k)
                try:
                    ns["TILT_K"] = float(k)
                    f = clean(ns["main"](DATASOURCES, START, END))
                    ev = evaluate(f, lab)
                    ev["factor_rows"] = int(len(f))
                    ev["scale"] = scale
                    ev["tilt_k"] = k
                    rep["variants"][key] = ev
                    print("VARIANT %-22s ic=%.6f ICIR=%.4f to=%.5f rows=%d"
                          % (key, ev["overall_rank_ic"], ev["mean_rank_ic_ir"],
                             ev["turnover_membership"], len(f)), flush=True)
                except Exception:
                    rep["errors"][key] = traceback.format_exc()[-1500:]
                    print("VARIANT", key, "ERROR", flush=True)
        ns["TILT_K"] = orig_k
        ns["BLEND_WEIGHTS"].clear()
        ns["BLEND_WEIGHTS"].update(original)
        ns["_tilt_inner_main"] = orig_cell3

        ctrl_key = "scale1.00__k-0.90"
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
