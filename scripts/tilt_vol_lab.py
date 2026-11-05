"""OOS-first lab: smooth the RISK ESTIMATE, not the alpha.

Motivation
----------
Three independent single-parameter axes (POWER, TILT_K, blend scale) all showed
ic_ir and turnover moving TOGETHER, putting W070 on a Pareto frontier
(experiments/tilt-blend-multindow-verdict-20261105.json). Cross-day smoothing
of the FACTOR failed badly because W070's alpha is a short-lived intraday
microstructure signal: temporal averaging erases it.

This lab tests a mechanically DIFFERENT degree of freedom. W070 cell 4 scales
each name by ``exp(TILT_K * (rank(tilt_vol) - .5) * 2)`` where ``tilt_vol`` is a
TILT_WINDOW-day rolling std of daily return_rate, shifted TILT_LAG_DAYS into the
past. Smoothing that RISK ESTIMATE (longer window / longer lag) leaves the alpha
untouched but makes the volatility regime bet more persistent. Hypothesis:
  - more persistent tilt weights  -> LOWER quantile-membership turnover
  - less noisy regime bet         -> HIGHER mean_rank_ic_ir (lower section-IC variance)
That is exactly the four-way joint direction that no constant-only axis could reach.

Causality (STRICT, no look-ahead)
---------------------------------
* Only module-level constants TILT_WINDOW / TILT_LAG_DAYS are rebound.
* TILT_LAG_DAYS is ONLY INCREASED from the shipped 2 (2/3/5). A larger lag is
  strictly MORE conservative; decreasing it is forbidden.
* TILT_WINDOW is a backward rolling window with min_periods=3; no future row.
* No new data source, no query beyond W070's own causal ``_tilt_vol`` query,
  no label used as a feature, no in-notebook fit.
* Cell-3 output is computed ONCE and reused via a patched ``_tilt_inner_main``,
  exactly as in scripts/tilt_stability_lab.py. Inherits W070 dual-gate PASS.
* TILT_K stays at the shipped -0.90 in every variant.

REPRODUCTION GUARD: the shipped (window=5, lag=2) variant must reproduce the
independent Q1 baseline (ic 0.0616526707 / icir 0.8230798616 /
turnover 0.7293136963) within 0.2%, or the whole report is VOID.

OOS-FIRST: run Q1/Q2/Q3 in the same launch. A variant is interesting ONLY if it
satisfies the joint rule (d_icir>0, d_turnover<=0, d_ic>-3%) in EVERY window.
This is a feasibility probe, NOT a submission justification. Offline proxies
cannot measure sharpe_ratio / max_drawdown.

Usage (cloud terminal, cwd ~/work):
    VLAB_SPECS="5:2,8:2,13:2,21:2,3:2,5:3,5:5" \
    LAB_START="2024-01-01 00:00:00" LAB_END="2024-03-29 23:59:59" \
    VLAB_OUT=tilt_vol_lab_q1.json python3 tilt_vol_lab.py round13_zr/W070.ipynb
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
OUT = os.environ.get("VLAB_OUT", "tilt_vol_lab.json")
SPECS = [tuple(int(x) for x in p.split(":"))
         for p in os.environ.get("VLAB_SPECS", "5:2,8:2,13:2,21:2,3:2,5:3,5:5").split(",")
         if p.strip()]
SHIPPED = "w5__lag2"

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
        "axis": "TILT_WINDOW x TILT_LAG_DAYS (smooth the risk estimate, NOT the alpha)",
        "question": "can a more persistent volatility regime bet raise ic_ir and lower turnover at the same time?",
        "hypothesis": "cross-day smoothing of the FACTOR failed because alpha is short-lived; smoothing only the vol ESTIMATE keeps alpha intact while making tilt weights persistent",
        "causality": "only module-level TILT_WINDOW / TILT_LAG_DAYS rebound; TILT_LAG_DAYS only INCREASED (2/3/5) which is strictly more conservative; TILT_K fixed at shipped -0.90; cell-3 frame computed once and reused; no new data source, no extra query beyond W070's own causal _tilt_vol, no label as feature, no in-notebook fit; inherits W070 dual-gate PASS",
        "label_source": "cpt_gifp_2026_return (retrospective diagnostics only)",
        "caveat": "FEASIBILITY ONLY. Offline proxies cannot measure sharpe_ratio / max_drawdown (calibration_pass=false). OOS-FIRST: a variant must satisfy the joint rule in Q1 AND Q2 AND Q3 before any candidate is derived. Never predict a composite score.",
        "reproduction_reference": Q1_REFERENCE, "reproduction_tol_pct": REPRO_TOL_PCT,
        "specs": ["w%d__lag%d" % s for s in SPECS], "variants": {}, "errors": {},
    }
    try:
        ns = load(path)
        orig_cell3 = ns["_tilt_inner_main"]
        orig_window = int(ns["TILT_WINDOW"])
        orig_lag = int(ns["TILT_LAG_DAYS"])
        orig_k = float(ns["TILT_K"])
        rep["shipped_constants"] = {"TILT_WINDOW": orig_window,
                                    "TILT_LAG_DAYS": orig_lag, "TILT_K": orig_k}
        lab = label_frame()
        holder = {"pre": None}

        def patched(datasources, start_date, end_date):
            return holder["pre"].copy()

        ns["_tilt_inner_main"] = patched
        t0 = time.time()
        holder["pre"] = clean(orig_cell3(DATASOURCES, START, END))
        rep["cell3_seconds"] = round(time.time() - t0, 1)
        print("CELL3 rows=%d %.1fs" % (len(holder["pre"]), time.time() - t0), flush=True)

        for window, lag in SPECS:
            key = "w%d__lag%d" % (window, lag)
            try:
                ns["TILT_WINDOW"] = int(window)
                ns["TILT_LAG_DAYS"] = int(lag)
                ns["TILT_K"] = float(orig_k)
                t1 = time.time()
                f = clean(ns["main"](DATASOURCES, START, END))
                ev = evaluate(f, lab)
                ev["factor_rows"] = int(len(f))
                ev["seconds"] = round(time.time() - t1, 1)
                ev["tilt_window"] = int(window)
                ev["tilt_lag_days"] = int(lag)
                rep["variants"][key] = ev
                print("VARIANT %-16s ic=%.6f ICIR=%.4f to=%.5f rows=%d %.1fs"
                      % (key, ev["overall_rank_ic"], ev["mean_rank_ic_ir"],
                         ev["turnover_membership"], len(f), ev["seconds"]), flush=True)
            except Exception:
                rep["errors"][key] = traceback.format_exc()[-1500:]
                print("VARIANT", key, "ERROR", flush=True)
        ns["TILT_WINDOW"] = orig_window
        ns["TILT_LAG_DAYS"] = orig_lag
        ns["TILT_K"] = orig_k
        ns["_tilt_inner_main"] = orig_cell3

        ship = rep["variants"].get(SHIPPED)
        if START.startswith("2024-01") and ship:
            diffs = {m: 100.0 * (ship[m] / Q1_REFERENCE[m] - 1) for m in Q1_REFERENCE}
            rep["reproduction_check"] = {
                "shipped_variant": SHIPPED,
                "d_pct": {m: round(v, 6) for m, v in diffs.items()},
                "pass": all(abs(v) <= REPRO_TOL_PCT for v in diffs.values()),
            }
            if not rep["reproduction_check"]["pass"]:
                rep["verdict"] = "INVALID: shipped control does not reproduce the independent baseline; ALL results void"
                print("REPRODUCTION FAIL", diffs, flush=True)
        if ship:
            rep["baseline"] = {"variant": SHIPPED, **ship}
            for k, v in rep["variants"].items():
                for src, dst in (("mean_rank_ic_ir", "d_icir_pct"),
                                 ("overall_rank_ic", "d_ic_pct"),
                                 ("turnover_membership", "d_turnover_pct")):
                    if ship.get(src) and v.get(src) is not None:
                        v[dst] = 100.0 * (v[src] / ship[src] - 1)
                v["joint_rule_pass"] = bool(
                    v.get("d_icir_pct", -1) > 0
                    and v.get("d_turnover_pct", 1) <= 0
                    and v.get("d_ic_pct", -99) > -3.0)
            rep["joint_winners"] = [k for k, v in rep["variants"].items()
                                    if v.get("joint_rule_pass")]
            ranked = sorted(((v["mean_rank_ic_ir"], k) for k, v in rep["variants"].items()
                             if v["mean_rank_ic_ir"] is not None), reverse=True)
            rep["best_by_icir"] = {"variant": ranked[0][1], "mean_rank_ic_ir": ranked[0][0]}
        rep["finished_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
    except Exception:
        rep["errors"]["fatal"] = traceback.format_exc()[-3000:]
    with open(OUT, "w", encoding="utf-8") as fh:
        json.dump(rep, fh, ensure_ascii=False, indent=1)
    print("WROTE", OUT, "repro", rep.get("reproduction_check"),
          "joint_winners", rep.get("joint_winners"),
          "errors", sorted(rep["errors"]), flush=True)


if __name__ == "__main__":
    main()
