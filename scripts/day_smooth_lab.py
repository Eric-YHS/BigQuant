"""Cross-day factor smoothing lab: a causal low-pass filter targeting ic_ir + turnover.

Why this exists
---------------
W070 rebuilds its cross-section from scratch at every one of the 16 intraday
slots of every day, so much of the day-over-day churn is estimation noise.
Averaging each (instrument, slot) factor with its own PREVIOUS days only uses
strictly earlier, already-realised values. It should:
  * reduce the time variance of section IC  -> raise ic_ir (OLS beta +0.3388 in
    the competitive band, +0.7151 on the full set),
  * reduce quantile-membership turnover      -> beta -0.3684 in the competitive
    band (see experiments/metric-weight-regimes-20261105.json),
  * cost some rank IC, which has the smallest positive beta (+0.1639).

This is the only axis so far that pushes ic_ir and turnover in BOTH favourable
directions at once, which is exactly the four-way joint rule adopted at 12:20.
Historical scripts/add_day_smooth.py built such candidates in the look-ahead
era but no scored submission contains SMOOTH_DAYS, so there is no trustworthy
result for this axis on the clean W070 baseline.

Causality: the rolling mean is grouped by (instrument, intraday slot), sorted
ascending by date, with min_periods=1. It NEVER reads a later date. Only the
already-computed final factor is reused; NO new data source, NO query, NO label
in the factor, NO in-notebook fit. Inherits W070's dual-gate PASS.

REPRODUCTION GUARD: the no-smoothing variant (days=1, weight=0) must reproduce
the independent Q1 baseline (ic 0.0616526707 / icir 0.8230798616 /
turnover 0.7293136963) within 0.2%, or the whole report is VOID.

SUBMITTABLE-VERSION CAVEAT: this lab uses min_periods=1 WITHIN the evaluation
window, so the first days have a shorter warmup. A real candidate must instead
call the inner main with an explicit fixed lookback (start_date - N days) and
then filter, and must pass the three-boundary request gate. This lab only
answers the feasibility question.

Usage (cloud terminal, cwd ~/work):
    python3 day_smooth_lab.py round13_zr/W070.ipynb
    LAB_START=2024-04-01 LAB_END=2024-06-28 SMOOTH_OUT=day_smooth_oos.json \
        python3 day_smooth_lab.py round13_zr/W070.ipynb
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
OUT = os.environ.get("SMOOTH_OUT", "day_smooth_lab.json")
DAYS = [int(x) for x in os.environ.get("SMOOTH_DAYS", "1,2,3,5,8").split(",")]
WEIGHTS = [float(x) for x in os.environ.get("SMOOTH_WEIGHTS", "0.50,1.00").split(",")]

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


def smooth(base, days, weight):
    """Causal trailing mean over the same (instrument, intraday slot), then re-standardise."""
    if days <= 1:
        # Exact identity: the control must be bit-identical to the shipped factor.
        return base.copy()
    f = base.copy()
    f["_slot"] = f["date"].dt.strftime("%H%M")
    f = f.sort_values(["instrument", "_slot", "date"], kind="mergesort")
    avg = (f.groupby(["instrument", "_slot"], sort=False)["factor"]
           .transform(lambda s: s.rolling(days, min_periods=1).mean()))
    f["factor"] = (1.0 - weight) * f["factor"] + weight * avg
    g = f.groupby("date")["factor"]
    f["factor"] = ((f["factor"] - g.transform("mean"))
                   / g.transform("std").replace(0.0, 1.0).fillna(1.0))
    f["factor"] = f["factor"].fillna(0.0)
    return clean(f.drop(columns=["_slot"]))


def main():
    path = sys.argv[1]
    rep = {
        "candidate": path, "window": [START, END],
        "started_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "target_metric": "mean_rank_ic_ir; joint rule ic_ir UP + turnover DOWN + rank IC not materially down",
        "question": "does causal cross-day smoothing of the final factor buy IC stability and lower turnover at an acceptable IC cost?",
        "why_now": "12:12 regime analysis: in the competitive band (score>0.80) ic_ir beta +0.3388 and turnover beta -0.3684; this axis pushes both favourably at once",
        "causality": "trailing rolling mean grouped by (instrument, slot), sorted ascending by date, min_periods=1; only the already-computed final factor is reused; no new data source, no query, no label in the factor, no in-notebook fit; inherits W070 dual-gate PASS",
        "label_source": "cpt_gifp_2026_return (retrospective diagnostics only)",
        "caveat": "FEASIBILITY ONLY. A submittable version needs an explicit fixed lookback warmup and three-boundary gate. Offline proxies cannot measure sharpe_ratio / max_drawdown. A winner must replicate in two independent quarters.",
        "reproduction_reference": Q1_REFERENCE, "reproduction_tol_pct": REPRO_TOL_PCT,
        "days": DAYS, "weights": WEIGHTS, "variants": {}, "errors": {},
    }
    try:
        ns = load(path)
        t0 = time.time()
        base = clean(ns["main"](DATASOURCES, START, END))
        rep["base_seconds"] = round(time.time() - t0, 1)
        rep["base_rows"] = int(len(base))
        print("BASE rows=%d %.1fs" % (len(base), rep["base_seconds"]), flush=True)
        lab = label_frame()
        for days in DAYS:
            for w in WEIGHTS:
                key = "days%d__w%.2f" % (days, w)
                try:
                    t1 = time.time()
                    f = smooth(base, days, w)
                    ev = evaluate(f, lab)
                    ev["factor_rows"] = int(len(f))
                    ev["seconds"] = round(time.time() - t1, 1)
                    ev["days"] = days
                    ev["weight"] = w
                    rep["variants"][key] = ev
                    print("VARIANT %-18s ic=%.6f ICIR=%.4f to=%.5f rows=%d %.1fs"
                          % (key, ev["overall_rank_ic"], ev["mean_rank_ic_ir"],
                             ev["turnover_membership"], len(f), ev["seconds"]), flush=True)
                except Exception:
                    rep["errors"][key] = traceback.format_exc()[-1500:]
                    print("VARIANT", key, "ERROR", flush=True)
        ctrl = rep["variants"].get("days1__w0.00") or rep["variants"].get("days1__w0.50") \
            or rep["variants"].get("days1__w1.00")
        if START.startswith("2024-01") and ctrl:
            diffs = {m: 100.0 * (ctrl[m] / Q1_REFERENCE[m] - 1) for m in Q1_REFERENCE}
            rep["reproduction_check"] = {
                "control_variant": "days=1 (no smoothing)", "d_pct":
                {m: round(v, 6) for m, v in diffs.items()},
                "pass": all(abs(v) <= REPRO_TOL_PCT for v in diffs.values())}
            if not rep["reproduction_check"]["pass"]:
                rep["verdict"] = "INVALID: unsmoothed control does not reproduce the shipped baseline; ALL results void"
                print("REPRODUCTION FAIL", diffs, flush=True)
        if ctrl:
            rep["baseline"] = {"variant": "days1", **ctrl}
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
          "best_by_icir", rep.get("best_by_icir"), "joint_winners", rep.get("joint_winners"),
          "errors", sorted(rep["errors"]), flush=True)


if __name__ == "__main__":
    main()
