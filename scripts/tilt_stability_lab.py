"""Stability-first TILT_K / TRIM_MIDDLE lab, with a built-in reproduction check.

Why this exists
---------------
Same-instant analysis of 56 scored submissions
(experiments/metric-collinearity-20261105.json, standardised OLS R2=0.988)
shows ic_ir beta +0.7151 is the DOMINANT composite-score driver, while
ic_mean (+0.0317) and turnover (-0.0382) carry almost no independent weight.

W070's cell 4 multiplies the factor by ``exp(TILT_K*(rank(tilt_vol)-0.5)*2)``
before re-standardising. TILT_K=-0.9 gives a ~6x weight spread between the
lowest- and highest-volatility names. That is a REGIME BET on trailing
volatility, which is exactly the kind of thing that inflates the time variance
of section IC, i.e. DEPRESSES ic_ir. A 2026-11-02 experiment
(experiments/volatility-tilt-20261102-negative.json) already found that
strictly-causal trailing volatility carries essentially NO standalone alpha in
this universe. TILT_K has never been tested in the ic_ir frame.

TRIM_MIDDLE (drop the middle 35% of each section) was listed in the
2026-11-05 stability plan but the Q1 run only ever used 0.35. This lab fills
that gap too.

How it stays cheap and honest
-----------------------------
The expensive part of W070 is cell 3's ``main`` (the frozen model forward
pass, ~4 min). Cell 4/5/6 are cheap post-processing (tilt / slot repair /
EWMA). We compute cell 3's output ONCE per TRIM_MIDDLE value, then monkey-patch
``_tilt_inner_main`` (the global cell 4 reads) to return that cached frame,
so each TILT_K variant only re-runs the cheap tail of the chain.

REPRODUCTION CHECK: the shipped grid point (TILT_K=-0.9, TRIM_MIDDLE=0.35)
must reproduce, to within 0.2%, the independently measured Q1 baseline from
experiments/stability-lab-20261105-q1.json (ic 0.0616526707 /
icir 0.8230798616 / turnover 0.7293136963). If it does not, the patch changed
the pipeline and EVERY result in this report is void. This guard exists
because a flawed lab design (peer_lab.py Q1) already cost us a full cycle.

Causality: only module-level constants TILT_K / TRIM_MIDDLE are rebound and
an already-computed frame is reused. NO new data source, NO extra query beyond
W070's own causal queries, NO label in the factor, NO in-notebook fit. The
tilt still reads cpt_gifp_2026_return only through W070's lagged, carrier-row
guarded _tilt_vol. Inherits W070's dual-gate PASS.

This is a FEASIBILITY PROBE, not a submission justification. Any winner must
replicate in at least two independent quarters AND pass both gates.

Usage (cloud terminal, cwd ~/work):
    python3 tilt_stability_lab.py round13_zr/W070.ipynb
    LAB_START=2024-04-01 LAB_END=2024-06-28 TILT_OUT=tilt_lab_oos.json \
        python3 tilt_stability_lab.py round13_zr/W070.ipynb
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
OUT = os.environ.get("TILT_OUT", "tilt_stability_lab.json")
KS = [float(x) for x in os.environ.get(
    "TILT_KS", "-1.20,-0.90,-0.60,-0.30,0.00").split(",")]
TRIMS = [float(x) for x in os.environ.get("TILT_TRIMS", "0.35").split(",")]

# Independent Q1 measurement, experiments/stability-lab-20261105-q1.json,
# variant power1.25__trim0.35 (the shipped W070 configuration).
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
        "target_metric": "mean_rank_ic_ir (ic_ir is the dominant composite-score driver, OLS beta +0.7151)",
        "question": "does W070's trailing-volatility tilt (TILT_K=-0.9) add a regime bet that depresses ic_ir, and does TRIM_MIDDLE change stability?",
        "hypothesis": "TILT_K closer to 0 should reduce section-IC variance; a 2026-11-02 experiment found no causal standalone alpha in trailing volatility",
        "causality": "only module-level TILT_K / TRIM_MIDDLE rebound plus reuse of an already-computed cell-3 frame; no new data source, no extra query, no label in the factor, no in-notebook fit; inherits W070 dual-gate PASS",
        "label_source": "cpt_gifp_2026_return (retrospective diagnostics only)",
        "caveat": "FEASIBILITY ONLY. Offline proxy calibration_pass=false. A winner must replicate in two independent quarters AND pass both gates; never submit on one offline metric.",
        "reproduction_reference": Q1_REFERENCE, "reproduction_tol_pct": REPRO_TOL_PCT,
        "tilt_ks": KS, "trims": TRIMS, "variants": {}, "errors": {},
    }
    try:
        ns = load(path)
        orig_cell3 = ns["_tilt_inner_main"]
        orig_k = float(ns["TILT_K"])
        orig_trim = float(ns["TRIM_MIDDLE"])
        lab = label_frame()
        holder = {"pre": None}

        def patched(datasources, start_date, end_date):
            return holder["pre"].copy()

        ns["_tilt_inner_main"] = patched
        for trim in TRIMS:
            ns["TRIM_MIDDLE"] = float(trim)
            t0 = time.time()
            holder["pre"] = clean(orig_cell3(DATASOURCES, START, END))
            rep.setdefault("cell3_seconds", {})["trim%.2f" % trim] = round(time.time() - t0, 1)
            print("CELL3 trim=%.2f rows=%d %.1fs"
                  % (trim, len(holder["pre"]), time.time() - t0), flush=True)
            for k in KS:
                key = "tilt%+.2f__trim%.2f" % (k, trim)
                try:
                    ns["TILT_K"] = float(k)
                    t1 = time.time()
                    f = clean(ns["main"](DATASOURCES, START, END))
                    ev = evaluate(f, lab)
                    ev["factor_rows"] = int(len(f))
                    ev["seconds"] = round(time.time() - t1, 1)
                    ev["tilt_k"] = float(k)
                    ev["trim_middle"] = float(trim)
                    rep["variants"][key] = ev
                    print("VARIANT %-24s ic=%.6f ICIR=%.4f to=%.5f rows=%d %.1fs"
                          % (key, ev["overall_rank_ic"], ev["mean_rank_ic_ir"],
                             ev["turnover_membership"], len(f), ev["seconds"]), flush=True)
                except Exception:
                    rep["errors"][key] = traceback.format_exc()[-1500:]
                    print("VARIANT", key, "ERROR", flush=True)
        ns["TILT_K"] = orig_k
        ns["TRIM_MIDDLE"] = orig_trim
        ns["_tilt_inner_main"] = orig_cell3

        # Reproduction guard: the shipped grid point must match the independent baseline.
        ship = rep["variants"].get("tilt-0.90__trim0.35")
        if START.startswith("2024-01") and ship:
            diffs = {m: 100.0 * (ship[m] / Q1_REFERENCE[m] - 1)
                     for m in Q1_REFERENCE}
            rep["reproduction_check"] = {
                "shipped_variant": "tilt-0.90__trim0.35",
                "d_pct": {m: round(v, 6) for m, v in diffs.items()},
                "pass": all(abs(v) <= REPRO_TOL_PCT for v in diffs.values()),
            }
            if not rep["reproduction_check"]["pass"]:
                rep["verdict"] = "INVALID: patched chain does not reproduce the shipped baseline; ALL results void"
                print("REPRODUCTION FAIL", diffs, flush=True)
        base = rep["variants"].get("tilt-0.90__trim0.35")
        if base:
            rep["baseline"] = {"variant": "tilt-0.90__trim0.35", **base}
            for k2, v in rep["variants"].items():
                for src, dst in (("mean_rank_ic_ir", "d_icir_pct"),
                                 ("overall_rank_ic", "d_ic_pct"),
                                 ("turnover_membership", "d_turnover_pct")):
                    if base.get(src) and v.get(src) is not None:
                        v[dst] = 100.0 * (v[src] / base[src] - 1)
            ranked = sorted(((v["mean_rank_ic_ir"], k2) for k2, v in rep["variants"].items()
                             if v["mean_rank_ic_ir"] is not None), reverse=True)
            rep["best_by_icir"] = {"variant": ranked[0][1], "mean_rank_ic_ir": ranked[0][0]}
        rep["finished_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
    except Exception:
        rep["errors"]["fatal"] = traceback.format_exc()[-3000:]
    with open(OUT, "w", encoding="utf-8") as fh:
        json.dump(rep, fh, ensure_ascii=False, indent=1)
    print("WROTE", OUT, "repro", rep.get("reproduction_check"),
          "best_by_icir", rep.get("best_by_icir"),
          "errors", sorted(rep["errors"]), flush=True)


if __name__ == "__main__":
    main()
