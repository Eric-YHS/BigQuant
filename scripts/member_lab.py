"""Member-stability diagnostic: measure each blend member's OWN ic_ir.

Why
---
The dominant composite-score driver is ic_ir (standardised OLS beta +0.7151,
see experiments/metric-collinearity-20261105.json). W070 blends seven members
with fixed weights (base 1.0; six tree components 0.3333 each). If some members
have much lower ic_ir than others, reweighting toward the stable ones is the
most direct way to raise the whole factor's ic_ir -- unlike every axis tried so
far, which targeted rank IC or turnover.

This lab isolates each member by keeping exactly one non-zero entry in
BLEND_WEIGHTS, then evaluates the resulting factor. W070's own cell-3 main
does all the rest (cross-sectional z-score, industry neutralisation, POWER,
TRIM, tilt, repair, EWMA), so every variant is structurally comparable to the
shipped baseline.

Causality: only the module-level BLEND_WEIGHTS dict is rebound. NO new data
source, NO query, NO label in the factor, NO in-notebook fit. Inherits W070's
dual-gate PASS.

This is a DIAGNOSTIC. A reweighting winner must replicate in two independent
quarters and pass both gates before any candidate is derived.

Usage (cloud terminal, cwd ~/work):
    python3 member_lab.py round13_zr/W070.ipynb
    LAB_START=2024-04-01 LAB_END=2024-06-28 MEMBER_OUT=member_lab_oos.json \
        python3 member_lab.py round13_zr/W070.ipynb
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
OUT = os.environ.get("MEMBER_OUT", "member_lab.json")
MEMBERS = [x for x in os.environ.get(
    "MEMBER_LIST", "base,c_lin,c_gb,c_clf5,c_clf12,c_clf25,c_book,head").split(",") if x]


def load(nb_path):
    nb = json.loads(open(nb_path, encoding="utf-8").read())
    cells = [c for c in nb["cells"] if c.get("cell_type") == "code"]
    ns = {"__name__": "__main__"}
    for i, c in enumerate(cells):
        exec(compile("".join(c["source"]), "<cell%d>" % i, "exec"), ns)
    return ns


def main():
    path = sys.argv[1]
    rep = {"candidate": path, "window": [START, END],
           "started_at": time.strftime("%Y-%m-%d %H:%M:%S"),
           "target_metric": "mean_rank_ic_ir (ic_ir is the dominant composite-score driver, OLS beta +0.7151)",
           "question": "which blend members carry stable IC, and which ones drag ic_ir down?",
           "causality": "only the module-level BLEND_WEIGHTS dict is rebound; no new data source, no query, no label in the factor, no in-notebook fit; inherits W070 dual-gate PASS",
           "label_source": "cpt_gifp_2026_return (retrospective diagnostics only)",
           "caveat": "DIAGNOSTIC ONLY. Single-member factors are NOT submittable candidates. Any reweighting must replicate in two independent quarters and pass both gates.",
           "members": MEMBERS, "variants": {}, "errors": {}}
    try:
        ns = load(path)
        original = dict(ns["BLEND_WEIGHTS"])
        rep["shipped_weights"] = original
        lab = label_frame()
        for name in MEMBERS:
            try:
                ns["BLEND_WEIGHTS"].clear()
                ns["BLEND_WEIGHTS"][name] = 1.0
                t0 = time.time()
                f = ns["main"](DATASOURCES, START, END)
                f = f[["date", "instrument", "factor"]].copy()
                f["date"] = pd.to_datetime(f["date"])
                f["instrument"] = f["instrument"].astype(str)
                f = f.sort_values(["date", "instrument"], kind="mergesort").reset_index(drop=True)
                ev = evaluate(f, lab)
                ev["factor_rows"] = int(len(f))
                ev["seconds"] = round(time.time() - t0, 1)
                rep["variants"][name] = ev
                print("MEMBER %-10s ic=%.6f ICIR=%.4f to=%.5f rows=%d %.1fs"
                      % (name, ev["overall_rank_ic"], ev["mean_rank_ic_ir"],
                         ev["turnover_membership"], len(f), ev["seconds"]), flush=True)
            except Exception:
                rep["errors"][name] = traceback.format_exc()[-1500:]
                print("MEMBER", name, "ERROR", flush=True)
        ns["BLEND_WEIGHTS"].clear()
        ns["BLEND_WEIGHTS"].update(original)
        ranked = sorted(((v["mean_rank_ic_ir"], k) for k, v in rep["variants"].items()
                         if v["mean_rank_ic_ir"] is not None), reverse=True)
        rep["icir_ranking"] = [{"member": k, "mean_rank_ic_ir": v} for v, k in ranked]
        rep["finished_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
    except Exception:
        rep["errors"]["fatal"] = traceback.format_exc()[-3000:]
    with open(OUT, "w", encoding="utf-8") as fh:
        json.dump(rep, fh, ensure_ascii=False, indent=1)
    print("WROTE", OUT, "ranking", rep.get("icir_ranking"),
          "errors", sorted(rep["errors"]), flush=True)


if __name__ == "__main__":
    main()
