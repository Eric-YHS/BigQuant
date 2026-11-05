"""Stability-first lab: optimise ic_ir, NOT rank IC and NOT turnover.

Why this exists
---------------
A same-instant analysis of 56 scored submissions
(experiments/metric-collinearity-20261105.json, standardised OLS R2=0.988)
shows ic_ir beta +0.7151 is the DOMINANT driver of the composite score, while
ic_mean (+0.0317) and turnover (-0.0382) carry almost no independent weight.
Every axis tried so far (EWMA, BAND, head, peer) improved rank IC or turnover
and damaged ic_ir -- i.e. they were aimed at the wrong target.

W070 applies ``sign(v)*|v|**POWER`` with POWER=1.25 AFTER cross-sectional
standardisation. Amplifying the tails should increase the time variability of
section IC, i.e. DEPRESS ic_ir. POWER has never been tested in this project.
TRIM_MIDDLE is retested as a secondary axis, also judged on ic_ir.

Both are module-level constants referenced by W070 cell 3's ``main``, so the
lab only rebinds them in the exec namespace; all data access, models and
causality are byte-identical to the frozen, dual-gated W070. NO new data
source, NO query, NO label in the factor, NO in-notebook fit.

Evaluation priority: mean_rank_ic_ir FIRST, overall_rank_ic / turnover second.
This is a feasibility probe, NOT a submission justification. Any winner must
replicate in at least two independent quarters before a candidate is derived.

Usage (cloud terminal, cwd ~/work):
    python3 stability_lab.py round13_zr/W070.ipynb
    LAB_START=2024-04-01 LAB_END=2024-06-28 STAB_OUT=stability_lab_oos.json \
        python3 stability_lab.py round13_zr/W070.ipynb
    STAB_ONLY=power0.75__trim0.35,power1.00__trim0.35 python3 stability_lab.py ...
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
OUT = os.environ.get("STAB_OUT", "stability_lab.json")
POWERS = [float(x) for x in os.environ.get("STAB_POWERS", "0.75,1.00,1.25").split(",")]
TRIMS = [float(x) for x in os.environ.get("STAB_TRIMS", "0.35").split(",")]
ONLY = set(x for x in os.environ.get("STAB_ONLY", "").split(",") if x)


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
           "why": "POWER=1.25 amplifies standardised tails and should depress ic_ir; POWER has never been tested",
           "causality": "only module-level constants POWER / TRIM_MIDDLE are rebound; no new data source, no query, no label in the factor, no in-notebook fit; inherits W070's dual-gate PASS",
           "label_source": "cpt_gifp_2026_return (retrospective diagnostics only)",
           "caveat": "FEASIBILITY ONLY. Offline proxy calibration_pass=false. A winner still needs a second independent quarter AND the official five metrics; never submit on one offline metric.",
           "powers": POWERS, "trims": TRIMS, "variants": {}, "errors": {}}
    try:
        ns = load(path)
        lab = label_frame()
        for p in POWERS:
            for t in TRIMS:
                key = "power%.2f__trim%.2f" % (p, t)
                if ONLY and key not in ONLY:
                    continue
                try:
                    ns["POWER"] = float(p)
                    ns["TRIM_MIDDLE"] = float(t)
                    t0 = time.time()
                    f = ns["main"](DATASOURCES, START, END)
                    f = f[["date", "instrument", "factor"]].copy()
                    f["date"] = pd.to_datetime(f["date"])
                    f["instrument"] = f["instrument"].astype(str)
                    f = f.sort_values(["date", "instrument"], kind="mergesort").reset_index(drop=True)
                    ev = evaluate(f, lab)
                    ev["factor_rows"] = int(len(f))
                    ev["seconds"] = round(time.time() - t0, 1)
                    rep["variants"][key] = ev
                    print("VARIANT %-24s ic=%.6f ICIR=%.4f to=%.5f rows=%d %.1fs"
                          % (key, ev["overall_rank_ic"], ev["mean_rank_ic_ir"],
                             ev["turnover_membership"], len(f), ev["seconds"]), flush=True)
                except Exception:
                    rep["errors"][key] = traceback.format_exc()[-1500:]
                    print("VARIANT", key, "ERROR", flush=True)
        base = rep["variants"].get("power1.25__trim0.35")
        if base:
            rep["baseline"] = {"variant": "power1.25__trim0.35", **base}
            for k, v in rep["variants"].items():
                for src, dst in (("mean_rank_ic_ir", "d_icir_pct"),
                                 ("overall_rank_ic", "d_ic_pct"),
                                 ("turnover_membership", "d_turnover_pct")):
                    if base.get(src) and v.get(src) is not None:
                        v[dst] = 100.0 * (v[src] / base[src] - 1)
            ranked = sorted(((v["mean_rank_ic_ir"], k) for k, v in rep["variants"].items()
                             if v["mean_rank_ic_ir"] is not None), reverse=True)
            rep["best_by_icir"] = {"variant": ranked[0][1], "mean_rank_ic_ir": ranked[0][0]}
        rep["finished_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
    except Exception:
        rep["errors"]["fatal"] = traceback.format_exc()[-3000:]
    with open(OUT, "w", encoding="utf-8") as fh:
        json.dump(rep, fh, ensure_ascii=False, indent=1)
    print("WROTE", OUT, "best_by_icir", rep.get("best_by_icir"),
          "errors", sorted(rep["errors"]), flush=True)


if __name__ == "__main__":
    main()
