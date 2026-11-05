"""Offline A/B: activate the FROZEN rank-target linear head that W070 computes
but never blends.

Discovery
---------
W070 cell 2 computes a (16, 48) frozen linear head via ``HEAD_WEIGHTS`` and
merges it into ``frame['head']`` (cloud log: HEAD_CAPTURED blocks=1
rows=278320 filled=278320). But ``BLEND_WEIGHTS`` has no 'head' key, and
``members = [a for a in BLEND_WEIGHTS if a in frame.columns and
BLEND_WEIGHTS[a] != 0]`` -- so the head is dead code and contributes ZERO to
the factor. Activating it needs no retraining, no new data query and no new
model: just one extra weight.

This is a genuinely unused alpha source, not another post-processing tweak.

Question: does adding the frozen head at weight w improve all-slot rank IC /
ICIR, and what does it do to quantile-membership turnover? Only strictly
positive weights are tested; no future data is read (the head itself is built
from causal slot features in the frozen notebook).

Usage (cloud terminal, cwd ~/work):
    python3 head_lab.py round13_zr/W070.ipynb
    LAB_START=2024-04-01 LAB_END=2024-06-28 HEAD_OUT=head_lab_oos.json \
        python3 head_lab.py round13_zr/W070.ipynb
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
OUT = os.environ.get("HEAD_OUT", "head_lab.json")
WEIGHTS = [float(x) for x in os.environ.get(
    "HEAD_WS", "0.0,0.25,0.50,1.00").split(",")]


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
           "discovery": "W070 computes frame['head'] from the frozen (16,48) HEAD_WEIGHTS but BLEND_WEIGHTS has no 'head' key, so members never include it. Activating it requires no retraining and no new data source.",
           "causality": "the frozen head is built by W070's own causal slot features; this lab only changes a blend weight; no future slot, no label in the factor",
           "label_source": "cpt_gifp_2026_return (retrospective diagnostics only)",
           "caveat": "offline proxy calibration_pass=false; rank-IC and quantile-membership-turnover DIRECTIONS only; no composite-score prediction",
           "weights": WEIGHTS, "variants": {}, "errors": {}}
    try:
        ns = load(path)
        if "head" in ns.get("BLEND_WEIGHTS", {}):
            rep["errors"]["setup"] = "parent already blends 'head'; check notebook"
        lab = label_frame()
        for w in WEIGHTS:
            key = "head_w%.2f" % w
            try:
                if w > 0:
                    ns["BLEND_WEIGHTS"]["head"] = w
                else:
                    ns["BLEND_WEIGHTS"].pop("head", None)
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
                print("VARIANT %-14s ic=%.6f icir=%.4f memb_to=%.5f rows=%d %.1fs"
                      % (key, ev["overall_rank_ic"], ev["mean_rank_ic_ir"],
                         ev["turnover_membership"], len(f), ev["seconds"]), flush=True)
            except Exception:
                rep["errors"][key] = traceback.format_exc()[-1500:]
                print("VARIANT %-14s ERROR" % key, flush=True)
        base = rep["variants"].get("head_w0.00")
        if base:
            rep["baseline"] = {"variant": "head_w0.00", **base}
            for k, v in rep["variants"].items():
                if base["overall_rank_ic"] and v["overall_rank_ic"] is not None:
                    v["d_ic_pct"] = 100.0 * (v["overall_rank_ic"] / base["overall_rank_ic"] - 1)
                if base["turnover_membership"] and v["turnover_membership"] is not None:
                    v["d_turnover_pct"] = 100.0 * (v["turnover_membership"] / base["turnover_membership"] - 1)
            ranked = sorted(((v["overall_rank_ic"], k) for k, v in rep["variants"].items()
                             if v["overall_rank_ic"] is not None), reverse=True)
            rep["best"] = {"variant": ranked[0][1], "overall_rank_ic": ranked[0][0]}
        rep["finished_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
    except Exception:
        rep["errors"]["fatal"] = traceback.format_exc()[-3000:]
    with open(OUT, "w", encoding="utf-8") as fh:
        json.dump(rep, fh, ensure_ascii=False, indent=1)
    print("WROTE", OUT, "best", rep.get("best"), "errors", sorted(rep["errors"]), flush=True)


if __name__ == "__main__":
    main()
