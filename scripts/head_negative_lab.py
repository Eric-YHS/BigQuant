"""Offline A/B lab for signed weights on W070's frozen ``head`` signal.

This is a retrospective diagnostic only.  It loads an immutable notebook,
changes one blend coefficient, evaluates rank IC/ICIR and membership turnover,
and writes a JSON report.  It does not alter the notebook or submit anything.

Unlike ``head_lab.py``, zero and negative weights are applied literally.  The
older lab treated every non-positive value as the baseline and therefore could
not test an inverse-head hypothesis.

Usage in the authorized cloud workspace::

    HEAD_WS=-1,-0.75,-0.5,-0.25,0,0.25 \
      HEAD_OUT=head_negative_q1.json \
      LAB_START='2024-01-01 00:00:00' \
      LAB_END='2024-03-29 23:59:59' \
      python3 head_negative_lab.py round13_zr/W070.ipynb

Run the same immutable source over at least three independent windows before
considering a candidate.  This script is not a candidate entrypoint.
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
OUT = os.environ.get("HEAD_OUT", "head_negative_lab.json")
WEIGHTS = [float(x.strip()) for x in os.environ.get(
    "HEAD_WS", "-1.0,-0.75,-0.5,-0.25,0.0,0.25,0.5,1.0"
).split(",") if x.strip()]


def load(nb_path: str) -> dict:
    nb = json.loads(open(nb_path, encoding="utf-8").read())
    cells = [c for c in nb["cells"] if c.get("cell_type") == "code"]
    ns = {"__name__": "__main__"}
    for i, c in enumerate(cells):
        exec(compile("".join(c["source"]), "<cell%d>" % i, "exec"), ns)
    return ns


def main() -> None:
    if len(sys.argv) != 2:
        raise SystemExit("usage: python3 head_negative_lab.py <W070.ipynb>")
    path = sys.argv[1]
    rep = {
        "candidate": path,
        "window": [START, END],
        "started_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "weights": WEIGHTS,
        "variants": {},
        "errors": {},
        "purpose": "offline signed head-weight diagnostic; no submission",
        "causality": "uses W070's frozen causal factor and retrospective labels only in band_lab.evaluate",
    }
    try:
        ns = load(path)
        blend = ns.get("BLEND_WEIGHTS")
        if not isinstance(blend, dict):
            raise RuntimeError("W070 namespace has no BLEND_WEIGHTS dict")
        lab = label_frame()
        for w in WEIGHTS:
            key = "head_w%+.2f" % w
            try:
                # Apply the signed coefficient literally.  A negative value is
                # intentionally allowed for this retrospective hypothesis test.
                blend["head"] = float(w)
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
                print(
                    "VARIANT %-14s ic=%.6f icir=%.4f memb_to=%.5f rows=%d %.1fs"
                    % (
                        key,
                        ev["overall_rank_ic"],
                        ev["mean_rank_ic_ir"],
                        ev["turnover_membership"],
                        len(f),
                        ev["seconds"],
                    ),
                    flush=True,
                )
            except Exception:
                rep["errors"][key] = traceback.format_exc()[-2000:]
                print("VARIANT %-14s ERROR" % key, flush=True)
        base = rep["variants"].get("head_w+0.00")
        if base is None:
            base = rep["variants"].get("head_w0.00")
        if base:
            rep["baseline"] = {"variant": "head_w+0.00", **base}
            for k, v in rep["variants"].items():
                if base.get("overall_rank_ic") and v.get("overall_rank_ic") is not None:
                    v["d_ic_pct"] = 100.0 * (v["overall_rank_ic"] / base["overall_rank_ic"] - 1)
                if base.get("turnover_membership") and v.get("turnover_membership") is not None:
                    v["d_turnover_pct"] = 100.0 * (
                        v["turnover_membership"] / base["turnover_membership"] - 1
                    )
            ranked = sorted(
                (
                    (v["overall_rank_ic"], k)
                    for k, v in rep["variants"].items()
                    if v.get("overall_rank_ic") is not None
                ),
                reverse=True,
            )
            if ranked:
                rep["best"] = {"variant": ranked[0][1], "overall_rank_ic": ranked[0][0]}
        rep["finished_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
    except Exception:
        rep["errors"]["fatal"] = traceback.format_exc()[-3000:]
    with open(OUT, "w", encoding="utf-8") as fh:
        json.dump(rep, fh, ensure_ascii=False, indent=1)
    print("WROTE", OUT, "best", rep.get("best"), "errors", sorted(rep["errors"]), flush=True)


if __name__ == "__main__":
    main()
