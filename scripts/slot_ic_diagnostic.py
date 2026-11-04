"""Slot-level IC diagnostic for a clean candidate, INSIDE the authorized studio.

Purpose: the DAILY 2026-11-05 research roadmap (section 8.7) names
"per-slot differentiated assembly" as the first NEW alpha-source direction.
Before changing any slot weight we need a diagnostic on the CURRENT clean
baseline (W070), not on the look-ahead-era W046 panel.

This is deliberately diagnostic, not predictive: it compares slots WITHIN one
candidate, so it does not suffer from the cross-structural extrapolation
failure recorded in experiments/W070-public-submission.json (proxy_postmortem).
It makes no claim about the composite score.

Only aggregate per-slot statistics leave the studio.

Usage (cloud terminal, cwd ~/work):
    python3 slot_ic_diagnostic.py round13_zr/W070.ipynb
    # writes slot_ic_diagnostic.json
"""
from __future__ import annotations

import json
import os
import sys
import time
import traceback

import numpy as np
import pandas as pd

DATASOURCES = {"bar1m": "cpt_gifp_2026_stock_bar1m"}
START = "2024-01-01 00:00:00"
END = "2024-03-29 23:59:59"
OUT = os.environ.get("SLOT_OUT", "slot_ic_diagnostic.json")


def load(nb_path):
    nb = json.loads(open(nb_path, encoding="utf-8").read())
    cells = [c for c in nb["cells"] if c.get("cell_type") == "code"]
    ns = {"__name__": "__main__"}
    for i, c in enumerate(cells):
        exec(compile("".join(c["source"]), "<cell%d>" % i, "exec"), ns)
    return ns


def label_frame():
    import dai
    lab = dai.query(
        "SELECT date, instrument, return_rate FROM cpt_gifp_2026_return",
        filters={"date": [START[:10], END[:10]]}).df()
    lab["date"] = pd.to_datetime(lab["date"])
    lab["instrument"] = lab["instrument"].astype(str)
    return lab[["date", "instrument", "return_rate"]].drop_duplicates(
        ["date", "instrument"])


def slot_stats(g):
    ics, rics, names = [], [], []
    for _, s in g.groupby("date", sort=True):
        if len(s) < 60:
            continue
        x = s["factor"].to_numpy(float)
        y = s["return_rate"].to_numpy(float)
        if np.std(x) < 1e-12 or np.std(y) < 1e-12:
            continue
        ics.append(float(np.corrcoef(x, y)[0, 1]))
        rx = pd.Series(x).rank(method="average").to_numpy()
        ry = pd.Series(y).rank(method="average").to_numpy()
        rics.append(float(np.corrcoef(rx, ry)[0, 1]))
        names.append(len(s))
    a, b = np.asarray(ics), np.asarray(rics)
    if len(a) < 2:
        return None
    return {
        "sections": int(len(a)),
        "mean_names": float(np.mean(names)) if names else None,
        "ic_mean": float(a.mean()),
        "ic_ir": float(a.mean() / (a.std() + 1e-12)),
        "rank_ic": float(b.mean()),
        "rank_ic_ir": float(b.mean() / (b.std() + 1e-12)),
    }


def main():
    path = sys.argv[1]
    rep = {"candidate": path, "window": [START, END],
           "started_at": time.strftime("%Y-%m-%d %H:%M:%S"),
           "purpose": "within-candidate per-slot diagnostic for assembly research",
           "label_source": "cpt_gifp_2026_return (retrospective evaluation only)",
           "slots": {}, "errors": {}}
    try:
        ns = load(path)
        t0 = time.time()
        f = ns["main"](DATASOURCES, START, END)
        rep["factor_seconds"] = round(time.time() - t0, 1)
        f = f[["date", "instrument", "factor"]].copy()
        f["date"] = pd.to_datetime(f["date"])
        f["instrument"] = f["instrument"].astype(str)
        lab = label_frame()
        d = f.merge(lab, on=["date", "instrument"], how="inner").dropna(
            subset=["factor", "return_rate"])
        d["slot"] = d["date"].dt.strftime("%H%M")
        rep["rows"] = int(len(d))
        rep["factor_rows"] = int(len(f))
        for slot, g in d.groupby("slot", sort=True):
            st = slot_stats(g)
            if st:
                rep["slots"][slot] = st
        ranked = sorted(rep["slots"].items(),
                        key=lambda kv: kv[1]["rank_ic"], reverse=True)
        rep["ranked_by_rank_ic"] = [{"slot": k, "rank_ic": v["rank_ic"],
                                     "rank_ic_ir": v["rank_ic_ir"]}
                                    for k, v in ranked]
        rep["finished_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
    except Exception:
        rep["errors"]["fatal"] = traceback.format_exc()[-3000:]
    with open(OUT, "w", encoding="utf-8") as fh:
        json.dump(rep, fh, ensure_ascii=False, indent=1)
    print("WROTE", OUT, "slots", len(rep["slots"]),
          "errors", sorted(rep["errors"]), flush=True)
    for row in rep.get("ranked_by_rank_ic", []):
        print("SLOT %s rank_ic=%.5f rank_ic_ir=%.4f"
              % (row["slot"], row["rank_ic"], row["rank_ic_ir"]), flush=True)


if __name__ == "__main__":
    main()
