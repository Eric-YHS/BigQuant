"""Offline A/B for the final causal intraday EWMA step of clean baseline W070.

Why this axis
-------------
W070's last cell applies a SINGLE global ``EWMA_ALPHA = 0.7`` along each
(instrument, day) slot chain, then re-standardises each cross-section. The
per-slot diagnostic (experiments/slot-ic-diagnostic-20261105.json) shows a
strong intraday IC gradient: 1130 rank_ic 0.0271 and 0945 0.0404 at the weak
end, 1430/1445/1500 0.0768/0.0828/0.0899 at the strong end. A uniform smoother
therefore mixes a strong fresh signal with weaker earlier ones at EVERY slot.

Question: does a per-slot alpha (still strictly causal: each slot uses only the
current and earlier slots of the same day) raise the all-slot average rank IC?
Also tested: resetting the EWMA chain at the lunch break so the afternoon no
longer inherits the morning state.

Method
------
Call W070's ``_ewma_inner_main`` once (the main BEFORE the EWMA cell) to obtain
the pre-EWMA factor, then re-implement the EWMA in this lab with arbitrary
alpha schedules. This avoids re-querying the market data for every variant.

All label use is RETROSPECTIVE diagnostics only, inside the authorized studio.
Only aggregate per-slot statistics leave the studio. No composite score is
predicted and no submission is justified by this report alone.

Usage (cloud terminal, cwd ~/work):
    python3 ewma_lab.py round13_zr/W070.ipynb
    LAB_START=2024-04-01 LAB_END=2024-06-28 LAB_OUT=ewma_lab_oos.json \
        python3 ewma_lab.py round13_zr/W070.ipynb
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
START = os.environ.get("LAB_START", "2024-01-01 00:00:00")
END = os.environ.get("LAB_END", "2024-03-29 23:59:59")
OUT = os.environ.get("LAB_OUT", "ewma_lab.json")

SLOTS = ("0945", "1000", "1015", "1030", "1045", "1100", "1115", "1130",
         "1315", "1330", "1345", "1400", "1415", "1430", "1445", "1500")

# Per-slot rank IC of the *current* W070 output, 2024Q1, from
# experiments/slot-ic-diagnostic-20261105.json. Used only to design alpha
# schedules; never used as a label or as a factor value.
SLOT_IC = {
    "0945": 0.04039, "1000": 0.05601, "1015": 0.05145, "1030": 0.06672,
    "1045": 0.06032, "1100": 0.07587, "1115": 0.06428, "1130": 0.02713,
    "1315": 0.06069, "1330": 0.06234, "1345": 0.05449, "1400": 0.04998,
    "1415": 0.06736, "1430": 0.07677, "1445": 0.08279, "1500": 0.08985,
}


def ramp(lo, hi):
    """Map slot IC linearly onto [lo, hi]; high-IC slots get `hi`."""
    vals = np.array([SLOT_IC[s] for s in SLOTS], dtype=float)
    z = (vals - vals.min()) / (vals.max() - vals.min())
    return {s: float(lo + (hi - lo) * t) for s, t in zip(SLOTS, z)}


def rev_ramp(lo, hi):
    return {s: float(lo + hi - v) for s, v in ramp(lo, hi).items()}


def build_variants():
    v = {}
    for a in (1.0, 0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3):
        v["uniform_%.2f" % a] = {"alpha": a, "reset": "day"}
    v["reset_noon_0.70"] = {"alpha": 0.7, "reset": "halfday"}
    v["reset_noon_1.00"] = {"alpha": 1.0, "reset": "halfday"}
    v["ramp_0.35_0.95"] = {"alpha": ramp(0.35, 0.95), "reset": "day"}
    v["ramp_0.20_1.00"] = {"alpha": ramp(0.20, 1.00), "reset": "day"}
    v["ramp_0.50_0.90"] = {"alpha": ramp(0.50, 0.90), "reset": "day"}
    v["revramp_0.35_0.95"] = {"alpha": rev_ramp(0.35, 0.95), "reset": "day"}
    v["ramp_0.35_0.95_noon"] = {"alpha": ramp(0.35, 0.95), "reset": "halfday"}
    v["ramp_0.20_1.00_noon"] = {"alpha": ramp(0.20, 1.00), "reset": "halfday"}
    v["tail_high_0.95"] = {
        "alpha": {**{s: 0.7 for s in SLOTS},
                  **{s: 0.95 for s in ("1415", "1430", "1445", "1500")}},
        "reset": "day"}
    v["weak_low_0.35"] = {
        "alpha": {**{s: 0.7 for s in SLOTS},
                  **{s: 0.35 for s in ("0945", "1130")}},
        "reset": "day"}
    return v


VARIANTS = build_variants()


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


def section_rank_ic(g):
    vals = []
    for _, s in g.groupby("date", sort=True):
        if len(s) < 60:
            continue
        x = s["factor"].to_numpy(float)
        y = s["return_rate"].to_numpy(float)
        if np.std(x) < 1e-12 or np.std(y) < 1e-12:
            continue
        rx = pd.Series(x).rank(method="average").to_numpy()
        ry = pd.Series(y).rank(method="average").to_numpy()
        vals.append(float(np.corrcoef(rx, ry)[0, 1]))
    a = np.asarray(vals)
    if len(a) < 2:
        return None
    return {"sections": int(len(a)), "rank_ic": float(a.mean()),
            "rank_ic_ir": float(a.mean() / (a.std() + 1e-12))}


def evaluate(f, lab):
    d = f.merge(lab, on=["date", "instrument"], how="inner").dropna(
        subset=["factor", "return_rate"]).copy()
    d["slot"] = d["date"].dt.strftime("%H%M")
    per = {}
    for slot, g in d.groupby("slot", sort=True):
        st = section_rank_ic(g)
        if st:
            per[slot] = st
    ics = [v["rank_ic"] for v in per.values()]
    irs = [v["rank_ic_ir"] for v in per.values()]
    return {"overall_rank_ic": float(np.mean(ics)) if ics else None,
            "mean_rank_ic_ir": float(np.mean(irs)) if irs else None,
            "per_slot": per}


def apply_ewma(base, alpha, reset):
    """Reproduce W070's final cell with a per-slot alpha and optional noon reset.

    Strictly causal: y_t = a_t*x_t + (1-a_t)*y_{t-1}, with y_0 = x_0 within
    each chain. No later slot is ever read.
    """
    f = base.copy()
    f["_day"] = f["date"].dt.normalize()
    f["_slot"] = f["date"].dt.strftime("%H%M")
    if reset == "halfday":
        f["_half"] = np.where(f["_slot"] < "1200", "AM", "PM")
        keys = ["instrument", "_day", "_half"]
    else:
        keys = ["instrument", "_day"]
    f = f.sort_values(keys + ["date"], kind="mergesort").reset_index(drop=True)
    x = f["factor"].to_numpy(float)
    if isinstance(alpha, dict):
        a = f["_slot"].map(alpha).fillna(0.7).to_numpy(float)
    else:
        a = np.full(len(f), float(alpha))
    out = np.empty_like(x)
    for idx in f.groupby(keys, sort=False).indices.values():
        y = x[idx[0]]
        out[idx[0]] = y
        for k in idx[1:]:
            y = a[k] * x[k] + (1.0 - a[k]) * y
            out[k] = y
    f["factor"] = out
    g = f.groupby("date")["factor"]
    centre = g.transform("mean")
    scale = g.transform("std").replace(0.0, 1.0).fillna(1.0)
    f["factor"] = (f["factor"] - centre) / scale
    return f[["date", "instrument", "factor"]]


def main():
    path = sys.argv[1]
    rep = {"candidate": path, "window": [START, END],
           "started_at": time.strftime("%Y-%m-%d %H:%M:%S"),
           "causality": "EWMA chains run forward in time within each day (or AM/PM half-day); every alpha applies only to the current and earlier slots; no future slot, no forward label in the factor",
           "label_source": "cpt_gifp_2026_return (retrospective evaluation only)",
           "method": "call W070 _ewma_inner_main once to get the pre-EWMA factor, then re-apply the EWMA with different alpha schedules",
           "alpha_schedules": {k: v for k, v in VARIANTS.items()},
           "variants": {}, "errors": {}}
    try:
        ns = load(path)
        inner = ns.get("_ewma_inner_main")
        if inner is None:
            raise RuntimeError("W070 has no _ewma_inner_main; notebook structure changed")
        t0 = time.time()
        pre = inner(DATASOURCES, START, END)
        rep["pre_ewma_seconds"] = round(time.time() - t0, 1)
        pre = pre[["date", "instrument", "factor"]].copy()
        pre["date"] = pd.to_datetime(pre["date"])
        pre["instrument"] = pre["instrument"].astype(str)
        base = pre.sort_values(["date", "instrument"], kind="mergesort").reset_index(drop=True)
        rep["pre_ewma_rows"] = int(len(base))
        lab = label_frame()
        for name, spec in VARIANTS.items():
            try:
                f = apply_ewma(base, spec["alpha"], spec["reset"])
                ev = evaluate(f, lab)
                rep["variants"][name] = {
                    "overall_rank_ic": ev["overall_rank_ic"],
                    "mean_rank_ic_ir": ev["mean_rank_ic_ir"],
                    "per_slot_rank_ic": {k: v["rank_ic"] for k, v in ev["per_slot"].items()},
                }
                print("VARIANT %-24s ic=%.6f icir=%.4f"
                      % (name, ev["overall_rank_ic"], ev["mean_rank_ic_ir"]), flush=True)
            except Exception:
                rep["errors"][name] = traceback.format_exc()[-1200:]
                print("VARIANT %-24s ERROR" % name, flush=True)
        ranked = sorted(((v["overall_rank_ic"], k) for k, v in rep["variants"].items()
                         if v["overall_rank_ic"] is not None), reverse=True)
        rep["ranked"] = [{"variant": k, "overall_rank_ic": ic} for ic, k in ranked]
        cur = rep["variants"].get("uniform_0.70", {}).get("overall_rank_ic")
        rep["baseline_uniform_0.70"] = cur
        if cur and ranked:
            rep["best"] = {"variant": ranked[0][1], "overall_rank_ic": ranked[0][0],
                           "delta_vs_baseline": ranked[0][0] - cur}
        rep["finished_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
    except Exception:
        rep["errors"]["fatal"] = traceback.format_exc()[-3000:]
    with open(OUT, "w", encoding="utf-8") as fh:
        json.dump(rep, fh, ensure_ascii=False, indent=1)
    print("WROTE", OUT, "best", rep.get("best"), "errors", sorted(rep["errors"]), flush=True)


if __name__ == "__main__":
    main()
