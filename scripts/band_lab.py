"""Offline A/B for a CAUSAL no-trade band on the clean W070 baseline.

Background
----------
W057 (look-ahead era) had a 7th cell implementing a no-trade band: if a name's
new standardised score differs from its previous section by less than BAND,
reuse the previous value. Its official five metrics had turnover 0.5612 vs the
un-banded legacy baseline (~0.576), ranking essentially unchanged. The clean
W070 baseline DROPPED that cell, and W070's turnover is 0.5766 -- higher than
W057's. Since the composite score is turnover-dominated in every local gradient
fit we have, re-introducing this purely causal post-processing step on the clean
baseline is the highest-value remaining low-risk axis.

The band cell uses only ``out[i-1]`` (an earlier section of the same instrument),
so it contains NO future information. This lab never copies any W057 code that
touches exposure/return/label data.

Method
------
Call W070's ``_ewma_inner_main`` ONCE to obtain the pre-EWMA factor, then combine
it with ``ewma_lab.apply_ewma`` (alpha 0.70 = current baseline, 0.90 = best
in-sample alpha) and several band thresholds. Every variant is evaluated on the
same window, same candidate, same retrospective label.

IMPORTANT: the offline five-metric proxy has calibration_pass=false. Only the
DIRECTION of quantile-membership turnover and rank IC is trustworthy here;
neither Sharpe nor drawdown nor any composite score is predicted.

Usage (cloud terminal, cwd ~/work):
    python3 band_lab.py round13_zr/W070.ipynb
    LAB_START=2024-04-01 LAB_END=2024-06-28 LAB_OUT=band_lab_oos.json \
        python3 band_lab.py round13_zr/W070.ipynb
"""
from __future__ import annotations

import json
import os
import sys
import time
import traceback

import numpy as np
import pandas as pd

from ewma_lab import apply_ewma

DATASOURCES = {"bar1m": "cpt_gifp_2026_stock_bar1m"}
START = os.environ.get("LAB_START", "2024-01-01 00:00:00")
END = os.environ.get("LAB_END", "2024-03-29 23:59:59")
OUT = os.environ.get("LAB_OUT", "band_lab.json")
Q = 0.1  # decile portfolios, same as scripts/eval_five_metrics.py

BANDS = (0.0, 0.10, 0.20, 0.25, 0.35, 0.50, 0.75, 1.00)
# (name, ewma_alpha, ewma_reset, band_reset)
SPECS = [("alpha0.70", 0.70, "day", "chain"),
         ("alpha0.90", 0.90, "day", "chain"),
         ("alpha0.90_noon", 0.90, "halfday", "chain"),
         ("alpha0.70_dailyband", 0.70, "day", "daily")]

# Optional narrowing for out-of-sample confirmation runs.
if os.environ.get("LAB_ONLY"):
    _keep = set(os.environ["LAB_ONLY"].split(","))
    SPECS = [s for s in SPECS if s[0] in _keep]
if os.environ.get("LAB_BANDS"):
    BANDS = tuple(float(x) for x in os.environ["LAB_BANDS"].split(","))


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


def apply_band(frame, band, reset="chain"):
    """W057's no-trade band, reproduced on a standardised factor panel.

    Strictly causal: out[i] may only reuse out[i-1] for the same instrument.
    ``reset='daily'`` additionally breaks the chain at each trading day so the
    band cannot freeze a name across sessions.
    """
    f = frame[["date", "instrument", "factor"]].copy()
    f = f.sort_values(["instrument", "date"], kind="mergesort").reset_index(drop=True)
    values = f["factor"].to_numpy(float)
    instruments = f["instrument"].to_numpy()
    if reset == "daily":
        days = f["date"].dt.normalize().to_numpy()
    else:
        days = None
    if not np.isfinite(values).all():
        raise ValueError("Band input must be finite")
    out = values.copy()
    previous = np.nan
    last = None
    last_day = None
    frozen = 0
    for i in range(len(values)):
        name = instruments[i]
        if name != last or (days is not None and days[i] != last_day):
            previous = np.nan
            last = name
        if band > 0 and np.isfinite(previous) and abs(values[i] - previous) < float(band):
            out[i] = previous
            frozen += 1
        previous = out[i]
        if days is not None:
            last_day = days[i]
    f["factor"] = out
    g = f.groupby("date")["factor"]
    centre = g.transform("mean")
    scale = g.transform("std").replace(0.0, 1.0).fillna(1.0)
    f["factor"] = (f["factor"] - centre) / scale
    f = f.sort_values(["date", "instrument"], kind="mergesort").reset_index(drop=True)
    return f[["date", "instrument", "factor"]], frozen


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

    # quantile-membership turnover (the proxy whose DIRECTION matched W064->W066)
    tops, bottoms = [], []
    for _, s in d.groupby("date", sort=True):
        order = s.sort_values("factor", kind="mergesort")["instrument"].to_numpy()
        k = max(int(round(Q * len(order))), 1)
        bottoms.append(set(order[:k]))
        tops.append(set(order[-k:]))
    num = den = 0
    for i in range(1, len(tops)):
        for prev, cur in ((tops[i - 1], tops[i]), (bottoms[i - 1], bottoms[i])):
            num += len(prev ^ cur)
            den += len(prev | cur)
    membership = float(num / den) if den else None

    o = d.sort_values(["instrument", "date"], kind="mergesort").copy()
    gz = o.groupby("date")["factor"]
    o["z"] = (o["factor"] - gz.transform("mean")) / gz.transform("std").replace(0, np.nan)
    inst = o["instrument"].to_numpy()
    z = o["z"].to_numpy(float)
    same = inst[1:] == inst[:-1]
    delta = np.abs(z[1:] - z[:-1])[same]
    return {"overall_rank_ic": float(np.mean(ics)) if ics else None,
            "mean_rank_ic_ir": float(np.mean(irs)) if irs else None,
            "turnover_membership": membership,
            "turnover_mean_abs_dz": float(np.nanmean(delta)) if len(delta) else None}


def main():
    path = sys.argv[1]
    rep = {"candidate": path, "window": [START, END],
           "started_at": time.strftime("%Y-%m-%d %H:%M:%S"),
           "causality": "band reuses only the immediately preceding section of the same instrument; EWMA chains run forward in time; no future slot, no forward label in the factor",
           "label_source": "cpt_gifp_2026_return (retrospective diagnostics only)",
           "caveat": "offline proxy calibration_pass=false; only rank-IC and quantile-membership-turnover DIRECTIONS are usable; no composite-score prediction",
           "bands": list(BANDS), "specs": [s[0] for s in SPECS],
           "variants": {}, "errors": {}}
    try:
        ns = load(path)
        inner = ns.get("_ewma_inner_main")
        if inner is None:
            raise RuntimeError("W070 has no _ewma_inner_main")
        t0 = time.time()
        pre = inner(DATASOURCES, START, END)
        rep["pre_ewma_seconds"] = round(time.time() - t0, 1)
        pre = pre[["date", "instrument", "factor"]].copy()
        pre["date"] = pd.to_datetime(pre["date"])
        pre["instrument"] = pre["instrument"].astype(str)
        base = pre.sort_values(["date", "instrument"], kind="mergesort").reset_index(drop=True)
        rep["pre_ewma_rows"] = int(len(base))
        lab = label_frame()
        ewma_cache = {}
        for name, alpha, ereset, breset in SPECS:
            if name not in ewma_cache:
                ewma_cache[name] = apply_ewma(base, alpha, ereset)
            ewframe = ewma_cache[name]
            for band in BANDS:
                key = "%s__band%.2f" % (name, band)
                try:
                    f, frozen = apply_band(ewframe, band, breset)
                    ev = evaluate(f, lab)
                    ev["frozen_rows"] = frozen
                    rep["variants"][key] = ev
                    fmt = lambda v, n: (("%." + str(n) + "f") % v) if v is not None else "NA"
                    print("VARIANT %-32s ic=%s icir=%s memb_to=%s frozen=%d(%.1f%%)"
                          % (key, fmt(ev["overall_rank_ic"], 6),
                             fmt(ev["mean_rank_ic_ir"], 4),
                             fmt(ev["turnover_membership"], 5), frozen,
                             100.0 * frozen / max(len(f), 1)), flush=True)
                except Exception:
                    rep["errors"][key] = traceback.format_exc()[-1200:]
                    print("VARIANT %-32s ERROR" % key, flush=True)
        bkey = "alpha0.70__band0.00"
        if bkey in rep["variants"]:
            b = rep["variants"][bkey]
            rep["baseline"] = {"variant": bkey, **b}
            for k, v in rep["variants"].items():
                if b["overall_rank_ic"] and v["overall_rank_ic"] is not None:
                    v["d_ic_pct"] = 100.0 * (v["overall_rank_ic"] / b["overall_rank_ic"] - 1)
                if b["turnover_membership"] and v["turnover_membership"] is not None:
                    v["d_turnover_pct"] = 100.0 * (v["turnover_membership"] / b["turnover_membership"] - 1)
            # Pareto-style shortlist: turnover down AND rank IC not materially worse
            good = sorted(
                ((v["d_turnover_pct"], k, v) for k, v in rep["variants"].items()
                 if "d_turnover_pct" in v and v["d_turnover_pct"] < -1.0
                 and v.get("d_ic_pct", -99) > -2.0),
                key=lambda t: t[0])
            rep["shortlist_lower_turnover"] = [
                {"variant": k, "d_turnover_pct": dt, "d_ic_pct": v.get("d_ic_pct")}
                for dt, k, v in good]
        rep["finished_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
    except Exception:
        rep["errors"]["fatal"] = traceback.format_exc()[-3000:]
    with open(OUT, "w", encoding="utf-8") as fh:
        json.dump(rep, fh, ensure_ascii=False, indent=1)
    print("WROTE", OUT, "baseline", rep.get("baseline", {}).get("overall_rank_ic"),
          "shortlist", len(rep.get("shortlist_lower_turnover", [])),
          "errors", sorted(rep["errors"]), flush=True)


if __name__ == "__main__":
    main()
