"""Feasibility study for a NEW feature dimension: cross-instrument peer returns.

Why
---
All 48 W070 features are single-name time-series / order-book statistics. None
uses information from OTHER instruments. Every post-processing axis has now been
closed with gains of at most ~1%, while rank 1 (0.998) vs us (0.872) needs a
different order of magnitude. Peer / industry spillover is a genuinely new,
still unexplored dimension.

Causality (strictly enforced)
-----------------------------
* Industry mapping comes ONLY from exposure snapshots strictly BEFORE the
  evaluation window (a static, slow-moving classification).
* Every peer signal at section t uses peer returns from section t-1 or earlier
  of the SAME trading day. No same-section, no later section, no next day.
* `return_rate` is used ONLY for retrospective diagnostics, never as a feature.
* The factor is evaluated inside the authorized studio; only aggregates leave.

Question: does a peer factor carry standalone rank IC, and does adding it to the
clean W070 factor improve all-slot rank IC? This is a FEASIBILITY study, not a
submission justification.

Usage (cloud terminal, cwd ~/work):
    python3 peer_lab.py round13_zr/W070.ipynb
    LAB_START=2024-04-01 LAB_END=2024-06-28 LAB_OUT=peer_lab_oos.json \
        python3 peer_lab.py round13_zr/W070.ipynb
"""
from __future__ import annotations

import json
import os
import sys
import time
import traceback

import numpy as np
import pandas as pd

from band_lab import evaluate, label_frame

DATASOURCES = {"bar1m": "cpt_gifp_2026_stock_bar1m"}
START = os.environ.get("LAB_START", "2024-01-01 00:00:00")
END = os.environ.get("LAB_END", "2024-03-29 23:59:59")
OUT = os.environ.get("LAB_OUT", "peer_lab.json")
BLEND_WS = [float(x) for x in os.environ.get("PEER_WS", "0.0,0.25,0.50,1.00").split(",")]
MIN_PEERS = 8


def load(nb_path):
    nb = json.loads(open(nb_path, encoding="utf-8").read())
    cells = [c for c in nb["cells"] if c.get("cell_type") == "code"]
    ns = {"__name__": "__main__"}
    for i, c in enumerate(cells):
        exec(compile("".join(c["source"]), "<cell%d>" % i, "exec"), ns)
    return ns


def static_industry():
    """Industry codes from snapshots strictly BEFORE the evaluation window."""
    import dai
    lo = (pd.Timestamp(START).normalize() - pd.Timedelta(days=20)).strftime("%Y-%m-%d")
    hi = (pd.Timestamp(START).normalize() - pd.Timedelta(days=1)).strftime("%Y-%m-%d")
    df = dai.query(
        "SELECT date, instrument, industry_level1_code FROM cpt_gifp_2026_exposure",
        filters={"date": [lo, hi]}).df()
    df["instrument"] = df["instrument"].astype(str)
    df = df.dropna(subset=["industry_level1_code"])
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values("date").drop_duplicates("instrument", keep="last")
    return df[["instrument", "industry_level1_code"]], {"window": [lo, hi], "names": int(len(df))}


def slot_prices(ns):
    import dai
    sql = ns["slot_price_sql"](DATASOURCES["bar1m"], START, END)
    df = dai.query(sql, filters={"date": [START, END]}).df()
    df["date"] = pd.to_datetime(df["date"])
    df["instrument"] = df["instrument"].astype(str)
    df["price"] = pd.to_numeric(df["price"], errors="coerce")
    return df.dropna(subset=["price"]).drop_duplicates(["date", "instrument"])


def build_peer_factor(ns, industry):
    px = slot_prices(ns)
    px = px.merge(industry, on="instrument", how="inner")
    px["day"] = px["date"].dt.normalize()
    px = px.sort_values(["instrument", "day", "date"], kind="mergesort").reset_index(drop=True)
    # return of the PREVIOUS slot of the same day and same instrument
    px["ret"] = px.groupby(["instrument", "day"], sort=False)["price"].pct_change()
    # leave-one-out peer mean return at the SAME section t
    g = px.groupby(["date", "industry_level1_code"], sort=False)["ret"]
    s = g.transform("sum")
    n = g.transform("count")
    with np.errstate(invalid="ignore", divide="ignore"):
        peer = (s - px["ret"]) / (n - 1)
    peer = peer.where(n >= MIN_PEERS + 1)
    px["peer_now"] = peer
    # STRICT LAG: at section t we may only use peer information from t-1 or earlier
    px["peer_lag1"] = px.groupby(["instrument", "day"], sort=False)["peer_now"].shift(1)
    px["peer_lag2"] = px.groupby(["instrument", "day"], sort=False)["peer_now"].shift(2)
    px["self_lag1"] = px.groupby(["instrument", "day"], sort=False)["ret"].shift(1)
    px["peer_minus_self"] = px["peer_lag1"] - px["self_lag1"]
    return px, {"price_rows": int(len(px)),
                "industry_names": int(industry.shape[0]),
                "peer_lag1_coverage": float(px["peer_lag1"].notna().mean())}


def zscore_by_date(f):
    g = f.groupby("date")["factor"]
    centre = g.transform("mean")
    scale = g.transform("std").replace(0.0, 1.0).fillna(1.0)
    f = f.copy()
    f["factor"] = (f["factor"] - centre) / scale
    return f


def variant_frame(px, column):
    f = px[["date", "instrument", column]].dropna().copy()
    f = f.rename(columns={column: "factor"})
    f = f.drop_duplicates(["date", "instrument"])
    return zscore_by_date(f)


def combine(base, peer, w):
    f = base[["date", "instrument", "factor"]].merge(
        peer[["date", "instrument", "factor"]].rename(columns={"factor": "peer"}),
        on=["date", "instrument"], how="inner")
    f["factor"] = f["factor"] + w * f["peer"]
    return zscore_by_date(f[["date", "instrument", "factor"]])


def main():
    path = sys.argv[1]
    rep = {"candidate": path, "window": [START, END],
           "started_at": time.strftime("%Y-%m-%d %H:%M:%S"),
           "causality": "static industry map from snapshots strictly before the window; peer signals use only section t-1 or earlier of the same day; return_rate used only for retrospective diagnostics",
           "label_source": "cpt_gifp_2026_return (retrospective only)",
           "caveat": "FEASIBILITY ONLY. Offline proxy calibration_pass=false; no composite-score prediction, no submission justified.",
           "blend_weights": BLEND_WS, "variants": {}, "errors": {}}
    try:
        ns = load(path)
        industry, meta = static_industry()
        rep["industry_source"] = meta
        px, pxmeta = build_peer_factor(ns, industry)
        rep["price_panel"] = pxmeta
        lab = label_frame()

        cols = {"peer_lag1": "peer_lag1", "peer_lag2": "peer_lag2",
                "peer_minus_self": "peer_minus_self", "self_reversal": "self_lag1"}
        peerframes = {}
        for name, col in cols.items():
            try:
                f = variant_frame(px, col if name != "self_reversal" else "self_lag1")
                if name == "self_reversal":
                    f["factor"] = -f["factor"]
                ev = evaluate(f, lab)
                rep["variants"][name] = ev
                peerframes[name] = f
                print("STANDALONE %-18s ic=%.6f icir=%.4f memb_to=%.5f rows=%d"
                      % (name, ev["overall_rank_ic"], ev["mean_rank_ic_ir"],
                         ev["turnover_membership"], len(f)), flush=True)
            except Exception:
                rep["errors"][name] = traceback.format_exc()[-1200:]

        t0 = time.time()
        base = ns["main"](DATASOURCES, START, END)
        base = base[["date", "instrument", "factor"]].copy()
        base["date"] = pd.to_datetime(base["date"])
        base["instrument"] = base["instrument"].astype(str)
        base = base.sort_values(["date", "instrument"], kind="mergesort").reset_index(drop=True)
        rep["base_seconds"] = round(time.time() - t0, 1)
        rep["variants"]["w070_base"] = evaluate(base, lab)
        print("BASE W070 ic=%.6f rows=%d %.1fs"
              % (rep["variants"]["w070_base"]["overall_rank_ic"], len(base),
                 rep["base_seconds"]), flush=True)

        pname = "peer_minus_self"
        if pname in peerframes:
            pf = peerframes[pname]
            merged = base[["date", "instrument", "factor"]].merge(
                pf[["date", "instrument", "factor"]].rename(columns={"factor": "peer"}),
                on=["date", "instrument"], how="inner")
            rep["base_peer_corr"] = float(merged["factor"].corr(merged["peer"]))
            for w in BLEND_WS:
                key = "w070_plus_%.2f" % w
                try:
                    ev = evaluate(combine(base, pf, w), lab)
                    rep["variants"][key] = ev
                    print("BLEND %-20s ic=%.6f icir=%.4f memb_to=%.5f"
                          % (key, ev["overall_rank_ic"], ev["mean_rank_ic_ir"],
                             ev["turnover_membership"]), flush=True)
                except Exception:
                    rep["errors"][key] = traceback.format_exc()[-1200:]
        rep["finished_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
    except Exception:
        rep["errors"]["fatal"] = traceback.format_exc()[-3000:]
    with open(OUT, "w", encoding="utf-8") as fh:
        json.dump(rep, fh, ensure_ascii=False, indent=1)
    print("WROTE", OUT, "errors", sorted(rep["errors"]), flush=True)


if __name__ == "__main__":
    main()
