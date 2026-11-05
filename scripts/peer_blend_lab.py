"""Second-pass peer study: blend EVERY peer signal against a MATCHED control.

Why this exists
---------------
`peer_lab.py` Q1 found a real standalone signal (`peer_lag1` rank IC 0.038649)
but then blended only `peer_minus_self`, whose standalone IC is -0.002208
(i.e. noise). All blend weights made rank IC worse, which says nothing about
whether the *strong* peer signals help. It also compared blends against the
full-universe baseline (IC 0.061653) while the w=0 blend scored 0.062770 --
an inner-join coverage mismatch, so its deltas were not internally clean.

This lab fixes both problems:
  * every signal is blended at w = 0, 0.25, 0.50, 1.00;
  * each signal's deltas are measured against ITS OWN w=0 inner-join control;
  * base/peer cross-sectional correlation is recorded for every signal.

Causality (unchanged from peer_lab.py, strictly enforced)
---------------------------------------------------------
  * industry map from exposure snapshots strictly BEFORE the window;
  * peer section t uses section t-1 (or earlier) of the SAME trading day;
  * `return_rate` is retrospective diagnostics ONLY, never a feature;
  * all computation stays inside the authorized studio; only aggregates leave.

This is a FEASIBILITY study. Per the 2026-11-05 coupling discipline, no
single offline metric may justify a submission.

Usage (cloud terminal, cwd ~/work):
    python3 peer_blend_lab.py round13_zr/W070.ipynb
    LAB_START=2024-04-01 LAB_END=2024-06-28 LAB_OUT=peer_blend_lab_oos.json \
        python3 peer_blend_lab.py round13_zr/W070.ipynb
"""
from __future__ import annotations

import json
import os
import sys
import time
import traceback

import pandas as pd

from band_lab import evaluate, label_frame
from peer_lab import (build_peer_factor, static_industry, variant_frame,
                      zscore_by_date)

DATASOURCES = {"bar1m": "cpt_gifp_2026_stock_bar1m"}
START = os.environ.get("LAB_START", "2024-01-01 00:00:00")
END = os.environ.get("LAB_END", "2024-03-29 23:59:59")
OUT = os.environ.get("LAB_OUT", "peer_blend_lab.json")
WEIGHTS = [float(x) for x in os.environ.get(
    "PEER_BLEND_WS", "0.0,0.25,0.50,1.00").split(",")]
SIGNALS = ["peer_lag1", "peer_lag2", "peer_minus_self", "self_reversal"]


def load(nb_path):
    nb = json.loads(open(nb_path, encoding="utf-8").read())
    cells = [c for c in nb["cells"] if c.get("cell_type") == "code"]
    ns = {"__name__": "__main__"}
    for i, c in enumerate(cells):
        exec(compile("".join(c["source"]), "<cell%d>" % i, "exec"), ns)
    return ns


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
           "why": "peer_lab.py blended only the near-zero-IC signal and compared against an unmatched universe; this lab blends every signal against its own w=0 control",
           "causality": "static pre-window industry map; peer signals use section t-1 or earlier of the same day; return_rate retrospective diagnostics only",
           "label_source": "cpt_gifp_2026_return (retrospective only)",
           "caveat": "FEASIBILITY ONLY. Offline proxy calibration_pass=false; five metrics are coupled; no single metric may justify a submission.",
           "weights": WEIGHTS, "signals": {}, "errors": {}}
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
        for name in SIGNALS:
            try:
                f = variant_frame(px, cols[name])
                if name == "self_reversal":
                    f["factor"] = -f["factor"]
                peerframes[name] = f
                rep["signals"][name] = {"standalone": evaluate(f, lab), "blends": {}}
                s = rep["signals"][name]["standalone"]
                print("STANDALONE %-18s ic=%.6f icir=%.4f rows=%d"
                      % (name, s["overall_rank_ic"], s["mean_rank_ic_ir"], len(f)),
                      flush=True)
            except Exception:
                rep["errors"]["standalone_" + name] = traceback.format_exc()[-1200:]

        t0 = time.time()
        base = ns["main"](DATASOURCES, START, END)
        base = base[["date", "instrument", "factor"]].copy()
        base["date"] = pd.to_datetime(base["date"])
        base["instrument"] = base["instrument"].astype(str)
        base = base.sort_values(["date", "instrument"], kind="mergesort").reset_index(drop=True)
        rep["base_seconds"] = round(time.time() - t0, 1)
        rep["base_full_universe"] = evaluate(base, lab)
        print("BASE W070 ic=%.6f rows=%d %.1fs"
              % (rep["base_full_universe"]["overall_rank_ic"], len(base),
                 rep["base_seconds"]), flush=True)

        for name, pf in peerframes.items():
            merged = base[["date", "instrument", "factor"]].merge(
                pf[["date", "instrument", "factor"]].rename(columns={"factor": "peer"}),
                on=["date", "instrument"], how="inner")
            rep["signals"][name]["overlap_rows"] = int(len(merged))
            rep["signals"][name]["base_peer_corr"] = float(
                merged["factor"].corr(merged["peer"]))
            for w in WEIGHTS:
                key = "w%.2f" % w
                try:
                    ev = evaluate(combine(base, pf, w), lab)
                    rep["signals"][name]["blends"][key] = ev
                    print("BLEND %-18s %-6s ic=%.6f icir=%.4f memb_to=%.5f corr=%+.4f"
                          % (name, key, ev["overall_rank_ic"],
                             ev["mean_rank_ic_ir"], ev["turnover_membership"],
                             rep["signals"][name]["base_peer_corr"]), flush=True)
                except Exception:
                    rep["errors"]["blend_%s_%s" % (name, key)] = traceback.format_exc()[-1200:]
            ctrl = rep["signals"][name]["blends"].get("w0.00")
            if ctrl and ctrl["overall_rank_ic"]:
                for k, v in rep["signals"][name]["blends"].items():
                    if v["overall_rank_ic"] is not None:
                        v["d_ic_pct_vs_w0"] = 100.0 * (
                            v["overall_rank_ic"] / ctrl["overall_rank_ic"] - 1)
                    if ctrl["turnover_membership"] and v["turnover_membership"] is not None:
                        v["d_turnover_pct_vs_w0"] = 100.0 * (
                            v["turnover_membership"] / ctrl["turnover_membership"] - 1)
                ranked = sorted(
                    ((v["overall_rank_ic"], k)
                     for k, v in rep["signals"][name]["blends"].items()
                     if v["overall_rank_ic"] is not None), reverse=True)
                rep["signals"][name]["best"] = {
                    "variant": ranked[0][1], "overall_rank_ic": ranked[0][0]}
        rep["finished_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
    except Exception:
        rep["errors"]["fatal"] = traceback.format_exc()[-3000:]
    with open(OUT, "w", encoding="utf-8") as fh:
        json.dump(rep, fh, ensure_ascii=False, indent=1)
    print("WROTE", OUT, "errors", sorted(rep["errors"]), flush=True)


if __name__ == "__main__":
    main()
