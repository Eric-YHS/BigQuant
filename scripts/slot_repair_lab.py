"""Offline A/B for the 1130-slot repair source, INSIDE the authorized studio.

Background
----------
W070 (current clean baseline) already replaces the 1130 factor with the 1115
factor (REPAIR_SLOT / REPAIR_FROM appended cell), yet the per-slot diagnostic
(experiments/slot-ic-diagnostic-20261105.json) still finds 1130 to be the
weakest slot on the whole day (rank_ic 0.0271 vs 1500's 0.0899). That suggests
the signal decays sharply over 15 minutes.

Question answered here: does ANY alternative source that is available at or
before 11:30 produce a stronger 1130 section, and does it lift the all-slot
average rank IC? Sources strictly LATER than 1130 are never used: that would be
look-ahead. Every source below is an earlier slot of the SAME trading day.

This is a within-candidate, same-window, same-label comparison, so it does not
suffer from the cross-structural proxy failure recorded in
experiments/W070-public-submission.json. It is diagnostic only: no composite
score is predicted and no submission is justified by it.

Only aggregate per-slot statistics leave the studio.

Usage (cloud terminal, cwd ~/work):
    python3 slot_repair_lab.py round13_zr/W070.ipynb
    # writes slot_repair_lab.json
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
OUT = os.environ.get("REPAIR_OUT", "slot_repair_lab.json")
TARGET = "1130"

# All source slots are strictly earlier than 11:30 on the same trading day.
VARIANTS = {
    "baseline_current": {"1115": 1.0},
    "from_1115": {"1115": 1.0},
    "from_1100": {"1100": 1.0},
    "from_1045": {"1045": 1.0},
    "from_1030": {"1030": 1.0},
    "mix_1115_1100": {"1115": 0.5, "1100": 0.5},
    "mix_recent_0.7": {"1115": 0.7, "1100": 0.3},
    "mix_1115_1100_1030": {"1115": 1 / 3, "1100": 1 / 3, "1030": 1 / 3},
    "mean_morning": {"0945": 0.2, "1000": 0.2, "1015": 0.2,
                     "1030": 0.1, "1045": 0.1, "1100": 0.1, "1115": 0.1},
}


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
    all_ic = [v["rank_ic"] for v in per.values()]
    return {"per_slot": per,
            "overall_rank_ic": float(np.mean(all_ic)) if all_ic else None,
            "target": per.get(TARGET)}


def restandardise(f):
    g = f.groupby("date")["factor"]
    centre = g.transform("mean")
    scale = g.transform("std").replace(0.0, 1.0).fillna(1.0)
    f = f.copy()
    f["factor"] = (f["factor"] - centre) / scale
    return f


def apply_variant(base, weights):
    """Replace TARGET factor with a weighted mix of EARLIER same-day slots."""
    f = base.copy()
    f["day"] = f["date"].dt.normalize()
    f["slot"] = f["date"].dt.strftime("%H%M")
    src = f.loc[f["slot"].isin(weights),
                ["day", "instrument", "slot", "factor"]].copy()
    if src.empty:
        return None
    pivot = src.pivot_table(index=["day", "instrument"], columns="slot",
                            values="factor", aggfunc="first")
    cols = [c for c in weights if c in pivot.columns]
    if not cols:
        return None
    w = np.asarray([weights[c] for c in cols], dtype=float)
    w = w / w.sum()
    mixed = (pivot[cols].to_numpy(float) * w).sum(axis=1)
    # only keys where every requested column is present
    ok = pivot[cols].notna().all(axis=1).to_numpy()
    lookup = pd.Series(np.where(ok, mixed, np.nan), index=pivot.index)
    mask = f["slot"].eq(TARGET)
    keys = pd.MultiIndex.from_arrays(
        [f.loc[mask, "day"].to_numpy(), f.loc[mask, "instrument"].to_numpy()])
    vals = lookup.reindex(keys).to_numpy(float)
    new_factor = f["factor"].to_numpy(float).copy()
    idx = np.flatnonzero(mask.to_numpy())
    good = ~np.isnan(vals)
    new_factor[idx[good]] = vals[good]
    f["factor"] = new_factor
    f = f.drop(columns=["day", "slot"])
    return restandardise(f[["date", "instrument", "factor"]]), int(good.sum())


def main():
    path = sys.argv[1]
    rep = {"candidate": path, "window": [START, END],
           "started_at": time.strftime("%Y-%m-%d %H:%M:%S"),
           "target_slot": TARGET,
           "causality": "all replacement sources are strictly earlier same-day slots; no future slot is read",
           "label_source": "cpt_gifp_2026_return (retrospective evaluation only)",
           "variants": {}, "errors": {}}
    try:
        ns = load(path)
        t0 = time.time()
        f = ns["main"](DATASOURCES, START, END)
        rep["factor_seconds"] = round(time.time() - t0, 1)
        f = f[["date", "instrument", "factor"]].copy()
        f["date"] = pd.to_datetime(f["date"])
        f["instrument"] = f["instrument"].astype(str)
        base = f.sort_values(["date", "instrument"], kind="mergesort").reset_index(drop=True)
        lab = label_frame()
        rep["baseline"] = evaluate(base, lab)
        rep["factor_rows"] = int(len(base))
        for name, weights in VARIANTS.items():
            try:
                if name == "baseline_current":
                    continue
                got = apply_variant(base, weights)
                if got is None:
                    rep["errors"][name] = "no source columns available"
                    continue
                variant, replaced = got
                ev = evaluate(variant, lab)
                rep["variants"][name] = {
                    "weights": weights, "replaced_rows": replaced,
                    "target": ev["target"],
                    "overall_rank_ic": ev["overall_rank_ic"],
                    "delta_target_vs_baseline": (
                        ev["target"]["rank_ic"] - rep["baseline"]["target"]["rank_ic"]
                        if ev["target"] and rep["baseline"]["target"] else None),
                    "delta_overall_vs_baseline": (
                        ev["overall_rank_ic"] - rep["baseline"]["overall_rank_ic"]
                        if ev["overall_rank_ic"] is not None else None),
                }
                print("VARIANT %-24s target=%s overall=%s replaced=%d"
                      % (name,
                         round(ev["target"]["rank_ic"], 5) if ev["target"] else None,
                         round(ev["overall_rank_ic"], 5) if ev["overall_rank_ic"] else None,
                         replaced), flush=True)
            except Exception:
                rep["errors"][name] = traceback.format_exc()[-1200:]
        rep["finished_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
    except Exception:
        rep["errors"]["fatal"] = traceback.format_exc()[-3000:]
    with open(OUT, "w", encoding="utf-8") as fh:
        json.dump(rep, fh, ensure_ascii=False, indent=1)
    print("WROTE", OUT, "baseline_target",
          rep.get("baseline", {}).get("target"), "errors", sorted(rep["errors"]), flush=True)


if __name__ == "__main__":
    main()
