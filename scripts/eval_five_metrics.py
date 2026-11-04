"""Offline five-metric proxy for clean candidates, INSIDE the authorized studio.

Why this exists
---------------
The platform only reveals ic_mean / ic_ir / sharpe_ratio / turnover /
max_drawdown after a submission is spent. With 5 slots/day and a composite-score
batch that can stall for hours, screening candidates offline is the only way to
avoid burning quota on directions we can already reject.

Method
------
* Execute each candidate's ``main(DATASOURCES, start, end)`` in the authorized
  studio (same loader as validate_candidate_runtime.py). No raw market data or
  individual factor rows leave the studio; only aggregate statistics are written.
* Join the factor to the authorized ``cpt_gifp_2026_return.return_rate`` label.
  This is retrospective evaluation only (allowed by AGENTS.md line 9) -- the
  label is NEVER used as a feature inside any candidate.
* Reproduce the five platform metrics as closely as we can:
    - per-section Pearson IC / IC_IR
    - per-section rank (Spearman) IC / IC_IR  (the platform IC tracks rank IC)
    - decile long-short Sharpe / max drawdown
    - turnover as mean |delta z| between adjacent sections, AND as quantile
      membership turnover (W056/W057 showed the platform is closer to the latter)
* Calibrate by checking that proxy(W064) -> proxy(W066) moves in the same
  direction as the official W064 -> W066 metrics. If it does not, the proxy is
  NOT used for decisions.

Usage (cloud terminal, cwd ~/work):
    python3 eval_five_metrics.py round13_zr/W064.ipynb round13_zr/W066.ipynb \
        round13_zr/W070.ipynb
    # writes five_metrics_proxy.json in ~/work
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
START = "2024-01-02 00:00:00"
END = "2024-01-31 23:59:59"
# The studio files API refuses to overwrite, so each rerun gets a fresh name.
OUT = os.environ.get("PROXY_OUT", "five_metrics_proxy.json")
Q = 0.2


def load(nb_path):
    nb = json.loads(open(nb_path, encoding="utf-8").read())
    cells = [c for c in nb["cells"] if c.get("cell_type") == "code"]
    ns = {"__name__": "__main__"}
    for i, c in enumerate(cells):
        exec(compile("".join(c["source"]), "<cell%d>" % i, "exec"), ns)
    return ns


def factor_frame(ns):
    t0 = time.time()
    f = ns["main"](DATASOURCES, START, END)
    f = f[["date", "instrument", "factor"]].copy()
    f["date"] = pd.to_datetime(f["date"])
    f["instrument"] = f["instrument"].astype(str)
    return f, round(time.time() - t0, 1)


def label_frame():
    import dai
    lab = dai.query(
        "SELECT date, instrument, return_rate FROM cpt_gifp_2026_return",
        filters={"date": [START[:10], END[:10]]}).df()
    lab["date"] = pd.to_datetime(lab["date"])
    lab["instrument"] = lab["instrument"].astype(str)
    return lab[["date", "instrument", "return_rate"]].drop_duplicates(
        ["date", "instrument"])


def section_ic(d):
    ics, ranks = [], []
    for _, g in d.groupby("date", sort=True):
        if len(g) < 60:
            continue
        x = g["factor"].to_numpy(float)
        y = g["return_rate"].to_numpy(float)
        if np.std(x) < 1e-12 or np.std(y) < 1e-12:
            continue
        ics.append(float(np.corrcoef(x, y)[0, 1]))
        rx = pd.Series(x).rank(method="average").to_numpy()
        ry = pd.Series(y).rank(method="average").to_numpy()
        ranks.append(float(np.corrcoef(rx, ry)[0, 1]))
    a = np.asarray(ics)
    b = np.asarray(ranks)
    return {
        "ic_mean": float(a.mean()),
        "ic_ir": float(a.mean() / (a.std() + 1e-12)),
        "rank_ic": float(b.mean()),
        "rank_ic_ir": float(b.mean() / (b.std() + 1e-12)),
        "sections": int(len(a)),
    }


def pnl_stats(d):
    rows = []
    for dt, g in d.groupby("date", sort=True):
        hi = g["factor"].quantile(1 - Q)
        lo = g["factor"].quantile(Q)
        up = g.loc[g["factor"] >= hi, "return_rate"]
        dn = g.loc[g["factor"] <= lo, "return_rate"]
        if len(up) >= 10 and len(dn) >= 10:
            rows.append((pd.Timestamp(dt), float(up.mean() - dn.mean())))
    p = np.asarray([r[1] for r in rows])
    if len(p) < 2:
        return {"sharpe": None, "mdd": None,
                "sharpe_daily": None, "mdd_daily": None}
    cum = np.cumsum(p)
    out = {
        "sharpe": float(p.mean() / (p.std() + 1e-12) * np.sqrt(242 * 16)),
        "mdd": float(np.max(np.maximum.accumulate(cum) - cum)),
    }
    # Platform portfolios are settled daily, not per 15-minute section. Aggregate
    # the section PnL to trading days before building the equity curve. This is a
    # modelling correction with an independent rationale (not a fit to W064->W066):
    # per-section accumulation injects intraday noise into the drawdown path.
    s = pd.Series(p, index=pd.DatetimeIndex([r[0] for r in rows]))
    daily = s.groupby(s.index.normalize()).sum().to_numpy(float)
    if len(daily) >= 2:
        cd = np.cumsum(daily)
        out["sharpe_daily"] = float(daily.mean() / (daily.std() + 1e-12) * np.sqrt(242))
        out["mdd_daily"] = float(np.max(np.maximum.accumulate(cd) - cd))
        out["daily_sections"] = int(len(daily))
    else:
        out["sharpe_daily"] = None
        out["mdd_daily"] = None
    return out


def turnover_stats(d):
    o = d.sort_values(["instrument", "date"], kind="mergesort").copy()
    g = o.groupby("date")["factor"]
    o["z"] = (o["factor"] - g.transform("mean")) / g.transform("std").replace(0, np.nan)
    inst = o["instrument"].to_numpy()
    z = o["z"].to_numpy(float)
    same = inst[1:] == inst[:-1]
    delta = np.abs(z[1:] - z[:-1])[same]
    mean_abs = float(np.nanmean(delta)) if len(delta) else None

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
    return {"turnover_mean_abs_dz": mean_abs,
            "turnover_membership": float(num / den) if den else None}


def evaluate(path, lab):
    ns = load(path)
    f, seconds = factor_frame(ns)
    d = f.merge(lab, on=["date", "instrument"], how="inner")
    d = d.dropna(subset=["factor", "return_rate"])
    out = {"rows": int(len(d)), "factor_rows": int(len(f)),
           "sections": int(d["date"].nunique()), "seconds": seconds}
    out.update(section_ic(d))
    out.update(pnl_stats(d))
    out.update(turnover_stats(d))
    print("EVAL", path, json.dumps(out, ensure_ascii=False), flush=True)
    return out


def main():
    paths = sys.argv[1:]
    rep = {"purpose": "offline five-metric proxy; calibrate on W064->W066 before use",
           "window": [START, END], "started_at": time.strftime("%Y-%m-%d %H:%M:%S"),
           "label_source": "cpt_gifp_2026_return (retrospective evaluation only)",
           "official_w064": {"ic_mean": 0.04611704285853935,
                             "ic_ir": 0.7768688005756547,
                             "turnover": 0.5638789505068574,
                             "max_drawdown": 0.08914229124881945,
                             "sharpe_ratio": 28.391801714536907},
           "official_w066": {"ic_mean": 0.04270340499286602,
                             "ic_ir": 0.7561980543796343,
                             "turnover": 0.5374879804568726,
                             "max_drawdown": 0.06852442018611582,
                             "sharpe_ratio": 27.627060522355144},
           "results": {}, "errors": {}}
    try:
        lab = label_frame()
        rep["label_rows"] = int(len(lab))
        for p in paths:
            try:
                rep["results"][p.split("/")[-1]] = evaluate(p, lab)
            except Exception:
                rep["errors"][p] = traceback.format_exc()[-1500:]
                print("ERROR", p, rep["errors"][p], flush=True)
        rep["finished_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
    except Exception:
        rep["fatal"] = traceback.format_exc()[-3000:]
    with open(OUT, "w", encoding="utf-8") as fh:
        json.dump(rep, fh, ensure_ascii=False, indent=1)
    print("WROTE", OUT, "ok", sorted(rep["results"]), "errors", sorted(rep["errors"]), flush=True)


if __name__ == "__main__":
    main()
