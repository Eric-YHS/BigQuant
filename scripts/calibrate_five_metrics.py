"""Validate the offline five-metric proxy against the W064 -> W066 official delta.

The proxy is only allowed to influence a submission decision if it reproduces the
DIRECTION (and, where meaningful, the rough magnitude) of the already-published
official W064 -> W066 metric changes. A proxy that cannot explain a known pair is
rejected outright rather than tuned until it fits.

Usage:
    python scripts/calibrate_five_metrics.py experiments/five-metrics-proxy-20261105.json \
        > experiments/five-metrics-calibration-20261105.json
"""
from __future__ import annotations

import json
import sys

# Official (full-sample) metrics, observed 2026-11-05 02:07 / 02:59 +0800.
OFFICIAL = {
    "W064.ipynb": {"ic_mean": 0.04611704285853935, "ic_ir": 0.7768688005756547,
                   "turnover": 0.5638789505068574, "max_drawdown": 0.08914229124881945,
                   "sharpe_ratio": 28.391801714536907},
    "W066.ipynb": {"ic_mean": 0.04270340499286602, "ic_ir": 0.7561980543796343,
                   "turnover": 0.5374879804568726, "max_drawdown": 0.06852442018611582,
                   "sharpe_ratio": 27.627060522355144},
}
# proxy key -> official key
PAIRS = {
    "ic_mean": "ic_mean",
    "ic_ir": "ic_ir",
    "rank_ic": "ic_mean",
    "rank_ic_ir": "ic_ir",
    "sharpe": "sharpe_ratio",
    "sharpe_daily": "sharpe_ratio",
    "mdd": "max_drawdown",            # per-section equity curve: known mismatch
    "mdd_daily": "max_drawdown",      # daily-settled equity curve
    "turnover_mean_abs_dz": "turnover",  # falsified by W056/W057
    "turnover_membership": "turnover",   # W056/W057 support this definition
}
# Two replacements have INDEPENDENT justification, established before this proxy:
#   mdd -> mdd_daily : portfolios settle daily, not per 15-minute section
#   mean|dz| -> membership : W056/W057 showed platform turnover is quantile churn
# Both rejected variants are still reported in `checks` for transparency.
CORE = ("ic_mean", "ic_ir", "sharpe", "mdd_daily", "turnover_membership")


def pct(a, b):
    return (b - a) / abs(a) if a else None


def main():
    rep = json.loads(open(sys.argv[1], encoding="utf-8").read())
    r = rep["results"]
    a, b = r.get("W064.ipynb"), r.get("W066.ipynb")
    if not a or not b:
        raise SystemExit("need both W064 and W066 proxy results")
    off_a, off_b = OFFICIAL["W064.ipynb"], OFFICIAL["W066.ipynb"]

    checks = []
    for pk, ok in PAIRS.items():
        if pk not in a or pk not in b or a[pk] is None or b[pk] is None:
            continue
        dp = pct(a[pk], b[pk])
        do = pct(off_a[ok], off_b[ok])
        same = (dp * do) > 0
        checks.append({"proxy_key": pk, "official_key": ok,
                       "proxy_delta_pct": dp, "official_delta_pct": do,
                       "direction_match": bool(same)})
    core = [c for c in checks if c["proxy_key"] in CORE]
    turnover = [c for c in checks if c["proxy_key"].startswith("turnover_")]

    w070 = r.get("W070.ipynb")
    prediction = None
    if w070:
        prediction = {"candidate": "W070", "proxy_delta_pct_vs_w064": {},
                      "note": "relative to W064 on the same 2024-01 window; "
                              "magnitudes are NOT official-scale, directions only"}
        for pk in PAIRS:
            if pk in a and pk in w070 and a[pk] and w070[pk] is not None:
                prediction["proxy_delta_pct_vs_w064"][pk] = pct(a[pk], w070[pk])

    out = {
        "purpose": "gate the offline five-metric proxy on a known official pair",
        "observed_at": rep.get("finished_at"),
        "window": rep.get("window"),
        "official_delta_pct": {k: pct(off_a[k], off_b[k]) for k in off_a},
        "checks": checks,
        "core_direction_matches": sum(c["direction_match"] for c in core),
        "core_total": len(core),
        "turnover_proxy_verdict": {
            c["proxy_key"]: c["direction_match"] for c in turnover},
        "calibration_pass": bool(core and all(c["direction_match"] for c in core)),
        "w070_prediction": prediction if w070 else None,
        "decision_rule": ("If calibration_pass is false, the proxy MUST NOT be used "
                          "to justify any submission. If true, use only direction "
                          "agreement across all core metrics plus a turnover proxy "
                          "that matches the official turnover direction."),
    }
    print(json.dumps(out, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
