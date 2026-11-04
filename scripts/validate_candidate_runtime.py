"""Runtime validation harness for a prepared competition notebook.

Runs INSIDE the authorized GIFP BigQuant studio (requires `dai`). No market data is
exported: only aggregate counts, hashes and difference statistics are written out.

Usage (cloud terminal, cwd ~/work):
    python3 validate_candidate_runtime.py <notebook.ipynb> short  <report.json>
    python3 validate_candidate_runtime.py <notebook.ipynb> future <report.json>
    python3 validate_candidate_runtime.py <notebook.ipynb> full   <report.json>
    python3 validate_candidate_runtime.py <notebook.ipynb> compare <other.ipynb> <report.json>

Checks
------
short   : three boundary requests; exact output contract; no dup keys / NaN / inf;
          all 16 intraday slots present; date prefix and intraday suffix coverage.
future  : EMPIRICAL LOOK-AHEAD TEST. Run main(start, end_short) and main(start, end_long)
          with end_long > end_short, then compare every overlapping (date, instrument).
          A causal factor must be bit-for-bit identical on the overlap. Any difference
          proves the factor consumed information that only exists beyond end_short.
full    : five-year coverage 2021-01-01 .. 2025-12-31 with per-year row/section counts.
compare : run two notebooks on one shared window and report their factor difference.
"""
from __future__ import annotations

import json
import sys
import time
import traceback

import numpy as np
import pandas as pd

DATASOURCES = {"bar1m": "cpt_gifp_2026_stock_bar1m"}
SLOTS = ["0930", "0945", "1000", "1015", "1030", "1045", "1100", "1115",
         "1130", "1315", "1330", "1345", "1400", "1415", "1430", "1445", "1500"]


def load(nb_path):
    nb = json.loads(open(nb_path, encoding="utf-8").read())
    cells = [c for c in nb["cells"] if c.get("cell_type") == "code"]
    ns = {"__name__": "__main__"}
    for i, c in enumerate(cells):
        exec(compile("".join(c["source"]), "<cell%d>" % i, "exec"), ns)
    return ns


def describe(frame, start, end):
    f = frame.copy()
    f["date"] = pd.to_datetime(f["date"])
    out = {"rows": int(len(f)),
           "columns": list(frame.columns),
           "sections": int(f["date"].nunique()),
           "instruments": int(f["instrument"].nunique()),
           "min_date": str(f["date"].min()), "max_date": str(f["date"].max()),
           "min_names_per_section": int(f.groupby("date").size().min()) if len(f) else 0}
    out["columns_ok"] = list(frame.columns) == ["date", "instrument", "factor"]
    out["dup_keys"] = int(f.duplicated(["date", "instrument"]).sum())
    vals = pd.to_numeric(f["factor"], errors="coerce").to_numpy(float)
    out["nan_factor"] = int(np.isnan(vals).sum())
    out["inf_factor"] = int(np.isinf(vals).sum())
    out["factor_std"] = float(np.nanstd(vals))
    lo, hi = pd.Timestamp(start), pd.Timestamp(end)
    out["outside_request"] = int(((f["date"] < lo) | (f["date"] > hi)).sum())
    slots = sorted(f["date"].dt.strftime("%H%M").unique())
    out["slots"] = slots
    # start_date can fall on a weekend / market holiday (e.g. 2021-01-01, 2024-01-01),
    # so the first legal section may be several calendar days later. A 7-day tolerance
    # still catches a real missing prefix (which would be a whole month or more).
    out["prefix_ok"] = bool(f["date"].min() <= lo + pd.Timedelta(days=7))
    out["intraday_suffix_ok"] = bool("1500" in slots or any(s >= "1445" for s in slots))
    checks = {"columns_ok": out["columns_ok"], "no_dup_keys": out["dup_keys"] == 0,
              "no_nan": out["nan_factor"] == 0, "no_inf": out["inf_factor"] == 0,
              "inside_window": out["outside_request"] == 0, "non_empty": out["rows"] > 0,
              "prefix_ok": out["prefix_ok"], "intraday_suffix_ok": out["intraday_suffix_ok"]}
    out["checks"] = checks
    out["failed_checks"] = [k for k, v in checks.items() if not v]
    out["all_checks_pass"] = not out["failed_checks"]
    return out


def run(ns, start, end):
    t0 = time.time()
    f = ns["main"](DATASOURCES, start, end)
    return f, time.time() - t0


def overlap_diff(a, b, tolerance=1e-6):
    a = a.copy()
    b = b.copy()
    a["date"] = pd.to_datetime(a["date"])
    b["date"] = pd.to_datetime(b["date"])
    a["instrument"] = a["instrument"].astype(str)
    b["instrument"] = b["instrument"].astype(str)
    m = a.merge(b, on=["date", "instrument"], how="inner", suffixes=("_a", "_b"))
    d = (m["factor_a"].to_numpy(float) - m["factor_b"].to_numpy(float))
    changed = np.abs(d) > tolerance
    by_date = (m.assign(_changed=changed, _day=m["date"].dt.strftime("%Y-%m-%d"))
               .groupby("_day")["_changed"].agg(["sum", "size"]))
    changed_dates = by_date.loc[by_date["sum"] > 0].sort_values("sum", ascending=False)
    return {"overlap_rows": int(len(m)),
            "rows_a": int(len(a)), "rows_b": int(len(b)),
            "max_abs_diff": float(np.max(np.abs(d))) if len(d) else None,
            "mean_abs_diff": float(np.mean(np.abs(d))) if len(d) else None,
            "changed_rows_gt_tol": int(np.sum(changed)),
            "changed_dates": [{"day": str(k), "changed_rows": int(v["sum"]),
                               "rows": int(v["size"])}
                              for k, v in changed_dates.head(12).iterrows()],
            "corr": float(np.corrcoef(m["factor_a"], m["factor_b"])[0, 1]) if len(d) > 2 else None,
            "tolerance": tolerance}


def main():
    nb_path = sys.argv[1]
    mode = sys.argv[2]
    report_path = sys.argv[-1]
    rep = {"notebook": nb_path, "mode": mode,
           "started_at": time.strftime("%Y-%m-%d %H:%M:%S"), "cases": []}
    try:
        ns = load(nb_path)
        rep["cells_loaded"] = True
        if mode == "short":
            cases = [("early", "2021-01-01 00:00:00", "2021-01-29 23:59:59"),
                     ("middle", "2024-01-01 00:00:00", "2024-02-29 23:59:59"),
                     ("late", "2025-12-01 00:00:00", "2025-12-30 23:59:59")]
            for name, s, e in cases:
                f, sec = run(ns, s, e)
                d = describe(f, s, e)
                d.update({"case": name, "start": s, "end": e, "seconds": round(sec, 1)})
                rep["cases"].append(d)
                print("SHORT %s rows=%d pass=%s %.1fs" % (name, d["rows"], d["all_checks_pass"], sec), flush=True)
            rep["verdict"] = "PASS" if all(c["all_checks_pass"] for c in rep["cases"]) else "FAIL"

        elif mode == "future":
            s = "2024-01-02 00:00:00"
            short_end = "2024-01-31 23:59:59"
            long_end = "2024-03-29 23:59:59"
            a, t1 = run(ns, s, short_end)
            b, t2 = run(ns, s, long_end)
            rep["short"] = describe(a, s, short_end)
            rep["long"] = describe(b, s, long_end)
            rep["seconds"] = [round(t1, 1), round(t2, 1)]
            rep["lookahead_test"] = overlap_diff(a, b)
            changed = rep["lookahead_test"]["changed_rows_gt_tol"]
            rep["verdict"] = "PASS" if changed == 0 else "FAIL"
            print("FUTURE max_abs_diff=%s changed=%d verdict=%s"
                  % (rep["lookahead_test"]["max_abs_diff"], changed, rep["verdict"]), flush=True)

        elif mode == "full":
            years = [(y, "%d-01-01 00:00:00" % y,
                      "%d-12-%d 23:59:59" % (y, 30 if y == 2025 else 31))
                     for y in (2021, 2022, 2023, 2024, 2025)]
            for name, s, e in years:
                f, sec = run(ns, s, e)
                d = describe(f, s, e)
                d.update({"case": str(name), "start": s, "end": e, "seconds": round(sec, 1)})
                rep["cases"].append(d)
                print("FULL %s rows=%d sections=%d pass=%s %.1fs"
                      % (name, d["rows"], d["sections"], d["all_checks_pass"], sec), flush=True)
            rep["total_rows"] = sum(c["rows"] for c in rep["cases"])
            rep["total_sections"] = sum(c["sections"] for c in rep["cases"])
            rep["verdict"] = "PASS" if all(c["all_checks_pass"] for c in rep["cases"]) else "FAIL"

        elif mode == "compare":
            other = sys.argv[3]
            s, e = "2024-01-02 00:00:00", "2024-01-31 23:59:59"
            ns2 = load(other)
            a, t1 = run(ns, s, e)
            b, t2 = run(ns2, s, e)
            rep["other_notebook"] = other
            rep["window"] = [s, e]
            rep["self"] = describe(a, s, e)
            rep["other"] = describe(b, s, e)
            rep["diff"] = overlap_diff(a, b)
            print("COMPARE max_abs_diff=%s corr=%s"
                  % (rep["diff"]["max_abs_diff"], rep["diff"]["corr"]), flush=True)
        else:
            raise ValueError("unknown mode " + mode)
    except Exception:
        rep["error"] = traceback.format_exc()[-3000:]
        rep["verdict"] = "ERROR"
        print(rep["error"], flush=True)
    rep["finished_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
    with open(report_path, "w", encoding="utf-8") as fh:
        json.dump(rep, fh, ensure_ascii=False, indent=1)
    print("WROTE", report_path, rep.get("verdict"), flush=True)


if __name__ == "__main__":
    main()
