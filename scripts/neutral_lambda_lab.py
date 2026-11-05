"""OOS-first lab: NEUTRALISATION STRENGTH (lambda) of W070's risk residualisation.

Motivation
----------
The largest structural lever observed in the four CLEAN official submissions is
W064 -> W070: dropping stale D-2 style exposures from the neutralisation design
matrix moved max_drawdown -27.821% and sharpe_ratio +3.527%
(experiments/clean-regime-calibration-20261105.json). max_drawdown and
sharpe_ratio are exactly the two bottleneck metrics that offline proxies CANNOT
measure (calibration_pass=false).

W070's cell 3 residualises the blended score against
    design = [intercept] + [RISK_STYLES (now empty)] + [industry dummies]
via per-section OLS, then sets
    residual = target - design @ beta                     (lambda = 1)
This lab interpolates that structural degree of freedom:
    residual = target - LAMBDA * design @ beta
LAMBDA = 0  -> no neutralisation at all (pure z-scored blend)
LAMBDA = 1  -> shipped W070 (industry-neutral)  [CONTROL]
LAMBDA > 1  -> over-neutralisation (actively strips the industry component)

Why this axis is different from every closed one
------------------------------------------------
* It changes the CROSS-SECTIONAL ORDERING, so the rank-based offline proxies can
  measure it (unlike a monotonic shape transform, which is rank-invariant).
* It is a structural risk-exposure lever, not a parameter tweak of the alpha.
* The exposure query is UNCHANGED: no new datasource, no new SQL, no label as a
  feature, no in-notebook fit beyond W070's own per-section causal OLS, and the
  same RISK_LAG=2 D-2 snapshots. Strictly no look-ahead.

Causality / compliance
----------------------
* Only the post-processing multiplier on an ALREADY-FITTED causal beta is varied.
* Inputs (base, tree components, head capture, exposure frame) are computed ONCE
  and frozen, so every variant sees byte-identical causal inputs.
* LAMBDA = 1.00 is verified ROW-BY-ROW against the ORIGINAL W070 implementation
  (implementation_check) and against the independent Q1 baseline
  (reproduction_check, 0.2% tolerance). Either failure VOIDS the whole report.
* This is a FEASIBILITY SCREEN for a possible official-five-metric calibration
  submission. It is NOT a score-improvement claim and predicts no composite score.

OOS-FIRST: run >=3 independent quarters in ONE launch. A lambda is
`calibration_safe` only if it does NOT materially damage alpha quality in EVERY
window (d_icir > -1%, d_ic > -2%). The standard three-metric joint rule is also
reported for continuity but is NOT the decision criterion here, because the
purpose is to isolate a structural risk-exposure change at constant alpha.

Usage (cloud terminal, cwd ~/work):
    NL_SPECS="0.0,0.25,0.5,0.75,1.0,1.25,1.5" \
    LAB_START="2024-01-01 00:00:00" LAB_END="2024-03-29 23:59:59" \
    NL_OUT=neutral_lambda_lab_q1.json python3 neutral_lambda_lab.py round13_zr/W070.ipynb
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
OUT = os.environ.get("NL_OUT", "neutral_lambda_lab.json")
LAMBDAS = [float(x) for x in os.environ.get(
    "NL_SPECS", "0.0,0.25,0.5,0.75,1.0,1.25,1.5").split(",") if x.strip()]
SHIPPED = "lam1.00"

Q1_REFERENCE = {
    "overall_rank_ic": 0.061652670732032025,
    "mean_rank_ic_ir": 0.823079861632559,
    "turnover_membership": 0.7293136963031714,
}
REPRO_TOL_PCT = 0.2


def key_of(lam):
    return "lam%.2f" % lam


class NoClearList(list):
    """Keep the captured head frames across repeated cell-3 main() calls."""
    def clear(self):
        return None


def load(nb_path):
    nb = json.loads(open(nb_path, encoding="utf-8").read())
    cells = [c for c in nb["cells"] if c.get("cell_type") == "code"]
    ns = {"__name__": "__main__"}
    for i, c in enumerate(cells):
        exec(compile("".join(c["source"]), "<cell%d>" % i, "exec"), ns)
    return ns


def clean(f):
    f = f[["date", "instrument", "factor"]].copy()
    f["date"] = pd.to_datetime(f["date"])
    f["instrument"] = f["instrument"].astype(str)
    return f.sort_values(["date", "instrument"], kind="mergesort").reset_index(drop=True)


def make_residualiser(lam, ns):
    """Reimplementation of W070 _head_residualise with a beta multiplier.

    Every constant is read from the notebook namespace at CALL time so the frozen
    W070 configuration is used verbatim. At lam=1.0 this must be bit-identical
    to the original implementation; that is checked explicitly.
    """
    def patched(frame, exposure, members=None):
        pdr = ns["_pdr"]
        npr = ns["_npr"]
        blend = ns["BLEND_WEIGHTS"]
        styles_names = ns["RISK_STYLES"]
        use_industry = bool(ns["RISK_INDUSTRY"])
        min_names = int(ns["RISK_MIN_NAMES"])
        columns = ([a for a in blend if a in frame.columns and blend[a] != 0]
                   if members is None else list(members))
        frame = frame.merge(exposure, on=["day", "instrument"], how="left")
        covered = (frame[styles_names].notna().all(axis=1)
                   & frame["industry_level1_code"].notna()
                   & frame[columns].notna().all(axis=1))
        values = frame[columns].to_numpy(float)
        residual = values.copy()
        applied = 0
        for _, g in frame.groupby("date", sort=True):
            mask = covered.loc[g.index].to_numpy()
            if int(mask.sum()) < min_names:
                continue
            sub = g.loc[mask]
            styles = sub[styles_names].to_numpy(float)
            scale = styles.std(axis=0)
            styles = (styles - styles.mean(axis=0)) / npr.where(scale > 1e-12, scale, 1.0)
            blocks = [npr.ones((len(sub), 1)), styles]
            if use_industry:
                blocks.append(pdr.get_dummies(
                    sub["industry_level1_code"].astype(str),
                    drop_first=True, dtype=float).to_numpy())
            design = npr.column_stack(blocks)
            target = sub[columns].to_numpy(float)
            beta, *_ = npr.linalg.lstsq(design, target, rcond=1e-10)
            residual[sub.index.to_numpy()] = target - float(lam) * (design @ beta)
            applied += 1
        out = frame[["date", "instrument"]].copy()
        for i, name in enumerate(columns):
            out[name] = residual[:, i]
        return out, columns
    return patched


def main():
    path = sys.argv[1]
    rep = {
        "candidate": path, "window": [START, END],
        "started_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "axis": "NEUTRALISATION STRENGTH lambda (scale the fitted causal risk beta)",
        "question": ("can we vary the factor's systematic industry exposure at constant alpha, "
                     "so an official-five-metric calibration submission can isolate its effect "
                     "on sharpe_ratio / max_drawdown?"),
        "hypothesis": ("W064->W070 showed removing stale D-2 style exposure moved max_drawdown -27.8% "
                       "and sharpe +3.5%; scaling the remaining industry neutralisation is the "
                       "untried structural continuation of that lever"),
        "causality": ("exposure query UNCHANGED; only the multiplier on an already-fitted causal "
                      "D-2 industry beta is varied; base/tree/head/exposure inputs computed ONCE "
                      "and frozen; no new datasource, no extra SQL, no label as feature, no "
                      "in-notebook fit beyond W070's own per-section OLS; RISK_LAG stays 2"),
        "label_source": "cpt_gifp_2026_return (retrospective diagnostics only)",
        "caveat": ("FEASIBILITY SCREEN for an official-five-metric calibration submission ONLY. "
                   "Offline proxies are rank-based and CANNOT measure sharpe_ratio / "
                   "max_drawdown (calibration_pass=false). No composite score is predicted. "
                   "A lambda must be calibration_safe in EVERY window before any candidate."),
        "reproduction_reference": Q1_REFERENCE, "reproduction_tol_pct": REPRO_TOL_PCT,
        "specs": [key_of(x) for x in LAMBDAS], "variants": {}, "errors": {},
        "decision_rule": ("calibration_safe = d_icir_pct > -1.0 AND d_ic_pct > -2.0 in EVERY "
                          "window; joint_rule_pass (d_icir>0, d_turnover<=0, d_ic>-3%) is "
                          "reported for continuity but is NOT the decision criterion"),
    }
    try:
        ns = load(path)
        final_main = ns["main"]
        orig_resid = ns["_head_residualise"]
        rep["shipped_constants"] = {
            "RISK_LAG": int(ns["RISK_LAG"]),
            "RISK_INDUSTRY": bool(ns["RISK_INDUSTRY"]),
            "RISK_MIN_NAMES": int(ns["RISK_MIN_NAMES"]),
            "RISK_STYLES": list(ns["RISK_STYLES"]),
            "POWER": float(ns["POWER"]),
            "TRIM_MIDDLE": float(ns["TRIM_MIDDLE"]),
            "EWMA_ALPHA": float(ns["EWMA_ALPHA"]),
        }
        lab = label_frame()
        cache = {}
        orig_base = ns["_base_main"]
        orig_tree = ns["tree_components_main"]
        orig_expo = ns["_head_exposure"]

        def cap_base(*a, **k):
            r = orig_base(*a, **k)
            cache["base"] = r.copy()
            return r

        def cap_tree(*a, **k):
            r = orig_tree(*a, **k)
            cache["comp"] = r.copy()
            return r

        def cap_expo(*a, **k):
            r = orig_expo(*a, **k)
            cache["expo"] = r.copy()
            return r

        ns["_base_main"] = cap_base
        ns["tree_components_main"] = cap_tree
        ns["_head_exposure"] = cap_expo

        # ---- FIRST RUN: the ORIGINAL, unmodified W070 implementation ----
        t0 = time.time()
        true_shipped = clean(final_main(DATASOURCES, START, END))
        rep["cell3_seconds"] = round(time.time() - t0, 1)
        print("ORIGINAL rows=%d %.1fs" % (len(true_shipped), time.time() - t0), flush=True)
        need = ("base", "comp", "expo")
        missing = [k for k in need if k not in cache]
        if missing:
            raise RuntimeError("cache incomplete: missing %s" % missing)

        # freeze causal inputs for every subsequent variant
        ns["_base_main"] = lambda *a, **k: cache["base"].copy()
        ns["tree_components_main"] = lambda *a, **k: cache["comp"].copy()
        ns["_head_exposure"] = lambda *a, **k: cache["expo"].copy()
        ns["_head_parts"] = NoClearList(ns["_head_parts"])

        # ---- IMPLEMENTATION GUARD: lambda=1.00 must be bit-identical ----
        ns["_head_residualise"] = make_residualiser(1.0, ns)
        t0 = time.time()
        lam1 = clean(final_main(DATASOURCES, START, END))
        same_keys = (len(lam1) == len(true_shipped)
                     and lam1[["date", "instrument"]].equals(
                         true_shipped[["date", "instrument"]]))
        max_abs = (float((lam1["factor"] - true_shipped["factor"]).abs().max())
                   if same_keys else None)
        rep["implementation_check"] = {
            "lambda": 1.0, "same_keys": bool(same_keys),
            "max_abs_diff": max_abs,
            "pass": bool(same_keys and max_abs is not None and max_abs == 0.0),
            "seconds": round(time.time() - t0, 1),
        }
        print("IMPL GUARD", rep["implementation_check"], flush=True)
        if not rep["implementation_check"]["pass"]:
            raise RuntimeError("lambda=1.00 is not bit-identical to W070; report VOID")

        # ---- all variants ----
        for lam in LAMBDAS:
            k = key_of(lam)
            try:
                ns["_head_residualise"] = make_residualiser(lam, ns)
                t1 = time.time()
                f = clean(final_main(DATASOURCES, START, END))
                ev = evaluate(f, lab)
                ev["factor_rows"] = int(len(f))
                ev["seconds"] = round(time.time() - t1, 1)
                ev["lambda"] = float(lam)
                rep["variants"][k] = ev
                print("VARIANT %-10s ic=%.6f ICIR=%.4f to=%.5f rows=%d %.1fs"
                      % (k, ev["overall_rank_ic"], ev["mean_rank_ic_ir"],
                         ev["turnover_membership"], len(f), ev["seconds"]), flush=True)
            except Exception:
                rep["errors"][k] = traceback.format_exc()[-1500:]
                print("VARIANT", k, "ERROR", flush=True)
        ns["_head_residualise"] = orig_resid

        ship = rep["variants"].get(SHIPPED)
        if START.startswith("2024-01") and ship:
            diffs = {m: 100.0 * (ship[m] / Q1_REFERENCE[m] - 1) for m in Q1_REFERENCE}
            rep["reproduction_check"] = {
                "shipped_variant": SHIPPED,
                "d_pct": {m: round(v, 6) for m, v in diffs.items()},
                "pass": all(abs(v) <= REPRO_TOL_PCT for v in diffs.values()),
            }
            if not rep["reproduction_check"]["pass"]:
                rep["verdict"] = "INVALID: shipped control does not reproduce the independent baseline; ALL results void"
                print("REPRODUCTION FAIL", diffs, flush=True)
        if ship:
            rep["baseline"] = {"variant": SHIPPED, **ship}
            for k, v in rep["variants"].items():
                for src, dst in (("mean_rank_ic_ir", "d_icir_pct"),
                                 ("overall_rank_ic", "d_ic_pct"),
                                 ("turnover_membership", "d_turnover_pct")):
                    if ship.get(src) and v.get(src) is not None:
                        v[dst] = 100.0 * (v[src] / ship[src] - 1)
                v["joint_rule_pass"] = bool(
                    v.get("d_icir_pct", -1) > 0
                    and v.get("d_turnover_pct", 1) <= 0
                    and v.get("d_ic_pct", -99) > -3.0)
                v["calibration_safe"] = bool(
                    v.get("d_icir_pct", -99) > -1.0
                    and v.get("d_ic_pct", -99) > -2.0)
            rep["calibration_safe"] = [k for k, v in rep["variants"].items()
                                       if v.get("calibration_safe")]
            rep["joint_winners"] = [k for k, v in rep["variants"].items()
                                    if v.get("joint_rule_pass")]
            ranked = sorted(((v["mean_rank_ic_ir"], k) for k, v in rep["variants"].items()
                             if v["mean_rank_ic_ir"] is not None), reverse=True)
            rep["best_by_icir"] = {"variant": ranked[0][1], "mean_rank_ic_ir": ranked[0][0]}
        rep["finished_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
    except Exception:
        rep["errors"]["fatal"] = traceback.format_exc()[-3000:]
    with open(OUT, "w", encoding="utf-8") as fh:
        json.dump(rep, fh, ensure_ascii=False, indent=1)
    print("WROTE", OUT, "impl", rep.get("implementation_check", {}).get("pass"),
          "repro", rep.get("reproduction_check", {}).get("pass"),
          "calibration_safe", rep.get("calibration_safe"),
          "errors", sorted(rep["errors"]), flush=True)


if __name__ == "__main__":
    main()
