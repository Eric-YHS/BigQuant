"""Derive W064: make the trailing-volatility tilt end_date-invariant and fully causal.

Diagnosis (W060/W062 empirical look-ahead test):
    main(start, 2024-01-31) vs main(start, 2024-03-29) differed on exactly 2024-01-31
    (3136 rows = one trading day). TILT_DIAG hit was 0.955 vs 0.983, i.e. exactly one
    day of missing tilt_vol in each run, but a DIFFERENT day: the final day of the
    requested window. The return-rate query's date upper bound does not yield a 15:00
    carrier row for the last requested day, so `rolling.std().shift(2)` has no row to
    land on and tilt silently becomes weight 0 there. Extending end_date "repairs" that
    day, so the factor depends on the request upper bound.

Fix: append NaN carrier rows for the trailing prediction days that are absent from the
return-rate table, BEFORE the rolling/shift. A carrier contributes NO return information:
tilt_vol[t] = rolling_std[t-2] never reads return_rate[t]. All carriers are prediction
days <= end_date, so no future row is queried and no forward label is consumed.

Frozen assets are never modified: this writes a NEW candidate notebook.

Usage:
    python scripts/fix_tilt_carrier.py <src.ipynb> <dst.ipynb>
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

OLD_SIG = "def _tilt_vol(lo, hi):"
NEW_SIG = "def _tilt_vol(lo, hi, predict_days):"

OLD_DAILY = """    daily = (frame.groupby(['instrument', 'day'], as_index=False)['return_rate'].mean()
             .sort_values(['instrument', 'day']))
    daily['tilt_vol'] = (daily.groupby('instrument')['return_rate']"""

NEW_DAILY = """    daily = (frame.groupby(['instrument', 'day'], as_index=False)['return_rate'].mean()
             .sort_values(['instrument', 'day']))
    # CAUSAL + BOUNDARY-SAFE: the return-rate query may not yield a 15:00 row for the
    # final requested day. Add NaN CARRIER rows for those trailing prediction days so
    # `rolling.std().shift(TILT_LAG_DAYS)` has somewhere to land. A carrier carries no
    # information: tilt_vol[t] = rolling_std[t-2] never reads return_rate[t]. Without
    # this, the last section's tilt silently disappears and the factor changes when
    # end_date is extended (W060/W062 empirical look-ahead FAIL on 2024-01-31).
    last_day = daily['day'].max()
    extra = sorted({_pdt.Timestamp(d).normalize()
                    for d in _pdt.DatetimeIndex(predict_days)
                    if _pdt.Timestamp(d).normalize() > last_day})
    if extra:
        carriers = _pdt.MultiIndex.from_product(
            [daily['instrument'].unique(), _pdt.DatetimeIndex(extra)],
            names=['instrument', 'day']).to_frame(index=False)
        carriers['return_rate'] = _npt.nan
        daily = _pdt.concat([daily, carriers], ignore_index=True).sort_values(
            ['instrument', 'day']).reset_index(drop=True)
    daily['tilt_vol'] = (daily.groupby('instrument')['return_rate']"""

OLD_CALL = "        vol = _tilt_vol(lo.strftime('%Y-%m-%d'), hi.strftime('%Y-%m-%d'))"
NEW_CALL = """        predict_days = _pdt.to_datetime(result['date']).dt.normalize().unique()
        vol = _tilt_vol(lo.strftime('%Y-%m-%d'), hi.strftime('%Y-%m-%d'), predict_days)"""


def digest(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def main() -> None:
    src, dst = Path(sys.argv[1]), Path(sys.argv[2])
    nb = json.loads(src.read_text(encoding="utf-8"))
    applied = []
    for cell in nb["cells"]:
        if cell.get("cell_type") != "code":
            continue
        s = "".join(cell["source"])
        if OLD_SIG not in s:
            continue
        for name, old, new in (("TILT_CARRIER_SIGNATURE", OLD_SIG, NEW_SIG),
                               ("TILT_CARRIER_ROWS", OLD_DAILY, NEW_DAILY),
                               ("TILT_CALL_SITE", OLD_CALL, NEW_CALL)):
            if old not in s:
                raise SystemExit("pattern missing in cell: " + name)
            s = s.replace(old, new, 1)
            applied.append(name)
        cell["source"] = s.splitlines(keepends=True)

    for i, c in enumerate(nb["cells"]):
        if c.get("cell_type") == "code":
            compile("".join(c["source"]), "<cell%d>" % i, "exec")

    dst.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(nb, ensure_ascii=False, indent=1) + "\n"
    dst.write_bytes(text.encode("utf-8"))
    code = "\n".join("".join(c["source"]) for c in nb["cells"]
                     if c.get("cell_type") == "code")
    build = {
        "candidate": dst.stem,
        "derived_from": str(src).replace("\\", "/"),
        "frozen_source_modified": False,
        "fixes": applied,
        "fix_reason": ("W060/W062 empirical end_date-extension test FAIL: only 2024-01-31 "
                       "changed (3136 rows). TILT_DIAG hit 0.955 (short) vs 0.983 (long) "
                       "showed one trailing day of missing tilt_vol in each run."),
        "inherits": ["EXPOSURE_LAG_DIRECTION (W060)",
                     "NO_FUTURE_QUERY_UPPER_BOUND (W060)",
                     "EXPOSURE_CALENDAR_FROM_PREDICTION (W062)"],
        "cells": sum(1 for c in nb["cells"] if c.get("cell_type") == "code"),
        "file_bytes": len(text.encode("utf-8")),
        "file_sha256": digest(text.encode("utf-8")),
        "code_sha256": digest(code.encode("utf-8")),
        "causal_audit": "pending (run scripts/audit_causality.py)",
    }
    (dst.parent / "build.json").write_text(
        json.dumps(build, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps({k: build[k] for k in
                      ("fixes", "file_sha256", "code_sha256", "file_bytes")}, indent=1))


if __name__ == "__main__":
    main()
