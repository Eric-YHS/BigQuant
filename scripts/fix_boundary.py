"""Derive W062 from W060: make exposure -> section mapping end_date-invariant.

W060 fixed the look-ahead DIRECTION (d -> d+RISK_LAG) but built its trading-day
calendar only from the rows returned by the exposure query. That makes the last
requested section unreachable when the exposure table has no row for exactly that
day: extending end_date then changes that section's neutralisation. The empirical
`end_date`-extension test caught it (3136 changed rows = one whole trading day).

The fix builds the calendar from BOTH exposure snapshots and the prediction
sections themselves. No future rows are read: all prediction days are <= end_date
and every mapped exposure snapshot is still RISK_LAG trading days in the past.

Frozen assets are never modified: this writes a NEW candidate notebook.

Usage:
    python scripts/fix_boundary.py <src.ipynb> <dst.ipynb>
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

OLD_SIGNATURE = "def _head_exposure(lo, hi):"
NEW_SIGNATURE = "def _head_exposure(lo, hi, trade_days):"

OLD_DAYS = """    days = _npr.sort(frame['day'].unique())
    # CAUSAL: a risk snapshot is only knowable after its OWN session closes. Attach it to"""

NEW_DAYS = """    # CAUSAL + BOUNDARY-SAFE: the trading-day calendar must come from BOTH the
    # exposure snapshots AND the prediction sections themselves. Using exposure rows
    # alone makes the final requested section unreachable by a d -> d+RISK_LAG mapping
    # when the exposure table has no row for exactly that day, so extending end_date
    # silently changes that section's neutralisation. No future rows are read here:
    # every trade day is <= end_date and every snapshot is RISK_LAG days in the past.
    days = _npr.sort(_npr.unique(_npr.concatenate([
        _npr.asarray(frame['day'].unique(), dtype='datetime64[ns]'),
        _npr.asarray(trade_days, dtype='datetime64[ns]')])))
    # CAUSAL: a risk snapshot is only knowable after its OWN session closes. Attach it to"""

OLD_CALL = """    lo = start.normalize() - _pdr.Timedelta(days=10 * (RISK_LAG + 1) + 30)
    exposure = _head_exposure(lo, end)"""

NEW_CALL = """    lo = start.normalize() - _pdr.Timedelta(days=10 * (RISK_LAG + 1) + 30)
    trade_days = _npr.sort(_pdr.to_datetime(frame['date']).dt.normalize().unique())
    exposure = _head_exposure(lo, end, trade_days)"""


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
        if OLD_SIGNATURE not in s:
            continue
        for name, old, new in (("EXPOSURE_CALENDAR_SIGNATURE", OLD_SIGNATURE, NEW_SIGNATURE),
                               ("EXPOSURE_CALENDAR_FROM_PREDICTION", OLD_DAYS, NEW_DAYS),
                               ("EXPOSURE_CALL_SITE", OLD_CALL, NEW_CALL)):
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
    dst.write_bytes(text.encode("utf-8"))  # LF-only: local SHA == cloud SHA
    code = "\n".join("".join(c["source"]) for c in nb["cells"]
                     if c.get("cell_type") == "code")
    build = {
        "candidate": dst.stem,
        "derived_from": str(src).replace("\\", "/"),
        "frozen_source_modified": False,
        "fixes": applied,
        "fix_detail": [
            {"fix": "EXPOSURE_CALENDAR_FROM_PREDICTION",
             "reason": "W060 empirical end_date-extension test FAIL: 3136 rows (one trading "
                       "day) changed because the exposure-only trading-day calendar cannot "
                       "reach the final requested section.",
             "before": OLD_DAYS.splitlines()[0],
             "after": "    days = np.sort(np.unique(np.concatenate([exposure_days, trade_days])))  "
                      "# trade_days from the prediction frame"},
            {"fix": "EXPOSURE_CALL_SITE",
             "before": "exposure = _head_exposure(lo, end)",
             "after": "trade_days = np.sort(frame['day'].unique()); "
                      "exposure = _head_exposure(lo, end, trade_days)"},
        ],
        "inherits": ["EXPOSURE_LAG_DIRECTION (W060)", "NO_FUTURE_QUERY_UPPER_BOUND (W060)"],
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
