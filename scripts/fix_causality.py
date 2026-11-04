"""Derive a look-ahead-free candidate from a frozen notebook.

The frozen source is NEVER edited. This script copies it, rewrites only the two causal bugs,
and writes a new candidate plus a build record containing the exact before/after strings.

Fix 1 - exposure alignment (assembly cell):
    old: shift = {d: days[i - RISK_LAG] ...}   -> section D gets the snapshot of D+2
    new: shift = {d: days[i + RISK_LAG] ...}   -> section D gets the snapshot of D-2

Fix 2 - auxiliary query upper bound (vol-tilt cell):
    old: hi = Timestamp(end_date) + Timedelta(days=2)
    new: hi = Timestamp(end_date)
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path


def code_of(nb: dict) -> str:
    return "\n".join("".join(c.get("source", []))
                     for c in nb["cells"] if c.get("cell_type") == "code")


OLD_EXPOSURE = """    days = _npr.sort(frame['day'].unique())
    shift = {d: days[i - RISK_LAG] for i, d in enumerate(days) if i >= RISK_LAG}
    frame['day'] = frame['day'].map(shift)"""
NEW_EXPOSURE = """    days = _npr.sort(frame['day'].unique())
    # CAUSAL: a risk snapshot is only knowable after its OWN session closes. Attach it to
    # the SECOND FOLLOWING trading day, so section D consumes the snapshot of D-2 only.
    # The old d -> days[i-2] mapping gave section D the snapshot of D+2 (look-ahead).
    shift = {d: days[i + RISK_LAG] for i, d in enumerate(days)
             if i + RISK_LAG < len(days)}
    frame['day'] = frame['day'].map(shift)"""

OLD_HI = "        hi = _pdt.Timestamp(end_date) + _pdt.Timedelta(days=2)"
NEW_HI = """        # CAUSAL: never query beyond the requested evaluation window. The rolling
        # std is already lagged by TILT_LAG_DAYS, so the tail needs no extra future rows.
        hi = _pdt.Timestamp(end_date)"""


def main(src: str, dst: str) -> None:
    nb = json.loads(Path(src).read_text(encoding="utf-8"))
    fixes = []
    for idx, cell in enumerate(nb["cells"]):
        if cell.get("cell_type") != "code":
            continue
        text = "".join(cell["source"])
        if OLD_EXPOSURE in text:
            new = text.replace(OLD_EXPOSURE, NEW_EXPOSURE, 1)
            fixes.append({"cell": idx, "fix": "EXPOSURE_LAG_DIRECTION",
                          "before": OLD_EXPOSURE, "after": NEW_EXPOSURE})
            text = new
        if OLD_HI in text:
            text = text.replace(OLD_HI, NEW_HI, 1)
            fixes.append({"cell": idx, "fix": "NO_FUTURE_QUERY_UPPER_BOUND",
                          "before": OLD_HI, "after": NEW_HI})
        cell["source"] = text.splitlines(keepends=True)

    if len(fixes) != 2:
        raise SystemExit("expected exactly 2 causal fixes, got %d: %s"
                         % (len(fixes), [f["fix"] for f in fixes]))

    # every code cell must still parse
    for i, c in enumerate(nb["cells"]):
        if c["cell_type"] == "code":
            compile("".join(c["source"]), "cell%d" % i, "exec")

    out = Path(dst)
    out.parent.mkdir(parents=True, exist_ok=True)
    raw = json.dumps(nb, ensure_ascii=False).encode("utf-8")
    out.write_bytes(raw)
    record = {
        "candidate": out.stem,
        "derived_from": src.replace("\\", "/"),
        "frozen_source_modified": False,
        "fixes": [f["fix"] for f in fixes],
        "fix_detail": fixes,
        "cells": len(nb["cells"]),
        "file_bytes": len(raw),
        "file_sha256": hashlib.sha256(raw).hexdigest(),
        "code_sha256": hashlib.sha256(code_of(nb).encode("utf-8")).hexdigest(),
        "causal_audit": "pending (run scripts/audit_causality.py)",
    }
    out.parent.joinpath("build.json").write_text(
        json.dumps(record, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps({"wrote": str(out), "fixes": record["fixes"],
                      "file_sha256": record["file_sha256"],
                      "code_sha256": record["code_sha256"]}, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
