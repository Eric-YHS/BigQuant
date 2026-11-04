"""Derive W070 from the frozen, dual-gate-clean W064 baseline.

W067 attempted the same idea (drop all lagged style exposures) but failed at
runtime because ``', '.join(RISK_STYLES)`` produces an empty SQL column slot
when RISK_STYLES == [], yielding::

    SELECT date, instrument, , industry_level1_code FROM cpt_gifp_2026_exposure

W070 keeps the concept and fixes the SQL construction so the column list is
built from the joined list itself. The numerical path is unchanged: with zero
style columns the design matrix in _head_residualise is just the intercept plus
industry dummies, which lstsq handles normally.

Rationale: W046's D+2 exposure leak was real alpha. After the causality fix,
W064's D-2 lagged style exposures carry no information but still leave a style
bet (DD +41%, Sharpe -13.4% versus W046). Removing them while keeping industry
neutralisation is the cleanest test of that diagnosis.

The frozen W064 source is never modified; only a new candidate directory is
written. Hashes follow scripts/set_params.py (code cells joined with '\\n').
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "submissions" / "W064-20261105-prepared" / "W064.ipynb"
DST_DIR = ROOT / "submissions" / "W070-20261105-prepared"
DST = DST_DIR / "W070.ipynb"

OLD_STYLES = (
    "RISK_STYLES = ['SIZE', 'BETA', 'MOMENTUM', 'RESVOL', 'SIZENL', 'BTOP', 'LIQUIDTY',\n"
    "               'EARNYILD', 'GROWTH', 'LEVERAGE']"
)
NEW_STYLES = (
    "RISK_STYLES = []  # W070: stale D-2 snapshots add noise and a style bet; "
    "industry dummies only"
)
OLD_SQL = (
    '        "SELECT date, instrument, " + \', \'.join(RISK_STYLES) + '
    '", industry_level1_code "\n'
    '        "FROM cpt_gifp_2026_exposure",'
)
NEW_SQL = (
    '        "SELECT date, instrument, " + '
    '\', \'.join(RISK_STYLES + [\'industry_level1_code\']) + '
    '" FROM cpt_gifp_2026_exposure",'
)


def digest(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def notebook_code(nb: dict) -> str:
    cells = ["".join(c.get("source", [])) for c in nb["cells"]
             if c.get("cell_type") == "code"]
    return "\n".join(cells)


def main() -> None:
    nb = json.loads(SRC.read_text(encoding="utf-8"))
    hits = {"RISK_STYLES": 0, "SQL": 0}
    for cell in nb["cells"]:
        if cell.get("cell_type") != "code":
            continue
        src = "".join(cell["source"])
        if OLD_STYLES in src:
            src = src.replace(OLD_STYLES, NEW_STYLES)
            hits["RISK_STYLES"] += 1
        if OLD_SQL in src:
            src = src.replace(OLD_SQL, NEW_SQL)
            hits["SQL"] += 1
        cell["source"] = src.splitlines(keepends=True)

    if hits != {"RISK_STYLES": 1, "SQL": 1}:
        raise SystemExit("unexpected replacement hits: %r" % hits)

    DST_DIR.mkdir(parents=True, exist_ok=True)
    text = json.dumps(nb, ensure_ascii=False, indent=1) + "\n"
    # LF-only bytes so local raw SHA matches the cloud-uploaded file SHA.
    DST.write_bytes(text.encode("utf-8"))
    raw = DST.read_bytes()
    build = {
        "candidate": "W070",
        "derived_from": "submissions/W064-20261105-prepared/W064.ipynb",
        "frozen_source_modified": False,
        "inherits": [
            "EXPOSURE_LAG_DIRECTION (W060)",
            "NO_FUTURE_QUERY_UPPER_BOUND (W060)",
            "EXPOSURE_CALENDAR_FROM_PREDICTION (W062)",
            "TILT_CARRIER_ROWS (W064)",
        ],
        "fixes": ["EMPTY_RISK_STYLES_SQL_COLUMN_LIST"],
        "fix_reason": (
            "W067 (RISK_STYLES=[]) was statically PASS but failed at runtime with "
            "bigdb.ParserException 'syntax error at or near \",\"' because the SQL "
            "SELECT list was built as ', '.join(RISK_STYLES) + ', industry_level1_code'. "
            "W070 builds the column list from RISK_STYLES + ['industry_level1_code'] "
            "so an empty style list still yields valid SQL."
        ),
        "purpose": (
            "Test whether the D-2 lagged style exposures are the source of the W064 "
            "compliance cost (DD 0.0891 vs W046 0.0632; Sharpe 28.39 vs 32.78). "
            "Keep industry neutralisation, remove only the stale style block."
        ),
        "cells": sum(1 for c in nb["cells"] if c.get("cell_type") == "code"),
        "file_bytes": len(raw),
        "file_sha256": digest(raw),
        "code_sha256": digest(notebook_code(nb).encode("utf-8")),
        "overrides": {"RISK_STYLES": "[]"},
        "replacement_hits": hits,
        "submission_decision": "PENDING_DUAL_GATE",
    }
    (DST_DIR / "build.json").write_text(
        json.dumps(build, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(json.dumps({k: build[k] for k in
                      ("file_sha256", "code_sha256", "file_bytes",
                       "overrides", "replacement_hits")},
                     ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
