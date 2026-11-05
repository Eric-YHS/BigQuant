"""Derive a NEW candidate from the FROZEN clean baseline W070 that simply
ACTIVATES the frozen rank-target head W070 already computes.

Discovery (see experiments/head-lab-20261105-q1.json)
-----------------------------------------------------
W070 cell 3 builds `frame['head']` from a frozen (16, 48) linear head over
causal slot features and merges it into the panel, printing HEAD_CAPTURED.
But `BLEND_WEIGHTS` has no 'head' key, so `members` never contains it and the
head contributes exactly zero to the factor. Activating it needs one constant
weight: NO new data source, NO new query, NO in-notebook fit, NO label read,
NO date arithmetic. Every input is byte-identical to the dual-gated W070.

W070 is never modified. This script only APPENDS one code cell that sets the
weight in the existing global BLEND_WEIGHTS dict before delegating to the
frozen final `main`.

Usage:
    python scripts/derive_head_candidate.py --weight 0.50 --name W072

Outputs:
    submissions/<NAME>-20261105-prepared/<NAME>.ipynb  (LF-only)
    submissions/<NAME>-20261105-prepared/build.json    (parent + both SHAs)

NOTE: creating a candidate is NOT a submission decision. The dual gates
(static audit + runtime look-ahead + three boundary requests) are mandatory.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PARENT = ROOT / "submissions" / "W070-20261105-prepared" / "W070.ipynb"

CELL_TEMPLATE = '''# --- activate W070's pre-computed frozen rank-target head (appended cell) ---
# W070 already computes frame['head'] from its frozen (16,48) HEAD_WEIGHTS over
# CAUSAL slot features and merges it into the panel (HEAD_CAPTURED). It was
# never used because BLEND_WEIGHTS had no 'head' key. This cell only adds a
# CONSTANT weight to that existing dict. No data source, no query, no label,
# no exposure, no date arithmetic, no model fit: all inputs are identical to
# the frozen, dual-gated clean baseline W070.
HEAD_W = {weight}
_hd_inner_main = main


def main(datasources, start_date, end_date):
    BLEND_WEIGHTS['head'] = float(HEAD_W)
    return _hd_inner_main(datasources, start_date, end_date)
'''


def notebook_code(nb: dict) -> str:
    """Same SHA convention as scripts/set_params.py: code cells joined by \\n."""
    cells = ["".join(c.get("source", [])) for c in nb["cells"]
             if c.get("cell_type") == "code"]
    return "\n".join(cells)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weight", type=float, default=0.50)
    ap.add_argument("--name", default="W072")
    args = ap.parse_args()
    if not 0.0 < args.weight <= 1.0:
        raise SystemExit("weight must be in (0, 1]")

    nb = json.loads(PARENT.read_text(encoding="utf-8"))
    parent_bytes = PARENT.read_bytes()
    parent_code = notebook_code(nb)
    n_code_before = sum(1 for c in nb["cells"] if c.get("cell_type") == "code")

    source = CELL_TEMPLATE.format(weight=args.weight)
    cell = {"cell_type": "code", "execution_count": None, "metadata": {},
            "outputs": [], "source": source.splitlines(keepends=True)}
    nb["cells"].append(cell)

    text = json.dumps(nb, ensure_ascii=False, indent=1) + "\n"
    text = text.replace("\r\n", "\n")
    out_dir = ROOT / "submissions" / (args.name + "-20261105-prepared")
    out_dir.mkdir(parents=True, exist_ok=True)
    nb_path = out_dir / (args.name + ".ipynb")
    nb_path.write_bytes(text.encode("utf-8"))

    derived = json.loads(nb_path.read_text(encoding="utf-8"))
    code = notebook_code(derived)
    build = {
        "candidate": args.name,
        "derived_from": "W070-20261105-prepared/W070.ipynb",
        "parent_file_sha256": hashlib.sha256(parent_bytes).hexdigest(),
        "parent_code_sha256": hashlib.sha256(parent_code.encode("utf-8")).hexdigest(),
        "file_sha256": hashlib.sha256(nb_path.read_bytes()).hexdigest(),
        "code_sha256": hashlib.sha256(code.encode("utf-8")).hexdigest(),
        "overrides": {"BLEND_WEIGHTS['head']": args.weight},
        "code_cells_before": n_code_before,
        "code_cells_after": n_code_before + 1,
        "causal_note": "activates an already-computed frozen head with a constant weight; no new data source, no query, no label, no exposure, no date arithmetic, no in-notebook fit; inherits W070's dual-gate PASS",
        "evidence_required_before_submission": [
            "Q1 + Q2 (+ ideally a third independent quarter) out-of-sample rank-IC replication",
            "five-metric coupling review: ICIR / turnover / drawdown / Sharpe must not be silently damaged",
            "python scripts/audit_causality.py <candidate>.ipynb -> PASS",
            "cloud validate_candidate_runtime3.py <candidate>.ipynb future <report>.json -> verdict PASS",
            "cloud validate_candidate_runtime3.py <candidate>.ipynb short <report>.json -> all_checks_pass true",
            "cloud dual SHA verification of the uploaded notebook",
        ],
        "submission_decision": "NOT SUBMITTED: candidate prepared only, all gates pending",
    }
    (out_dir / "build.json").write_text(
        json.dumps(build, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(build, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
