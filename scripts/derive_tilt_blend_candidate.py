"""Derive a NEW candidate from the FROZEN clean baseline W070 that applies a
joint-rule 2-D override: tree:base blend scale + volatility-tilt strength.

Why
---
Q1 sweeps of POWER, TILT_K and blend scale each showed ic_ir and turnover moving
in the same direction (W070 sits on a Pareto frontier). The 2-D grid
scripts/tilt_blend_lab.py found that combining a LOWER blend scale (raises
ic_ir) with a STRONGER negative tilt (lowers turnover) breaks that frontier:
both metrics improve at once, satisfying the 12:20 four-way joint rule.

A candidate is derived ONLY after Q2 + Q3 out-of-sample replication. Creating
it is NOT a submission decision.

Causality: this cell changes two module-level constants only. NO new data
source, NO query, NO label in the factor, NO exposure, NO date arithmetic,
NO in-notebook fit. Every input is byte-identical to the frozen dual-gated
W070. The wrapper is the established pattern used by W071 / W072.

Usage:
    python scripts/derive_tilt_blend_candidate.py --name W073 --scale 0.50 --tilt -1.20

Outputs:
    submissions/<NAME>-20261105-prepared/<NAME>.ipynb  (LF-only)
    submissions/<NAME>-20261105-prepared/build.json    (parent + both SHAs)
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PARENT = ROOT / "submissions" / "W070-20261105-prepared" / "W070.ipynb"
SHIPPED_TREE_W = 0.3333
TREE_MEMBERS = ["c_lin", "c_gb", "c_clf5", "c_clf12", "c_clf25", "c_book"]

CELL_TEMPLATE = '''# --- joint-rule blend scale + volatility tilt override (appended cell) ---
# Only TWO module-level constants are changed relative to frozen W070:
#   * the six tree members' common blend weight (base stays at 1.0)
#   * TILT_K, the strength of the causal trailing-volatility tilt in cell 4
# No new data source, no query, no label in the factor, no exposure, no date
# arithmetic, no in-notebook fit. Inherits W070's dual-gate PASS inputs.
TB_SCALE = {scale}
TB_TILT_K = {tilt}
TB_TREE_W = {tree_w}
TB_MEMBERS = {members!r}
_tb_inner_main = main


def main(datasources, start_date, end_date):
    global TILT_K
    TILT_K = float(TB_TILT_K)
    for _tb_m in TB_MEMBERS:
        BLEND_WEIGHTS[_tb_m] = float(TB_TREE_W)
    return _tb_inner_main(datasources, start_date, end_date)
'''


def notebook_code(nb: dict) -> str:
    cells = ["".join(c.get("source", [])) for c in nb["cells"]
             if c.get("cell_type") == "code"]
    return "\n".join(cells)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="W073")
    ap.add_argument("--scale", type=float, required=True)
    ap.add_argument("--tilt", type=float, required=True)
    ap.add_argument("--evidence", default="")
    args = ap.parse_args()
    if not 0.0 < args.scale <= 2.0:
        raise SystemExit("scale must be in (0, 2]")
    if not -3.0 <= args.tilt <= 0.0:
        raise SystemExit("tilt must be in [-3, 0]")

    nb = json.loads(PARENT.read_text(encoding="utf-8"))
    parent_bytes = PARENT.read_bytes()
    parent_code = notebook_code(nb)
    n_code_before = sum(1 for c in nb["cells"] if c.get("cell_type") == "code")

    source = CELL_TEMPLATE.format(scale=args.scale, tilt=args.tilt,
                                  tree_w=SHIPPED_TREE_W * args.scale,
                                  members=TREE_MEMBERS)
    cell = {"cell_type": "code", "execution_count": None, "metadata": {},
            "outputs": [], "source": source.splitlines(keepends=True)}
    nb["cells"].append(cell)

    text = (json.dumps(nb, ensure_ascii=False, indent=1) + "\n").replace("\r\n", "\n")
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
        "overrides": {"TILT_K": args.tilt,
                      "BLEND_WEIGHTS.tree_weight_each": SHIPPED_TREE_W * args.scale,
                      "BLEND_WEIGHTS.base": 1.0},
        "code_cells_before": n_code_before,
        "code_cells_after": n_code_before + 1,
        "causal_note": "changes two module-level constants only; no new data source, no query, no label in the factor, no exposure, no date arithmetic, no in-notebook fit; inherits W070's dual-gate PASS inputs",
        "evidence": args.evidence,
        "evidence_required_before_submission": [
            "Q1 + Q2 + Q3 out-of-sample replication of the joint rule (ic_ir UP, turnover DOWN, rank IC not materially down)",
            "python scripts/audit_causality.py <candidate>.ipynb -> PASS",
            "cloud validate_candidate_runtime3.py <candidate>.ipynb future <report>.json -> verdict PASS",
            "cloud validate_candidate_runtime3.py <candidate>.ipynb short <report>.json -> all_checks_pass true",
            "cloud dual SHA verification of the uploaded notebook",
            "five-year / equivalent coverage, duplicate-key, NaN and inf checks",
            "same-instant quota + leaderboard + score snapshot before submitting",
        ],
        "submission_decision": "NOT SUBMITTED: candidate prepared only, all gates pending",
    }
    (out_dir / "build.json").write_text(
        json.dumps(build, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(build, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
