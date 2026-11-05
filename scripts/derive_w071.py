"""Derive a NEW candidate from the FROZEN clean baseline W070 by appending a
purely causal no-trade band as the final cell.

W070 is never modified. The appended cell reuses only the immediately preceding
section of the same instrument, so it cannot read any future information. It
contains no SQL, no exposure query, no label query, no date arithmetic and no
in-notebook fitting.

Usage:
    python scripts/derive_w071.py --band 0.25
    python scripts/derive_w071.py --band 0.35 --reset daily --name W072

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

CELL_TEMPLATE = '''# --- causal no-trade band on the finished panel (W071 appended cell) ---
# Derived from the purely causal W057 post-processing step, re-applied to the
# CLEAN W070 baseline. out[i] may only reuse out[i-1] for the SAME instrument;
# the chain runs strictly forward in time. No future slot, no label, no query.
import numpy as _bd_np

BAND = {band}
BAND_RESET = {reset!r}
_bd_inner_main = main


def main(datasources, start_date, end_date):
    result = _bd_inner_main(datasources, start_date, end_date)
    frame = result[['date', 'instrument', 'factor']].copy()
    frame = frame.sort_values(['instrument', 'date'], kind='mergesort').reset_index(drop=True)
    values = frame['factor'].to_numpy(dtype=float)
    instruments = frame['instrument'].to_numpy()
    if not _bd_np.isfinite(values).all():
        raise ValueError('Band input must be finite')
    days = (frame['date'].dt.normalize().to_numpy()
            if BAND_RESET == 'daily' else None)
    out = values.copy()
    previous = _bd_np.nan
    last = None
    last_day = None
    frozen = 0
    for i in range(len(values)):
        name = instruments[i]
        if name != last or (days is not None and days[i] != last_day):
            previous = _bd_np.nan
            last = name
        if BAND > 0 and _bd_np.isfinite(previous) and abs(values[i] - previous) < float(BAND):
            out[i] = previous
            frozen += 1
        previous = out[i]
        if days is not None:
            last_day = days[i]
    frame['factor'] = out
    grouped = frame.groupby('date')['factor']
    centre = grouped.transform('mean')
    scale = grouped.transform('std').replace(0.0, 1.0).fillna(1.0)
    frame['factor'] = (frame['factor'] - centre) / scale
    frame = frame.sort_values(['date', 'instrument'], kind='mergesort').reset_index(drop=True)
    print('BAND_DIAG band=%.2f reset=%s rows=%d frozen=%d (%.1f%%)'
          % (float(BAND), BAND_RESET, len(frame), frozen,
             100.0 * frozen / max(len(frame), 1)))
    return frame[['date', 'instrument', 'factor']]
'''


def notebook_code(nb: dict) -> str:
    """Same SHA convention as scripts/set_params.py: code cells joined by \\n."""
    cells = ["".join(c.get("source", [])) for c in nb["cells"]
             if c.get("cell_type") == "code"]
    return "\n".join(cells)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--band", type=float, default=0.25)
    ap.add_argument("--reset", choices=["chain", "daily"], default="chain")
    ap.add_argument("--name", default="W071")
    args = ap.parse_args()
    if not 0.0 <= args.band <= 2.0:
        raise SystemExit("band must be in [0, 2]")

    nb = json.loads(PARENT.read_text(encoding="utf-8"))
    parent_bytes = PARENT.read_bytes()
    parent_code = notebook_code(nb)
    n_code_before = sum(1 for c in nb["cells"] if c.get("cell_type") == "code")

    source = CELL_TEMPLATE.format(band=args.band, reset=args.reset)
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
        "overrides": {"BAND": args.band, "BAND_RESET": args.reset},
        "code_cells_before": n_code_before,
        "code_cells_after": n_code_before + 1,
        "causal_note": "appended cell reuses only the previous section of the same instrument; no future slot, no exposure, no return_rate, no query, no in-notebook fit",
        "gates_required": [
            "python scripts/audit_causality.py <candidate>.ipynb -> PASS",
            "cloud validate_candidate_runtime3.py <candidate>.ipynb future <report>.json -> verdict PASS",
            "cloud validate_candidate_runtime3.py <candidate>.ipynb short <report>.json -> all_checks_pass true",
        ],
        "submission_decision": "NOT SUBMITTED: pending dual gate and official five metrics",
    }
    (out_dir / "build.json").write_text(
        json.dumps(build, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(build, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
