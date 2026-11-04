"""Append a no-trade band on top of W046: freeze a name's score unless it moves more than BAND.

Turnover is spent by names whose score barely changes between adjacent sections; freezing
those keeps the ordering almost intact (offline: rank IC 0.0524 -> 0.0520, ICIR 0.831 ->
0.820) while cutting the average step (0.576 -> 0.542).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

CELL = '''# --- no-trade band on the finished panel (appended cell) ---
import numpy as _bd_np

BAND = __BAND__
_bd_inner_main = main


def main(datasources, start_date, end_date):
    result = _bd_inner_main(datasources, start_date, end_date)
    frame = result[['date', 'instrument', 'factor']].copy()
    frame = frame.sort_values(['instrument', 'date'], kind='mergesort').reset_index(drop=True)
    values = frame['factor'].to_numpy(dtype=float)
    instruments = frame['instrument'].to_numpy()
    if not _bd_np.isfinite(values).all():
        raise ValueError('Band input must be finite')
    out = values.copy()
    previous = _bd_np.nan
    last = None
    frozen = 0
    for i in range(len(values)):
        name = instruments[i]
        if name != last:
            previous = _bd_np.nan
            last = name
        if _bd_np.isfinite(previous) and abs(values[i] - previous) < float(BAND):
            out[i] = previous
            frozen += 1
        previous = out[i]
    frame['factor'] = out
    grouped = frame.groupby('date')['factor']
    centre = grouped.transform('mean')
    scale = grouped.transform('std').replace(0.0, 1.0).fillna(1.0)
    frame['factor'] = (frame['factor'] - centre) / scale
    frame = frame.sort_values(['date', 'instrument'], kind='mergesort').reset_index(drop=True)
    print('BAND_DIAG band=%.2f rows=%d frozen=%d (%.1f%%)'
          % (float(BAND), len(frame), frozen, 100.0 * frozen / max(len(frame), 1)))
    return frame[['date', 'instrument', 'factor']]
'''

MARK = "no-trade band"


def main(src: str, dst: str, band: float = 0.25) -> None:
    nb = json.loads(Path(src).read_text(encoding="utf-8"))
    for c in nb["cells"]:
        if MARK in "".join(c["source"]):
            raise SystemExit("cell already present")
    nb["cells"].append({"cell_type": "code", "execution_count": None,
                        "id": "band", "metadata": {}, "outputs": [],
                        "source": CELL.replace("__BAND__", repr(float(band))).splitlines(keepends=True)})
    Path(dst).parent.mkdir(parents=True, exist_ok=True)
    Path(dst).write_text(json.dumps(nb, ensure_ascii=False), encoding="utf-8")
    print("wrote", dst, "cells", len(nb["cells"]),
          "code cells", sum(1 for c in nb["cells"] if c["cell_type"] == "code"))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], float(sys.argv[3]) if len(sys.argv) > 3 else 0.25)
