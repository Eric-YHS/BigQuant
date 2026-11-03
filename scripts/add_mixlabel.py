"""Append a cell that retargets the rolling base ridge on a mixed label.

target = z(next-day same-clock return) + z(15-minute forward return)

The second term has ~6x better signal-to-noise (same 15-minute return against a 15-minute
horizon instead of a one-day horizon), so the fast component is estimated more sharply while
the first term keeps the slow component that the competition label actually pays for.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

CELL = '''# --- mixed-label retarget for the rolling base ridge (appended cell) ---
import numpy as _ml_np
import pandas as _ml_pd

_ml_original_pairs = slot_training_pairs


def _ml_z(values, dates):
    series = _ml_pd.Series(_ml_np.asarray(values, dtype=float))
    grouped = series.groupby(dates)
    return ((series - grouped.transform('mean'))
            / grouped.transform('std').replace(0, _ml_np.nan)).to_numpy()


def slot_training_pairs(features, prices, calendar, cutoff, min_names=180):
    cutoff = _ml_pd.Timestamp(cutoff)
    keys = ['date', 'instrument']
    slots = list(SLOT_TIMES)
    order = {name: i for i, name in enumerate(slots)}
    days = _ml_pd.DatetimeIndex(calendar).normalize().unique().sort_values()
    days = days[days < cutoff]
    number = _ml_pd.Series(_ml_np.arange(len(days)), index=days)
    past = prices.loc[prices.date.lt(cutoff) & prices.price.gt(0) & _ml_np.isfinite(prices.price)].copy()
    past['day_index'] = past.date.dt.normalize().map(number)
    past['clock'] = past.date.dt.strftime('%H%M')
    past = past.dropna(subset=['day_index'])
    past = past.loc[past.clock.isin(order)]
    far = past[['instrument', 'clock', 'day_index', 'date', 'price']].copy()
    far['day_index'] -= 1
    far = far.rename(columns={'date': 'far_date', 'price': 'far_price'})
    past['nxt'] = past.clock.map(lambda c: slots[order[c] + 1] if order[c] + 1 < len(slots) else None)
    near = past.loc[past.nxt.notna(), ['instrument', 'day_index', 'nxt', 'date', 'price']].rename(
        columns={'nxt': 'clock', 'date': 'near_date', 'price': 'near_price'})
    origins = features.loc[features.date.lt(cutoff)].merge(
        past[['date', 'instrument', 'day_index', 'clock']], on=keys, validate='one_to_one')
    out = origins.merge(far, on=['instrument', 'clock', 'day_index'], validate='one_to_one')
    out = out.merge(near, on=['instrument', 'day_index', 'clock'], how='left', validate='one_to_one')
    out['r_far'] = out.far_price / out.price - 1
    out['r_near'] = out.near_price / out.price - 1
    ok = _ml_np.isfinite(out.r_far) & (out.far_date > out.date)
    out = out.loc[ok].copy()
    out['return_value'] = (_ml_z(out.r_far, out.date)
                           + _ml_np.nan_to_num(_ml_z(out.r_near, out.date), nan=0.0))
    count = out.groupby('date').return_value.transform('count')
    return out.loc[count >= min_names].sort_values(keys).reset_index(drop=True)
'''

MIX_LABEL = CELL


def main(src: str, dst: str) -> None:
    nb = json.loads(Path(src).read_text(encoding="utf-8"))
    cells = [c for c in nb["cells"] if c["cell_type"] == "code"]
    for c in cells:
        if "mixed-label retarget" in "".join(c["source"]):
            raise SystemExit("cell already present")
    nb["cells"].append({"cell_type": "code", "execution_count": None,
                        "id": "mixlabel", "metadata": {}, "outputs": [],
                        "source": MIX_LABEL.splitlines(keepends=True)})
    Path(dst).parent.mkdir(parents=True, exist_ok=True)
    Path(dst).write_text(json.dumps(nb, ensure_ascii=False), encoding="utf-8")
    print("wrote", dst, "cells", len(nb["cells"]))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
