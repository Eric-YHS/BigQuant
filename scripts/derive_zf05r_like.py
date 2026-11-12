"""Derive a strict-causal ZF05r-like candidate from the clean W070 parent.

This is a research candidate only.  The appended cell changes only fixed
parameters and applies an intraday lagged extreme-group adjustment using the
previous section for the same instrument.  It must pass all runtime gates
before any upload or submission.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
from pathlib import Path


CELL = r'''# --- strict-causal ZF05r-like parameter and lagged-extreme adjustment ---
# Fixed parameter changes are evaluated by the existing causal W070 pipeline.
# The adjustment uses only the immediately preceding same-day section for each
# instrument; the first section has no previous value and receives no change.
TRIM_MIDDLE = 0.37
TILT_K = -0.6
EWMA_ALPHA = 1.0
EXTREME_LAG_BAND = 0.10
EXTREME_LAG_BONUS = 0.5

import pandas as _zf_pd
import numpy as _zf_np

_zf_inner_main = main

def main(datasources, start_date, end_date):
    result = _zf_inner_main(datasources, start_date, end_date)
    frame = result[['date', 'instrument', 'factor']].copy()
    frame['date'] = _zf_pd.to_datetime(frame['date'])
    frame['instrument'] = frame['instrument'].astype(str)
    frame['_day'] = frame['date'].dt.normalize()
    frame = frame.sort_values(['instrument', '_day', 'date'], kind='mergesort')
    frame['_prev_factor'] = frame.groupby(['instrument', '_day'], sort=False)['factor'].shift(1)
    frame['_prev_date'] = frame.groupby(['instrument', '_day'], sort=False)['date'].shift(1)
    previous = frame.loc[frame['_prev_date'].notna(),
                         ['date', 'instrument', '_prev_date', '_prev_factor']].copy()
    previous['_prev_rank'] = previous.groupby('_prev_date', sort=False)['_prev_factor'].rank(pct=True)
    frame = frame.merge(previous[['date', 'instrument', '_prev_rank']],
                        on=['date', 'instrument'], how='left', validate='one_to_one')
    rank = frame['_prev_rank'].to_numpy(dtype=float)
    adjustment = _zf_np.where(rank <= EXTREME_LAG_BAND, EXTREME_LAG_BONUS,
                              _zf_np.where(rank >= 1.0 - EXTREME_LAG_BAND,
                                           -EXTREME_LAG_BONUS, 0.0))
    adjustment[~_zf_np.isfinite(rank)] = 0.0
    frame['factor'] = frame['factor'].to_numpy(dtype=float) + adjustment
    grouped = frame.groupby('date')['factor']
    centre = grouped.transform('mean')
    scale = grouped.transform('std').replace(0.0, 1.0).fillna(1.0)
    frame['factor'] = (frame['factor'] - centre) / scale
    frame = frame.sort_values(['date', 'instrument'], kind='mergesort')
    return frame[['date', 'instrument', 'factor']].reset_index(drop=True)
'''


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--parent', default='submissions/W070-20261105-prepared/W070.ipynb')
    parser.add_argument('--output', default='submissions/W079-20261113-prepared/W079.ipynb')
    args = parser.parse_args()
    parent = Path(args.parent)
    output = Path(args.output)
    notebook = json.loads(parent.read_text(encoding='utf-8'))
    candidate = copy.deepcopy(notebook)
    candidate['cells'].append({'cell_type': 'code', 'execution_count': None,
                               'metadata': {}, 'outputs': [],
                               'source': CELL.splitlines(keepends=True)})
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(candidate, ensure_ascii=False, indent=1) + '\n', encoding='utf-8')
    digest = hashlib.sha256(output.read_bytes()).hexdigest()
    print(json.dumps({'candidate': 'W079', 'parent': str(parent),
                      'output': str(output), 'cells': len(candidate['cells']),
                      'file_sha256': digest}, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
