"""Append a causal cross-day smoothing cell.

Why: the served factor is rebuilt every slot and every day from the same frozen model, so the
day-over-day churn of the cross-section is mostly estimation noise.  Averaging the factor with
its own previous N-1 days *at the same intraday slot* is strictly closed information (it only
uses earlier dates inside the delivered window) and cuts the turnover the board charges 10% for.

The cell runs after the risk tilt, so the factor it smooths is already style/industry neutral,
tail-powered and volatility tilted.  Each section is re-standardised afterwards so the eval sees
the same scale as before.

Usage:
    python scripts/add_day_smooth.py --dir submissions/W037-20261102-prepared --days 3
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

CELL = r'''# --- causal cross-day factor smoothing (appended cell) ---
import pandas as _pdt

SMOOTH_DAYS = __N__
_smooth_inner_main = main


def main(datasources, start_date, end_date):
    result = _smooth_inner_main(datasources, start_date, end_date)
    frame = result[['date', 'instrument', 'factor']].copy()
    frame['date'] = _pdt.to_datetime(frame['date'])
    frame['instrument'] = frame['instrument'].astype(str)
    frame['_slot'] = frame['date'].dt.strftime('%H%M')
    frame = frame.sort_values(['instrument', '_slot', 'date'], kind='mergesort')
    frame['factor'] = (frame.groupby(['instrument', '_slot'], sort=False)['factor']
                       .transform(lambda s: s.rolling(SMOOTH_DAYS, min_periods=1).mean()))
    grouped = frame.groupby('date')['factor']
    centre = grouped.transform('mean')
    scale = grouped.transform('std').replace(0.0, 1.0).fillna(1.0)
    frame['factor'] = (frame['factor'] - centre) / scale
    frame = frame.sort_values(['date', 'instrument'], kind='mergesort')
    print('SMOOTH_DIAG days=%d rows=%d sections=%d std=%.6f'
          % (SMOOTH_DAYS, len(frame), frame['date'].nunique(), frame['factor'].std()))
    return frame[['date', 'instrument', 'factor']].reset_index(drop=True)
'''


def digest(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('--dir', required=True)
    ap.add_argument('--days', type=int, default=3)
    args = ap.parse_args()

    out_dir = Path(args.dir)
    notebooks = sorted(out_dir.glob('*.ipynb'))
    if len(notebooks) != 1:
        raise SystemExit('expected exactly one notebook in %s' % out_dir)
    target = notebooks[0]
    notebook = json.loads(target.read_text(encoding='utf-8'))
    before = [json.dumps(c, sort_keys=True, ensure_ascii=False) for c in notebook['cells']]
    joined = ''.join(''.join(c['source']) for c in notebook['cells'])
    if 'SMOOTH_DAYS' in joined:
        raise SystemExit('notebook already carries the smoothing cell')
    if 'risk tilt' not in joined:
        raise SystemExit('smoothing must sit on top of the risk tilt cell')
    body = CELL.replace('__N__', str(int(args.days)))
    notebook['cells'].append({
        'cell_type': 'code', 'execution_count': None, 'metadata': {}, 'outputs': [],
        'source': body.splitlines(keepends=True)})
    target.write_text(json.dumps(notebook, ensure_ascii=False, indent=1) + '\n',
                      encoding='utf-8', newline='\n')

    check = json.loads(target.read_text(encoding='utf-8'))
    after = [json.dumps(c, sort_keys=True, ensure_ascii=False)
             for c in check['cells'][:len(before)]]
    if after != before:
        raise SystemExit('parent cells changed - refusing to continue')
    code = '\n'.join(''.join(c['source']) for c in check['cells'] if c['cell_type'] == 'code')
    record = json.loads((out_dir / 'build.json').read_text(encoding='utf-8'))
    record.update({
        'cells': len(check['cells']),
        'parent_cells_unchanged': True,
        'file_bytes': target.stat().st_size,
        'crlf': target.read_bytes().count(b'\r\n'),
        'code_sha256': digest(code.encode('utf-8')),
        'file_sha256': digest(target.read_bytes()),
        'smooth_days': int(args.days),
    })
    (out_dir / 'build.json').write_text(json.dumps(record, ensure_ascii=False, indent=2) + '\n',
                                        encoding='utf-8')
    print(json.dumps({k: record[k] for k in ('candidate', 'cells', 'file_bytes',
                                             'code_sha256', 'file_sha256', 'smooth_days')},
                     ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
