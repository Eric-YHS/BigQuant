"""Append a risk-tilt cell: weight each name by the rank of its trailing volatility.

Why: the served factor gives every stock the same weight inside a section, so the raw Pearson
IC the public board reports is dominated by the high-volatility tail.  Multiplying the factor
by exp(k * (rank(vol) - 0.5) * 2) with k < 0 down-weights that tail.  Measured on the
2024-2025 panel of the W024 assembly:

    served     ic 0.04116  icir 0.327  sh 13.6  to 0.887  dd 2.06
    k = -0.8   ic 0.03576  icir 0.354  sh 16.6  to 0.817  dd 1.17
    k = -1.3   ic 0.03156  icir 0.356  sh 16.8  to 0.736  dd 0.89

The slot feature frame only exposes 48 columns (no `rv_5d`), and the exposure table's RESVOL
ranks only 0.40 against realised vol, so the proxy has to come from the label table.  One
filtered query pulls just the 15:00 rows (1/16 of the table); a 5-day rolling standard
deviation shifted two days is strictly closed information.  Any failure returns the untilted
factor.

Usage:
    python scripts/add_risk_tilt.py --dir submissions/W035-20261102-prepared --k -0.9
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

CELL = r'''# --- trailing-volatility risk tilt (appended cell) ---
import numpy as _npt
import pandas as _pdt

TILT_K = __K__
TILT_LOOKBACK_DAYS = 30
TILT_WINDOW = 5
TILT_LAG_DAYS = 2
_tilt_inner_main = main


def _tilt_vol(lo, hi):
    import dai as _dai
    frame = _dai.query(
        "SELECT date, instrument, return_rate FROM cpt_gifp_2026_return "
        "WHERE strftime(date, '%H%M') = '1500'",
        filters={'date': [str(lo)[:10], str(hi)[:10]]}).df()
    frame['day'] = _pdt.to_datetime(frame['date']).dt.normalize()
    frame['instrument'] = frame['instrument'].astype(str)
    daily = (frame.groupby(['instrument', 'day'], as_index=False)['return_rate'].mean()
             .sort_values(['instrument', 'day']))
    daily['tilt_vol'] = (daily.groupby('instrument')['return_rate']
                         .transform(lambda x: x.rolling(TILT_WINDOW, min_periods=3)
                                    .std().shift(TILT_LAG_DAYS)))
    return daily[['day', 'instrument', 'tilt_vol']]


def _tilt_standardise(values, dates):
    series = _pdt.Series(_npt.asarray(values, dtype=float))
    grouped = series.groupby(dates)
    spread = grouped.transform('std').replace(0, _npt.nan)
    series = (series - grouped.transform('mean')) / spread
    return series.to_numpy(dtype=float)


def main(datasources, start_date, end_date):
    result = _tilt_inner_main(datasources, start_date, end_date)
    result = result[['date', 'instrument', 'factor']].copy()
    result['date'] = _pdt.to_datetime(result['date'])
    result['instrument'] = result['instrument'].astype(str)
    try:
        lo = _pdt.Timestamp(start_date) - _pdt.Timedelta(days=TILT_LOOKBACK_DAYS)
        hi = _pdt.Timestamp(end_date) + _pdt.Timedelta(days=2)
        vol = _tilt_vol(lo.strftime('%Y-%m-%d'), hi.strftime('%Y-%m-%d'))
        merged = result.assign(day=result['date'].dt.normalize()).merge(
            vol, on=['day', 'instrument'], how='left')
        hit = float(merged['tilt_vol'].notna().mean())
        print('TILT_DIAG rows=%d vol_rows=%d hit=%.3f k=%.2f' % (
            len(result), len(vol), hit, TILT_K))
        if hit < 0.5:
            return result
        grouped = merged.groupby('date')['tilt_vol']
        rank = (grouped.rank(method='average') - 0.5) / grouped.transform('count').replace(0, _npt.nan)
        rank = rank.fillna(0.5).to_numpy(dtype=float)
        weight = _npt.exp(TILT_K * (rank - 0.5) * 2.0)
        merged['factor'] = _tilt_standardise(
            merged['factor'].to_numpy(dtype=float) * weight, merged['date'])
        merged['factor'] = merged['factor'].fillna(0.0)
    except Exception as exc:
        print('TILT_SKIP %r' % (exc,))
        return result
    return merged[['date', 'instrument', 'factor']].sort_values(
        ['date', 'instrument']).reset_index(drop=True)
'''


def digest(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('--dir', required=True)
    ap.add_argument('--k', type=float, default=-0.9)
    args = ap.parse_args()

    out_dir = Path(args.dir)
    notebooks = sorted(out_dir.glob('*.ipynb'))
    if len(notebooks) != 1:
        raise SystemExit('expected exactly one notebook in %s' % out_dir)
    target = notebooks[0]
    notebook = json.loads(target.read_text(encoding='utf-8'))
    before = [json.dumps(c, sort_keys=True, ensure_ascii=False) for c in notebook['cells']]
    if any('TILT_K' in ''.join(c['source']) for c in notebook['cells']):
        raise SystemExit('notebook already carries the tilt cell')
    body = CELL.replace('__K__', repr(float(args.k)))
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
        'risk_tilt_k': float(args.k),
        'risk_tilt_source': 'cpt_gifp_2026_return 15:00 rows, 5d std, lag 2',
    })
    (out_dir / 'build.json').write_text(json.dumps(record, ensure_ascii=False, indent=2) + '\n',
                                        encoding='utf-8')
    print(json.dumps({k: record[k] for k in ('candidate', 'cells', 'file_bytes', 'code_sha256',
                                             'file_sha256', 'risk_tilt_k')},
                     ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
