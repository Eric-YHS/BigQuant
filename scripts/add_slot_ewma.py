"""Append a causal intraday EWMA cell (smoothing along the 16 slots of one day).

Why: the panel says the delivered factor churns 0.77 units of z per section, and most of that
churn is inside the day.  A causal EWMA along the slots of the same day is closed information
(slot t only ever sees slots <= t) and is the only knob that moved turnover without touching
IC in the 2024 panel:

    base          ic 0.03375  icir 0.7361  sh 32.83  to 0.7724  dd 0.0652
    alpha 0.7     ic 0.03347  icir 0.6943  sh 31.43  to 0.6029  dd 0.0717
    alpha 0.5     ic 0.03203  icir 0.6399  sh 28.85  to 0.4766  dd 0.1046

Usage:
    python scripts/add_slot_ewma.py --dir submissions/W041-20261102-prepared --alpha 0.5
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

CELL = r'''# --- causal intraday EWMA along the slots (appended cell) ---
import pandas as _pdt

EWMA_ALPHA = __A__
_ewma_inner_main = main


def main(datasources, start_date, end_date):
    result = _ewma_inner_main(datasources, start_date, end_date)
    frame = result[['date', 'instrument', 'factor']].copy()
    frame['date'] = _pdt.to_datetime(frame['date'])
    frame['instrument'] = frame['instrument'].astype(str)
    frame['_day'] = frame['date'].dt.normalize()
    frame = frame.sort_values(['instrument', '_day', 'date'], kind='mergesort')
    frame['factor'] = (frame.groupby(['instrument', '_day'], sort=False)['factor']
                       .transform(lambda s: s.ewm(alpha=EWMA_ALPHA, adjust=False).mean()))
    grouped = frame.groupby('date')['factor']
    centre = grouped.transform('mean')
    scale = grouped.transform('std').replace(0.0, 1.0).fillna(1.0)
    frame['factor'] = (frame['factor'] - centre) / scale
    frame = frame.sort_values(['date', 'instrument'], kind='mergesort')
    print('EWMA_DIAG alpha=%.2f rows=%d sections=%d std=%.6f'
          % (EWMA_ALPHA, len(frame), frame['date'].nunique(), frame['factor'].std()))
    return frame[['date', 'instrument', 'factor']].reset_index(drop=True)
'''


def digest(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('--dir', required=True)
    ap.add_argument('--alpha', type=float, default=0.5)
    args = ap.parse_args()

    out_dir = Path(args.dir)
    notebooks = sorted(out_dir.glob('*.ipynb'))
    if len(notebooks) != 1:
        raise SystemExit('expected exactly one notebook in %s' % out_dir)
    target = notebooks[0]
    notebook = json.loads(target.read_text(encoding='utf-8'))
    before = [json.dumps(c, sort_keys=True, ensure_ascii=False) for c in notebook['cells']]
    joined = ''.join(''.join(c['source']) for c in notebook['cells'])
    if 'EWMA_ALPHA' in joined:
        raise SystemExit('notebook already carries the EWMA cell')
    body = CELL.replace('__A__', repr(float(args.alpha)))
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
        'ewma_alpha': float(args.alpha),
    })
    (out_dir / 'build.json').write_text(json.dumps(record, ensure_ascii=False, indent=2) + '\n',
                                        encoding='utf-8')
    print(json.dumps({'candidate': record['candidate'], 'cells': record['cells'],
                      'file_bytes': record['file_bytes'],
                      'code_sha256': record['code_sha256'],
                      'file_sha256': record['file_sha256'],
                      'ewma_alpha': record['ewma_alpha']}, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
