"""Append a cell that hands one weak slot the previous slot's factor.

The 2024 panel puts the 11:30 section far below its neighbours (IC 0.0204 vs 0.0310 for 11:15
and 0.0318 for 13:15, ICIR 0.389 vs 0.829 and 0.730), and replacing 11:30 with the 11:15
factor keeps the section IC while cutting panel turnover from 0.7724 to 0.7255 -- the only
change that moved turnover without paying for it:

    base        ic 0.03375  icir 0.7361  sh 32.83  to 0.7724  dd 0.0652
    11:30 fix   ic 0.03369  icir 0.7409  sh 32.88  to 0.7255  dd 0.0688

Usage:
    python scripts/add_slot_repair.py --dir submissions/W040-20261102-prepared \
        --slot 1130 --source 1115
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

CELL = r'''# --- hand one weak slot the previous slot's factor (appended cell) ---
import pandas as _pdt

REPAIR_SLOT = '__SLOT__'
REPAIR_FROM = '__FROM__'
REPAIR_OFFSET_MIN = __OFF__
_repair_inner_main = main


def main(datasources, start_date, end_date):
    result = _repair_inner_main(datasources, start_date, end_date)
    frame = result[['date', 'instrument', 'factor']].copy()
    frame['date'] = _pdt.to_datetime(frame['date'])
    frame['instrument'] = frame['instrument'].astype(str)
    frame['_slot'] = frame['date'].dt.strftime('%H%M')
    source = frame.loc[frame['_slot'] == REPAIR_FROM, ['date', 'instrument', 'factor']].copy()
    source['date'] = source['date'] + _pdt.Timedelta(minutes=REPAIR_OFFSET_MIN)
    source = source.rename(columns={'factor': '_replacement'})
    frame = frame.merge(source, on=['date', 'instrument'], how='left')
    hit = frame['_slot'].eq(REPAIR_SLOT) & frame['_replacement'].notna()
    frame.loc[hit, 'factor'] = frame.loc[hit, '_replacement']
    frame = frame.drop(columns=['_replacement', '_slot'])
    grouped = frame.groupby('date')['factor']
    centre = grouped.transform('mean')
    scale = grouped.transform('std').replace(0.0, 1.0).fillna(1.0)
    frame['factor'] = (frame['factor'] - centre) / scale
    frame = frame.sort_values(['date', 'instrument'], kind='mergesort').reset_index(drop=True)
    print('REPAIR_DIAG slot=%s from=%s replaced=%d rows=%d'
          % (REPAIR_SLOT, REPAIR_FROM, int(hit.sum()), len(frame)))
    return frame[['date', 'instrument', 'factor']]
'''


def digest(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('--dir', required=True)
    ap.add_argument('--slot', default='1130')
    ap.add_argument('--source', default='1115')
    ap.add_argument('--offset', type=int, default=15)
    args = ap.parse_args()

    out_dir = Path(args.dir)
    notebooks = sorted(out_dir.glob('*.ipynb'))
    if len(notebooks) != 1:
        raise SystemExit('expected exactly one notebook in %s' % out_dir)
    target = notebooks[0]
    notebook = json.loads(target.read_text(encoding='utf-8'))
    before = [json.dumps(c, sort_keys=True, ensure_ascii=False) for c in notebook['cells']]
    joined = ''.join(''.join(c['source']) for c in notebook['cells'])
    if 'REPAIR_SLOT' in joined:
        raise SystemExit('notebook already carries the repair cell')
    body = (CELL.replace('__SLOT__', args.slot)
                .replace('__FROM__', args.source)
                .replace('__OFF__', str(int(args.offset))))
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
        'repair_slot': args.slot,
        'repair_from': args.source,
    })
    (out_dir / 'build.json').write_text(json.dumps(record, ensure_ascii=False, indent=2) + '\n',
                                        encoding='utf-8')
    print(json.dumps({'candidate': record['candidate'], 'cells': record['cells'],
                      'file_bytes': record['file_bytes'],
                      'code_sha256': record['code_sha256'],
                      'file_sha256': record['file_sha256'],
                      'repair_slot': args.repair_slot if hasattr(record, 'repair_slot') else args.slot},
                     ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
