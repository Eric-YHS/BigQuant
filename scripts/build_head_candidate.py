"""Build a candidate that adds a freshly trained rank-target head to the blend.

The six sealed heads are fixed weight tables.  Offline we can train our own head
on the kernel's own 48 features and a cross-sectional-rank label, which scores
0.0574 rank IC against 0.0399 for `c_lin` on 2024-2025 and 0.0826 against 0.0687
for `c_clf25` on 2022-2023.  Shipping it needs the features at prediction time,
but the kernel already builds exactly those features inside `_base_main`, so the
appended cell wraps `prepare_slot_features` instead of querying the bars twice:
the head costs a 48-term dot product and nothing else.

Usage:
    python scripts/build_head_candidate.py --name W018 --parent M070 \
        --out-dir submissions/W018-20261031-prepared --weights weights.npz \
        --blend base=1.1667,c_lin=0.3333,c_gb=0.3333,c_clf5=0.3333,c_clf12=0.3333,c_clf25=0.6667,c_book=0.3333,head=0.8167
"""
from __future__ import annotations

import argparse
import base64
import hashlib
import json
import zlib
from pathlib import Path

import numpy as np

ASSETS = ['base', 'c_lin', 'c_gb', 'c_clf5', 'c_clf12', 'c_clf25', 'c_book', 'head', 'consensus']
TREES = ['c_lin', 'c_gb', 'c_clf5', 'c_clf12', 'c_clf25', 'c_book']

CELL = r'''# --- fresh rank-target head + component-neutral blend (appended cell) ---
import base64 as _b64
import zlib as _zlib

import numpy as _npr
import pandas as _pdr

BLEND_WEIGHTS = __WEIGHTS__
BLEND_WHOLE = __WHOLE__
CLIP = __CLIP__
POWER = __POWER__
KEEP_SLOTS = __SLOTS__
TRIM_MIDDLE = __TRIM__
RISK_LAG = __LAG__
RISK_INDUSTRY = __INDUSTRY__
RISK_MIN_NAMES = 150
RISK_STYLES = ['SIZE', 'BETA', 'MOMENTUM', 'RESVOL', 'SIZENL', 'BTOP', 'LIQUIDTY',
               'EARNYILD', 'GROWTH', 'LEVERAGE']
HEAD_COLUMNS = list(FEATURES)
HEAD_SLOT_INDEX = {name: i for i, name in enumerate(SLOT_TIMES)}
HEAD_WEIGHTS = _npr.frombuffer(_zlib.decompress(_b64.b64decode(__BLOB__)),
                               dtype='<f4').reshape(16, len(HEAD_COLUMNS))
_head_parts = []
_head_original_prepare = prepare_slot_features


def _head_prepare(raw, days):
    out = _head_original_prepare(raw, days)
    slot = out['date'].dt.strftime('%H%M').map(HEAD_SLOT_INDEX)
    if slot.isna().any():
        raise ValueError('Head features contain an unknown slot label')
    values = _npr.nan_to_num(out[HEAD_COLUMNS].to_numpy(dtype=_npr.float64), nan=0.0)
    score = _npr.einsum('ij,ij->i', values, HEAD_WEIGHTS[slot.to_numpy()])
    _head_parts.append(_pdr.DataFrame({'date': out['date'].to_numpy(),
                                       'instrument': out['instrument'].astype(str).to_numpy(),
                                       'head': score}))
    return out


prepare_slot_features = _head_prepare


def _head_exposure(lo, hi):
    import dai as _dai
    frame = _dai.query(
        "SELECT date, instrument, " + ', '.join(RISK_STYLES) + ", industry_level1_code "
        "FROM cpt_gifp_2026_exposure",
        filters={'date': [str(lo)[:10], str(hi)[:10]]}).df()
    frame['day'] = _pdr.to_datetime(frame['date']).dt.normalize()
    frame['instrument'] = frame['instrument'].astype(str)
    frame = frame.dropna(subset=RISK_STYLES + ['industry_level1_code'])
    days = _npr.sort(frame['day'].unique())
    shift = {d: days[i - RISK_LAG] for i, d in enumerate(days) if i >= RISK_LAG}
    frame['day'] = frame['day'].map(shift)
    frame = frame.dropna(subset=['day']).drop(columns=['date'])
    return frame.drop_duplicates(['day', 'instrument']).reset_index(drop=True)


def _head_z(frame, columns):
    out = frame.copy()
    for name in columns:
        grouped = out.groupby('date')[name]
        spread = grouped.transform('std')
        out[name] = ((out[name] - grouped.transform('mean'))
                     / spread.where(spread > 0)).fillna(0.0)
    return out


def _head_residualise(frame, exposure, members=None):
    columns = ([a for a in BLEND_WEIGHTS if a in frame.columns and BLEND_WEIGHTS[a] != 0]
               if members is None else list(members))
    frame = frame.merge(exposure, on=['day', 'instrument'], how='left')
    covered = (frame[RISK_STYLES].notna().all(axis=1)
               & frame['industry_level1_code'].notna()
               & frame[columns].notna().all(axis=1))
    values = frame[columns].to_numpy(float)
    residual = values.copy()
    applied = 0
    for _, g in frame.groupby('date', sort=True):
        mask = covered.loc[g.index].to_numpy()
        if int(mask.sum()) < RISK_MIN_NAMES:
            continue
        sub = g.loc[mask]
        styles = sub[RISK_STYLES].to_numpy(float)
        scale = styles.std(axis=0)
        styles = (styles - styles.mean(axis=0)) / _npr.where(scale > 1e-12, scale, 1.0)
        blocks = [_npr.ones((len(sub), 1)), styles]
        if RISK_INDUSTRY:
            blocks.append(_pdr.get_dummies(sub['industry_level1_code'].astype(str),
                                           drop_first=True, dtype=float).to_numpy())
        design = _npr.column_stack(blocks)
        target = sub[columns].to_numpy(float)
        beta, *_ = _npr.linalg.lstsq(design, target, rcond=1e-10)
        residual[sub.index.to_numpy()] = target - design @ beta
        applied += 1
    out = frame[['date', 'instrument']].copy()
    for i, name in enumerate(columns):
        out[name] = residual[:, i]
    print('HEAD_NEUTRAL applied=%d assets=%d' % (applied, len(columns)))
    return out, columns


def main(datasources, start_date, end_date):
    start, end = _bounds(start_date, end_date)
    _head_parts.clear()
    base = _base_main(datasources, start.normalize(), end)
    base = base[['date', 'instrument', 'factor']].rename(columns={'factor': 'base'})
    comp = tree_components_main(datasources, start.normalize(), end)
    frame = base.merge(comp, on=['date', 'instrument'], how='left')
    if _head_parts:
        head = _pdr.concat(_head_parts, ignore_index=True)
        head = head.loc[head.date.ge(start) & head.date.le(end)]
        head = head.drop_duplicates(['date', 'instrument'])
        frame = frame.merge(head, on=['date', 'instrument'], how='left')
        print('HEAD_CAPTURED blocks=%d rows=%d filled=%d'
              % (len(_head_parts), len(head), int(frame['head'].notna().sum())))
    else:
        frame['head'] = _npr.nan
        print('HEAD_CAPTURED blocks=0 rows=0 filled=0')
    frame['day'] = _pdr.to_datetime(frame['date']).dt.normalize()
    if 'consensus' in BLEND_WEIGHTS:
        values = frame[TREES].astype(float)
        grouped = values.groupby(frame['date'])
        pct = (grouped.rank(method='average') - .5) / grouped.transform('count').replace(0, _npr.nan)
        ordered = _npr.sort(pct.to_numpy(dtype=float), axis=1)
        frame['consensus'] = ordered[:, 1:5].mean(axis=1)

    lo = start.normalize() - _pdr.Timedelta(days=10 * (RISK_LAG + 1) + 30)
    exposure = _head_exposure(lo, end)
    members = [a for a in BLEND_WEIGHTS if a in frame.columns and BLEND_WEIGHTS[a] != 0]
    frame = _head_z(frame, members)
    raw = _npr.zeros(len(frame))
    for name in members:
        raw += float(BLEND_WEIGHTS[name]) * frame[name].to_numpy(float)
    crude = frame[['date', 'instrument', 'day']].copy()
    crude['factor'] = raw
    parts, _ = _head_residualise(crude, exposure, ['factor'])
    parts = _head_z(parts, ['factor'])
    if POWER != 1.0:
        _v = parts['factor'].to_numpy(float)
        parts['factor'] = _npr.sign(_v) * _npr.abs(_v) ** float(POWER)
    if CLIP:
        parts['factor'] = parts['factor'].clip(-float(CLIP), float(CLIP))
    out = parts[['date', 'instrument', 'factor']]
    out = out.loc[out.date.ge(start) & out.date.le(end)]
    if KEEP_SLOTS:
        out = out.loc[out.date.dt.strftime('%H%M').isin(KEEP_SLOTS)]
        print('SLOT_FILTER kept=%s rows=%d' % (','.join(KEEP_SLOTS), len(out)))
    if TRIM_MIDDLE > 0:
        grouped = out.groupby('date')['factor']
        rank = (grouped.rank(method='average') - 0.5) / grouped.transform('count')
        cut = (1.0 - float(TRIM_MIDDLE)) / 2.0
        keep = (rank <= cut) | (rank >= 1.0 - cut)
        print('TRIM_MIDDLE drop=%.2f kept=%d of %d' % (float(TRIM_MIDDLE), int(keep.sum()), len(out)))
        out = out.loc[keep]
        print('TRIM_COVERAGE min_present=%d' % int(out.groupby('date').size().min()))
    return out.sort_values(['date', 'instrument']).reset_index(drop=True)
'''


def digest(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def encode_weights(path: Path) -> str:
    blob = np.load(path)
    features = [str(f) for f in blob['features']]
    matrix = np.asarray(blob['residrank'], dtype='<f4')
    if matrix.shape != (16, len(features)):
        raise ValueError('unexpected weight shape %s' % (matrix.shape,))
    packed = zlib.compress(matrix.tobytes(), 9)
    print(json.dumps({'head_features': len(features), 'shape': list(matrix.shape),
                      'packed_bytes': len(packed),
                      'head_sha256': digest(matrix.tobytes())}, indent=2))
    return repr(base64.b64encode(packed).decode('ascii'))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('--parent', required=True)
    ap.add_argument('--name', required=True)
    ap.add_argument('--out-dir', required=True)
    ap.add_argument('--weights', required=True, help='npz with residrank matrix + feature names')
    ap.add_argument('--blend', required=True)
    ap.add_argument('--lag', type=int, default=2)
    ap.add_argument('--industries', type=int, default=1)
    ap.add_argument('--whole', type=int, default=1)
    ap.add_argument('--clip', type=float, default=0.0)
    ap.add_argument('--power', type=float, default=1.0)
    ap.add_argument('--slots', default='', help='comma separated HHMM subset')
    ap.add_argument('--trim', type=float, default=0.0,
                    help='fraction of names dropped from the cross-sectional middle')
    args = ap.parse_args()

    blend = {}
    for item in args.blend.split(','):
        key, value = item.split('=')
        if key not in ASSETS:
            raise SystemExit(f'unknown asset {key}')
        blend[key] = float(value)
    if not any(value != 0 for value in blend.values()):
        raise SystemExit('at least one nonzero weight required')

    parent = sorted(Path('submissions').glob(f'{args.parent}-*/{args.parent}.ipynb'))
    if not parent:
        raise SystemExit(f'parent notebook for {args.parent} not found')
    parent_path = parent[-1]
    notebook = json.loads(parent_path.read_text(encoding='utf-8'))
    cells = [c for c in notebook['cells'] if c['cell_type'] == 'code']
    if len(cells) != 2:
        raise SystemExit('expected the two frozen cells of M070')
    before = [''.join(c['source']) for c in cells]

    blob = encode_weights(Path(args.weights))
    body = (CELL.replace('__WEIGHTS__', repr(blend))
                .replace('__WHOLE__', 'True' if args.whole else 'False')
                .replace('__LAG__', str(args.lag))
                .replace('__INDUSTRY__', 'True' if args.industries else 'False')
                .replace('__CLIP__', repr(args.clip))
                .replace('__POWER__', repr(args.power))
                .replace('__SLOTS__', repr(tuple(x.strip() for x in args.slots.split(',') if x.strip())))
                .replace('__TRIM__', repr(float(args.trim)))
                .replace('__BLOB__', blob))

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    notebook['cells'] = notebook['cells'] + [{
        'cell_type': 'code', 'execution_count': None, 'metadata': {}, 'outputs': [],
        'source': body.splitlines(keepends=True)}]
    text = json.dumps(notebook, ensure_ascii=False, indent=1) + '\n'
    target = out_dir / f'{args.name}.ipynb'
    target.write_text(text, encoding='utf-8', newline='\n')

    reloaded = json.loads(target.read_text(encoding='utf-8'))
    after = [''.join(c['source']) for c in reloaded['cells'] if c['cell_type'] == 'code']
    code = '\n'.join(after)
    record = {
        'candidate': args.name,
        'parent': str(parent_path),
        'parent_cells': len(before),
        'cells': len(after),
        'parent_cells_unchanged': after[:len(before)] == before,
        'file_bytes': target.stat().st_size,
        'crlf': target.read_bytes().count(b'\r\n'),
        'code_sha256': digest(code.encode('utf-8')),
        'file_sha256': digest(target.read_bytes()),
        'blend': blend,
        'risk_lag_market_days': args.lag,
        'risk_industry_neutral': bool(args.industries),
        'neutralise_whole_blend': bool(args.whole),
        'final_clip': args.clip,
        'final_power': args.power,
        'keep_slots': [x.strip() for x in args.slots.split(',') if x.strip()],
        'trim_middle': args.trim,
    }
    (out_dir / 'build.json').write_text(json.dumps(record, ensure_ascii=False, indent=2) + '\n',
                                        encoding='utf-8')
    print(json.dumps(record, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
