"""Build a candidate that neutralises each component first, then blends linearly.

M070 blends the legacy ensemble with a trimmed percentile consensus of six tree
heads.  If the IC-optimal weights change after neutralisation -- the components'
covariance is not preserved by the projection -- a plain weighted sum of the
neutralised components can beat the consensus.  This builder appends one cell
that recomputes the components from the notebook's own functions, neutralises
each section, and applies fixed weights.  The frozen cells stay byte-identical.

Usage:
    python scripts/build_blend_candidate.py --name W015 --parent M070 \
        --out-dir submissions/W015-20261030-prepared \
        --weights base=1.0,c_lin=0.3,c_gb=0.2,c_clf5=0.4,c_clf12=0.9,c_clf25=0.1,c_book=0.0
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

ASSETS = ['base', 'c_lin', 'c_gb', 'c_clf5', 'c_clf12', 'c_clf25', 'c_book']

CELL = r'''# --- component-neutral blend (appended cell; every cell above is untouched) ---
import numpy as _npr
import pandas as _pdr

BLEND_WEIGHTS = __WEIGHTS__
BLEND_WHOLE = __WHOLE__
RISK_LAG = __LAG__
RISK_INDUSTRY = __INDUSTRY__
RISK_MIN_NAMES = 150
RISK_STYLES = ['SIZE', 'BETA', 'MOMENTUM', 'RESVOL', 'SIZENL', 'BTOP', 'LIQUIDTY',
               'EARNYILD', 'GROWTH', 'LEVERAGE']

_blend_prev_main = main


def _blend_exposure(lo, hi):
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


def _blend_residualise(frame, exposure, members=None):
    frame = frame.merge(exposure, on=['day', 'instrument'], how='left')
    if members is None:
        columns = [a for a in BLEND_WEIGHTS if a in frame.columns and BLEND_WEIGHTS[a] != 0]
    else:
        columns = list(members)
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
    print('BLEND_NEUTRAL applied=%d assets=%d' % (applied, len(columns)))
    return out, columns


def _blend_z(frame, columns):
    out = frame.copy()
    for name in columns:
        grouped = out.groupby('date')[name]
        spread = grouped.transform('std')
        out[name] = ((out[name] - grouped.transform('mean'))
                     / spread.where(spread > 0)).fillna(0.0)
    return out


def main(datasources, start_date, end_date):
    start, end = _bounds(start_date, end_date)
    base = _base_main(datasources, start.normalize(), end)
    base = base[['date', 'instrument', 'factor']].rename(columns={'factor': 'base'})
    comp = tree_components_main(datasources, start.normalize(), end)
    frame = base.merge(comp, on=['date', 'instrument'], how='left')
    frame['day'] = _pdr.to_datetime(frame['date']).dt.normalize()

    lo = start.normalize() - _pdr.Timedelta(days=10 * (RISK_LAG + 1) + 30)
    exposure = _blend_exposure(lo, end)
    if BLEND_WHOLE:
        members = [a for a in BLEND_WEIGHTS if a in frame.columns and BLEND_WEIGHTS[a] != 0]
        frame = _blend_z(frame, members)
        raw = _npr.zeros(len(frame))
        for name in members:
            raw += float(BLEND_WEIGHTS[name]) * frame[name].to_numpy(float)
        crude = frame[['date', 'instrument']].copy()
        crude['day'] = _pdr.to_datetime(crude['date']).dt.normalize()
        crude['factor'] = raw
        parts, columns = _blend_residualise(crude, exposure, ['factor'])
        parts = _blend_z(parts, ['factor'])
        out = parts[['date', 'instrument', 'factor']]
        out = out.loc[out.date.ge(start) & out.date.le(end)]
        return out.sort_values(['date', 'instrument']).reset_index(drop=True)

    parts, columns = _blend_residualise(frame, exposure)
    parts = _blend_z(parts, columns)
    combined = _npr.zeros(len(parts))
    for name in columns:
        combined += float(BLEND_WEIGHTS[name]) * parts[name].to_numpy(float)
    parts['factor'] = combined
    grouped = parts.groupby('date')['factor']
    spread = grouped.transform('std')
    parts['factor'] = ((parts['factor'] - grouped.transform('mean'))
                       / spread.where(spread > 0)).fillna(0.0)
    out = parts[['date', 'instrument', 'factor']]
    out = out.loc[out.date.ge(start) & out.date.le(end)]
    return out.sort_values(['date', 'instrument']).reset_index(drop=True)
'''


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('--parent', required=True)
    ap.add_argument('--name', required=True)
    ap.add_argument('--out-dir', required=True)
    ap.add_argument('--weights', required=True)
    ap.add_argument('--lag', type=int, default=2)
    ap.add_argument('--industries', type=int, default=1)
    ap.add_argument('--whole', type=int, default=0)
    args = ap.parse_args()

    weights = {}
    for item in args.weights.split(','):
        key, value = item.split('=')
        weights[key.strip()] = float(value)
    unknown = set(weights) - set(ASSETS)
    if unknown:
        raise SystemExit(f'unknown assets: {unknown}')

    parents = sorted(Path('submissions').glob(f'{args.parent}-*/{args.parent}.ipynb'))
    if not parents:
        raise SystemExit(f'parent notebook for {args.parent} not found')
    src = parents[-1]
    raw = src.read_bytes().replace(b'\r\n', b'\n')
    nb = json.loads(raw.decode('utf-8'))
    before = [json.dumps(c, sort_keys=True, ensure_ascii=False) for c in nb['cells']]

    cell = (CELL.replace('__WEIGHTS__', json.dumps(weights, ensure_ascii=False))
                .replace('__WHOLE__', str(bool(args.whole)))
                .replace('__LAG__', str(args.lag))
                .replace('__INDUSTRY__', str(bool(args.industries))))
    nb['cells'].append({
        'cell_type': 'code',
        'execution_count': None,
        'metadata': {},
        'outputs': [],
        'source': cell.splitlines(keepends=True),
    })

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / f'{args.name}.ipynb'
    out.write_bytes((json.dumps(nb, ensure_ascii=False, indent=1) + '\n')
                    .replace('\r\n', '\n').encode('utf-8'))

    check = json.loads(out.read_text(encoding='utf-8'))
    after = [json.dumps(c, sort_keys=True, ensure_ascii=False)
             for c in check['cells'][:len(before)]]
    if after != before:
        raise SystemExit('parent cells changed - refusing to continue')
    code = '\n'.join(''.join(c['source']) for c in check['cells'] if c['cell_type'] == 'code')
    data = out.read_bytes()
    report = {
        'candidate': args.name,
        'parent': str(src),
        'parent_cells': len(before),
        'cells': len(check['cells']),
        'parent_cells_unchanged': True,
        'parent_file_sha256_lf': hashlib.sha256(raw).hexdigest(),
        'crlf': data.count(b'\r\n'),
        'file_bytes': len(data),
        'code_sha256': hashlib.sha256(code.encode()).hexdigest(),
        'file_sha256': hashlib.sha256(data).hexdigest(),
        'weights': weights,
        'risk_lag_market_days': args.lag,
        'risk_industry_neutral': bool(args.industries),
        'neutralise_whole_blend': bool(args.whole),
    }
    (out_dir / 'build.json').write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
