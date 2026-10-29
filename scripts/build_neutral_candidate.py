"""Append a risk-neutralisation wrapper cell to a frozen M070-family notebook.

The public score is computed on the *raw* factor (its IC matches a plain
per-section Pearson), and the M070 panel carries a BARRA style loading that
costs it about a fifth of that IC.  Projecting each cross section onto the
orthogonal complement of [1, 10 BARRA styles, 28 industry dummies] recovers the
difference.  Everything here is appended as a fourth cell: the frozen kernel and
the assembly cell stay byte-identical, and any failure falls back to the
unmodified factor so the submission can never degrade below its parent.

Usage:
    python scripts/build_neutral_candidate.py --name W011 --parent M070 \
        --out-dir submissions/W011-20261030-prepared
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

CELL = r'''# --- risk-neutral wrapper (appended cell; every cell above is untouched) ---
# Cross-sectionally project the assembled factor onto the orthogonal complement
# of [1, BARRA styles, industry dummies] using an exposure that is at least
# RISK_LAG market days old, then re-standardise each section.  Any failure
# returns the unmodified factor, so the parent's behaviour is the floor.
import numpy as _npr
import pandas as _pdr

RISK_ENABLED = __ENABLED__
RISK_LAG = __LAG__
RISK_SMOOTH_HALFLIFE = __HALFLIFE__
RISK_INDUSTRY = __INDUSTRY__
RISK_MIN_NAMES = 150
RISK_STYLES = ['SIZE', 'BETA', 'MOMENTUM', 'RESVOL', 'SIZENL', 'BTOP', 'LIQUIDTY',
               'EARNYILD', 'GROWTH', 'LEVERAGE']

_risk_prev_main = main


def _risk_exposure(lo, hi):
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


def _risk_neutralise(result, exposure):
    frame = result.copy()
    frame['day'] = frame['date'].dt.normalize()
    frame = frame.merge(exposure, on=['day', 'instrument'], how='left')
    frame['factor'] = frame['factor'].astype(float)
    covered = (frame[RISK_STYLES].notna().all(axis=1)
               & frame['industry_level1_code'].notna())
    values = frame['factor'].to_numpy(float).copy()
    residual = values.copy()
    sections, applied = 0, 0
    for _, g in frame.groupby('date', sort=True):
        sections += 1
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
        target = sub['factor'].to_numpy(float)
        beta, *_ = _npr.linalg.lstsq(design, target, rcond=1e-10)
        residual[sub.index.to_numpy()] = target - design @ beta
        applied += 1
    frame['factor'] = residual
    grouped = frame.groupby('date')['factor']
    spread = grouped.transform('std')
    z = (frame['factor'] - grouped.transform('mean')) / spread.where(spread > 0)
    frame['factor'] = z.fillna(0.0)
    print('RISK_NEUTRAL sections=%d applied=%d' % (sections, applied))
    return frame[['date', 'instrument', 'factor']].sort_values(
        ['date', 'instrument']).reset_index(drop=True)


def _risk_smooth(frame, halflife):
    """Causal EWMA along the section sequence, per instrument."""
    frame = frame.sort_values(['instrument', 'date']).reset_index(drop=True)
    alpha = 1 - 0.5 ** (1.0 / halflife)
    src = frame['factor'].to_numpy(float)
    gid = (frame['instrument'] != frame['instrument'].shift()).cumsum().to_numpy()
    out = _npr.empty(len(src))
    start = 0
    while start < len(src):
        end = start
        while end + 1 < len(src) and gid[end + 1] == gid[start]:
            end += 1
        acc = src[start]
        out[start] = acc
        for i in range(start + 1, end + 1):
            acc = acc + alpha * (src[i] - acc)
            out[i] = acc
        start = end + 1
    frame['factor'] = out
    grouped = frame.groupby('date')['factor']
    spread = grouped.transform('std')
    z = (frame['factor'] - grouped.transform('mean')) / spread.where(spread > 0)
    frame['factor'] = z.fillna(0.0)
    print('RISK_SMOOTH halflife=%s' % (halflife,))
    return frame[['date', 'instrument', 'factor']].sort_values(
        ['date', 'instrument']).reset_index(drop=True)


def main(datasources, start_date, end_date):
    result = _risk_prev_main(datasources, start_date, end_date)
    if not RISK_ENABLED:
        return result
    try:
        lo = (_pdr.Timestamp(start_date).normalize()
              - _pdr.Timedelta(days=10 * (RISK_LAG + 1) + 30))
        exposure = _risk_exposure(lo, _pdr.Timestamp(end_date))
    except Exception as error:  # noqa: BLE001
        print('RISK_NEUTRAL skipped: exposure unavailable (%s)' % (error,))
        return result
    if exposure is None or exposure.empty:
        print('RISK_NEUTRAL skipped: empty exposure')
        return result
    try:
        result = _risk_neutralise(result, exposure)
    except Exception as error:  # noqa: BLE001
        print('RISK_NEUTRAL skipped: %s' % (error,))
        return result
    if RISK_SMOOTH_HALFLIFE and RISK_SMOOTH_HALFLIFE > 0:
        try:
            result = _risk_smooth(result, RISK_SMOOTH_HALFLIFE)
        except Exception as error:  # noqa: BLE001
            print('RISK_SMOOTH skipped: %s' % (error,))
    return result
'''


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('--parent', required=True)
    ap.add_argument('--name', required=True)
    ap.add_argument('--out-dir', required=True)
    ap.add_argument('--lag', type=int, default=2)
    ap.add_argument('--enabled', type=int, default=1)
    ap.add_argument('--smooth-halflife', type=float, default=0.0)
    ap.add_argument('--industries', type=int, default=1)
    args = ap.parse_args()

    parents = sorted(Path('submissions').glob(f'{args.parent}-*/{args.parent}.ipynb'))
    if not parents:
        raise SystemExit(f'parent notebook for {args.parent} not found')
    src = parents[-1]
    raw = src.read_bytes().replace(b'\r\n', b'\n')
    nb = json.loads(raw.decode('utf-8'))
    before = [json.dumps(c, sort_keys=True, ensure_ascii=False) for c in nb['cells']]

    cell = (CELL.replace('__LAG__', str(args.lag))
                .replace('__ENABLED__', str(bool(args.enabled)))
                .replace('__HALFLIFE__', repr(float(args.smooth_halflife)))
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
    text = json.dumps(nb, ensure_ascii=False, indent=1) + '\n'
    out.write_bytes(text.replace('\r\n', '\n').encode('utf-8'))

    check = json.loads(out.read_text(encoding='utf-8'))
    after = [json.dumps(c, sort_keys=True, ensure_ascii=False) for c in check['cells'][:len(before)]]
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
        'risk_lag_market_days': args.lag,
        'risk_smooth_halflife': float(args.smooth_halflife),
        'risk_industry_neutral': bool(args.industries),
        'risk_enabled': bool(args.enabled),
    }
    (out_dir / 'build.json').write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n',
                                        encoding='utf-8')
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
