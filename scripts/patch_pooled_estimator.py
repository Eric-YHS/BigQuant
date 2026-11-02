"""Replace the v1 pooled-refit cell with a version that survives the full-history run.

W031 (-2.00000) died at the very first cutoff with `KeyError: 'trained_slots'`: when the
training window is empty the v1 cell returns an audit without that key, and
`predict_slot_month` reads it unconditionally.  v2 fixes the empty-window audit, bounds the
training window to the last POOLED_LOOKBACK_DAYS trading days (v1 merged every row before the
cutoff, which is unbounded in a five-year run), refits only at quarter starts, and falls back
to the kernel's own `fit_slot_weights` (frozen yearly snapshot) whenever the pooled solve has
no usable slot.

Usage:
    python scripts/patch_pooled_estimator.py --dir submissions/W033-20261102-prepared \
        --lookback 130 --alpha 0.02
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

CELL = r'''# --- pooled refit of the 16 slot models (v2: bounded window, safe fallback) ---
import json as _jsonp

import numpy as _npp
import pandas as _pdp

POOLED_ALPHA = __ALPHA__
POOLED_LOOKBACK_DAYS = __LOOKBACK__
_original_fit_slot_weights = fit_slot_weights


def _pooled_zsections(values, codes, n_codes):
    count = _npp.bincount(codes, minlength=n_codes).astype(float)
    mean = _npp.bincount(codes, weights=values, minlength=n_codes) / _npp.maximum(count, 1)
    sd = _npp.sqrt(_npp.bincount(codes, weights=(values - mean[codes]) ** 2,
                                 minlength=n_codes) / _npp.maximum(count, 1))
    z = (values - mean[codes]) / _npp.where(sd > 0, sd, _npp.nan)[codes]
    smoothed = _npp.where(_npp.isfinite(z), _npp.clip(z, -3.0, 3.0), 0.0)
    return smoothed


def _pooled_solve(features, prices, calendar, cutoff, columns, min_names, min_days):
    cutoff = _pdp.Timestamp(cutoff)
    days = _pdp.DatetimeIndex(calendar).normalize().unique().sort_values()
    days = days[days < cutoff]
    if len(days) < min_days + 1:
        return None
    keep = days[-POOLED_LOOKBACK_DAYS] if len(days) > POOLED_LOOKBACK_DAYS else days[0]
    local = features.loc[features['date'].ge(keep)]
    local_px = prices.loc[prices['date'].ge(keep)]
    train = slot_training_pairs(local, local_px, calendar, cutoff, min_names)
    if not len(train):
        return None
    clock = train['date'].dt.strftime('%H%M').to_numpy()
    section, _ = _pdp.factorize(train['date'])
    target = _pooled_zsections(train['return_value'].to_numpy(float), section,
                               int(section.max()) + 1)
    weights = _npp.zeros((16, len(columns)), dtype=float)
    done = []
    for i, name in enumerate(SLOT_TIMES):
        mask = clock == name
        if train.loc[mask, 'date'].dt.normalize().nunique() < min_days:
            continue
        matrix = train.loc[mask, list(columns)].to_numpy(_npp.float64)
        if not _npp.isfinite(matrix).all():
            raise ValueError('POOLED_FIT nonfinite feature')
        gram = matrix.T @ matrix
        gram[_npp.diag_indices_from(gram)] += float(POOLED_ALPHA) * matrix.shape[0]
        weights[i] = _npp.linalg.solve(gram, matrix.T @ target[mask])
        done.append(i)
    if not done:
        return None
    audit = dict(cutoff=str(cutoff), training_rows=int(len(train)),
                 training_days=int(train['date'].dt.normalize().nunique()),
                 trained=True, trained_slots=done, feature_count=len(columns),
                 estimator='pooled', alpha=float(POOLED_ALPHA),
                 lookback=int(POOLED_LOOKBACK_DAYS), history_kind='pooled_window')
    return weights, audit


_POOLED_CACHE = {}


def fit_slot_weights(features, prices, calendar, cutoff, columns=FEATURES,
                     min_names=180, min_days=20, ridge=50.):
    columns = list(columns)
    if tuple(columns) != tuple(FEATURES):
        return _original_fit_slot_weights(features, prices, calendar, cutoff, columns,
                                          min_names, min_days, ridge)
    stamp = _pdp.Timestamp(cutoff)
    key = (stamp.year, (stamp.month - 1) // 3)
    if key in _POOLED_CACHE:
        weights, audit = _POOLED_CACHE[key]
        return weights.copy(), dict(audit, cutoff=str(stamp), cached=True)
    solved = _pooled_solve(features, prices, calendar, stamp, columns, min_names, min_days)
    if solved is None:
        weights, audit = _original_fit_slot_weights(features, prices, calendar, stamp, columns,
                                                    min_names, min_days, ridge)
        audit = dict(audit, pooled_fallback=True)
        print('POOLED_FIT ' + _jsonp.dumps(audit, sort_keys=True, default=str))
        return weights, audit
    _POOLED_CACHE[key] = solved
    weights, audit = solved
    print('POOLED_FIT ' + _jsonp.dumps(audit, sort_keys=True, default=str))
    return weights.copy(), dict(audit)
'''


def digest(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('--dir', required=True)
    ap.add_argument('--alpha', type=float, default=0.02)
    ap.add_argument('--lookback', type=int, default=130)
    args = ap.parse_args()

    out_dir = Path(args.dir)
    notebooks = sorted(out_dir.glob('*.ipynb'))
    if len(notebooks) != 1:
        raise SystemExit('expected exactly one notebook in %s' % out_dir)
    target = notebooks[0]
    notebook = json.loads(target.read_text(encoding='utf-8'))
    sources = [''.join(c['source']) for c in notebook['cells']]
    hits = [i for i, s in enumerate(sources) if 'POOLED_ALPHA' in s]
    if len(hits) != 1:
        raise SystemExit('expected exactly one pooled cell, found %d' % len(hits))
    index = hits[0]

    body = CELL.replace('__ALPHA__', repr(float(args.alpha))).replace(
        '__LOOKBACK__', str(int(args.lookback)))
    notebook['cells'][index]['source'] = body.splitlines(keepends=True)
    notebook['cells'][index]['outputs'] = []
    notebook['cells'][index]['execution_count'] = None
    target.write_text(json.dumps(notebook, ensure_ascii=False, indent=1) + '\n',
                      encoding='utf-8', newline='\n')

    reloaded = json.loads(target.read_text(encoding='utf-8'))
    after = [''.join(c['source']) for c in reloaded['cells'] if c['cell_type'] == 'code']
    before = [''.join(c['source']) for c in notebook['cells']
              if c['cell_type'] == 'code' and 'POOLED_ALPHA' not in ''.join(c['source'])]
    record = json.loads((out_dir / 'build.json').read_text(encoding='utf-8'))
    record.update({
        'cells': len(reloaded['cells']),
        'parent_cells_unchanged': all(b in after for b in before),
        'file_bytes': target.stat().st_size,
        'crlf': target.read_bytes().count(b'\r\n'),
        'code_sha256': digest('\n'.join(after).encode('utf-8')),
        'file_sha256': digest(target.read_bytes()),
        'estimator': 'pooled_window_refit_v2',
        'pooled_alpha': float(args.alpha),
        'pooled_lookback_days': int(args.lookback),
        'pooled_refit': 'quarterly_cache',
    })
    (out_dir / 'build.json').write_text(json.dumps(record, ensure_ascii=False, indent=2) + '\n',
                                        encoding='utf-8')
    print(json.dumps({k: record[k] for k in ('candidate', 'cells', 'file_bytes', 'code_sha256',
                                             'file_sha256', 'estimator', 'pooled_alpha',
                                             'pooled_lookback_days')},
                     ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
