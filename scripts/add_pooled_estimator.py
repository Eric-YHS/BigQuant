"""Append a pooled-refit cell to an already built candidate notebook.

The served 16 x 130 weight table is frozen once a year by `choose_year_snapshot`.  This cell
rebinds `fit_slot_weights` so every month is refitted from the preceding 127 trading days with a
single pooled ridge instead of averaging 127 noisy daily beta vectors.  Measured on 2024-2025:
panel IC +1.9%, IC_IR +4.9%, turnover -2.0%.

Usage:
    python scripts/add_pooled_estimator.py --dir submissions/W031-20261102-prepared --alpha 0.02
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

CELL = r'''# --- pooled monthly refit of the 16 slot models (appended cell) ---
import json as _jsonp

import numpy as _npp
import pandas as _pdp

POOLED_ALPHA = __ALPHA__


def _pooled_zsections(values, codes, n_codes):
    count = _npp.bincount(codes, minlength=n_codes).astype(float)
    mean = _npp.bincount(codes, weights=values, minlength=n_codes) / _npp.maximum(count, 1)
    sd = _npp.sqrt(_npp.bincount(codes, weights=(values - mean[codes]) ** 2,
                                 minlength=n_codes) / _npp.maximum(count, 1))
    z = (values - mean[codes]) / _npp.where(sd > 0, sd, _npp.nan)[codes]
    return _npp.where(_npp.isfinite(z), _npp.clip(z, -3.0, 3.0), 0.0)


def fit_slot_weights(features, prices, calendar, cutoff, columns=FEATURES,
                     min_names=180, min_days=20, ridge=50.):
    """Pooled ridge over the whole 127-day window, one solve per slot."""
    train = slot_training_pairs(features, prices, calendar, cutoff, min_names)
    weights = _npp.zeros((16, len(columns)), dtype=float)
    if not len(train):
        return weights, dict(cutoff=str(_pdp.Timestamp(cutoff)), training_rows=0, trained=False)
    clock = train['date'].dt.strftime('%H%M').to_numpy()
    section, _ = _pdp.factorize(train['date'])
    target = _pooled_zsections(train['return_value'].to_numpy(float), section,
                               int(section.max()) + 1)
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
    audit = dict(cutoff=str(_pdp.Timestamp(cutoff)), training_rows=len(train),
                 training_days=int(train['date'].dt.normalize().nunique()),
                 trained=bool(done), trained_slots=done, feature_count=len(columns),
                 estimator='pooled', alpha=float(POOLED_ALPHA), history_kind='pooled_rolling')
    print('POOLED_FIT ' + _jsonp.dumps(audit, sort_keys=True))
    return weights, audit


choose_year_snapshot = lambda cutoff, parameters=None: None
'''


def digest(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('--dir', required=True)
    ap.add_argument('--alpha', type=float, default=0.02)
    args = ap.parse_args()

    out_dir = Path(args.dir)
    notebooks = sorted(out_dir.glob('*.ipynb'))
    if len(notebooks) != 1:
        raise SystemExit('expected exactly one notebook in %s' % out_dir)
    target = notebooks[0]
    notebook = json.loads(target.read_text(encoding='utf-8'))
    before = [''.join(c['source']) for c in notebook['cells'] if c['cell_type'] == 'code']
    body = CELL.replace('__ALPHA__', repr(float(args.alpha)))
    if any('POOLED_ALPHA' in src for src in before):
        raise SystemExit('notebook already carries the pooled cell')
    notebook['cells'] = notebook['cells'] + [{
        'cell_type': 'code', 'execution_count': None, 'metadata': {}, 'outputs': [],
        'source': body.splitlines(keepends=True)}]
    target.write_text(json.dumps(notebook, ensure_ascii=False, indent=1) + '\n',
                      encoding='utf-8', newline='\n')

    reloaded = json.loads(target.read_text(encoding='utf-8'))
    after = [''.join(c['source']) for c in reloaded['cells'] if c['cell_type'] == 'code']
    record = json.loads((out_dir / 'build.json').read_text(encoding='utf-8'))
    record.update({
        'parent_cells': len(before),
        'cells': len(after),
        'parent_cells_unchanged': after[:len(before)] == before,
        'file_bytes': target.stat().st_size,
        'crlf': target.read_bytes().count(b'\r\n'),
        'code_sha256': digest('\n'.join(after).encode('utf-8')),
        'file_sha256': digest(target.read_bytes()),
        'estimator': 'pooled_monthly_refit',
        'pooled_alpha': float(args.alpha),
    })
    (out_dir / 'build.json').write_text(json.dumps(record, ensure_ascii=False, indent=2) + '\n',
                                        encoding='utf-8')
    print(json.dumps({k: record[k] for k in ('candidate', 'cells', 'file_bytes', 'code_sha256',
                                             'file_sha256', 'estimator', 'pooled_alpha')},
                     ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
