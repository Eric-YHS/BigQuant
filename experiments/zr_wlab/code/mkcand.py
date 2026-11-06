"""Build a submission candidate from a W-family parent notebook: change constants and/or append post-processing cells.

usage: python mkcand.py PARENT.ipynb OUT.ipynb '{"EWMA_ALPHA": 0.85, "TRIM_MIDDLE": 0.39, "TILT_K": -0.6, "hyst": 0.6, "hfrac": 0.1, "quant": 16}'
Constants are replaced by exact assignment match (each must hit exactly once).  Cells are appended in the order:
hysteresis (if hyst > 0) then quantisation (if quant > 1), matching wgrid.chain.
"""
import hashlib
import json
import re
import sys

HYST_CELL = '''# --- extreme-membership hysteresis along the slots (appended cell) ---
import numpy as _nph
import pandas as _pdh

HYST_H = {h}
HYST_FRAC = {frac}
_hyst_inner_main = main


def main(datasources, start_date, end_date):
    # Within one trading day, a name that was in the top (bottom) HYST_FRAC of the previous section's output gets
    # +HYST_H (-HYST_H) before ranking the current section.  Uses only factor values already output earlier the same day.
    out = _hyst_inner_main(datasources, start_date, end_date)
    out = out[['date', 'instrument', 'factor']].copy()
    out['date'] = _pdh.to_datetime(out['date'])
    out['instrument'] = out['instrument'].astype(str)
    if HYST_H <= 0 or out.empty:
        return out
    wide = out.pivot(index='date', columns='instrument', values='factor')
    arr = wide.to_numpy(dtype=float).copy()
    days = wide.index.normalize()
    prev_top = prev_bot = None
    for i in range(len(arr)):
        if i > 0 and days[i] == days[i - 1] and prev_top is not None:
            arr[i] = arr[i] + HYST_H * (prev_top.astype(float) - prev_bot.astype(float))
        row = arr[i]
        ok = _nph.isfinite(row)
        n = int(ok.sum())
        top = _nph.zeros(len(row), bool)
        bot = _nph.zeros(len(row), bool)
        if n:
            r = _pdh.Series(row).rank(method='first').to_numpy()
            top = ok & (r > n * (1 - HYST_FRAC))
            bot = ok & (r <= n * HYST_FRAC)
        prev_top, prev_bot = top, bot
    res = _pdh.DataFrame(arr, index=wide.index, columns=wide.columns).stack().rename('factor').reset_index()
    res.columns = ['date', 'instrument', 'factor']
    grouped = res.groupby('date')['factor']
    res['factor'] = (res['factor'] - grouped.transform('mean')) / grouped.transform('std').replace(0.0, 1.0).fillna(1.0)
    print('HYST_DIAG h=%.2f frac=%.2f rows=%d' % (HYST_H, HYST_FRAC, len(res)))
    return res.sort_values(['date', 'instrument']).reset_index(drop=True)
'''

QUANT_CELL = '''# --- coarse quantisation of the finished factor (appended cell) ---
import numpy as _npq

QUANT_BINS = {bins}

_quant_inner_main = main

def main(datasources, start_date, end_date):
    out = _quant_inner_main(datasources, start_date, end_date)
    k = int(QUANT_BINS)
    if k > 1 and len(out):
        g = out.groupby('date')['factor']
        n = g.transform('count').to_numpy(dtype=float)
        r = (g.rank(method='first').to_numpy(dtype=float) - 1.0) / _npq.maximum(n, 1.0)
        b = _npq.minimum((r * k).astype(int), k - 1)
        out = out.copy()
        out['factor'] = (b - (k - 1) / 2.0) / max((k - 1) / 2.0, 1e-9)
        print('QUANT_BINS k=%d rows=%d uniq=%d' % (k, len(out), out['factor'].nunique()))
    return out
'''


def cell(text):
    return {'cell_type': 'code', 'execution_count': None, 'metadata': {}, 'outputs': [], 'source': text.splitlines(True)}


parent, out, spec = sys.argv[1], sys.argv[2], json.loads(sys.argv[3])
nb = json.load(open(parent, encoding='utf-8'))
for key, val in spec.items():
    if not key.isupper():
        continue
    pat = re.compile(r'^(%s\s*=\s*)([^\n#]+)$' % re.escape(key), re.M)
    hits = [(i, m) for i, c in enumerate(nb['cells']) if c['cell_type'] == 'code' for m in pat.finditer(''.join(c['source']))]
    assert len(hits) == 1, (key, len(hits))
    i, _ = hits[0]
    src = ''.join(nb['cells'][i]['source'])
    src = pat.sub(lambda m: m.group(1) + repr(val), src, count=1)
    nb['cells'][i]['source'] = src.splitlines(True)
if float(spec.get('hyst', 0)) > 0:
    nb['cells'].append(cell(HYST_CELL.format(h=float(spec['hyst']), frac=float(spec.get('hfrac', 0.1)))))
if int(spec.get('quant', 0)) > 1:
    nb['cells'].append(cell(QUANT_CELL.format(bins=int(spec['quant']))))
nb['cells'][0] = {'cell_type': 'markdown', 'metadata': {}, 'source': [f"# {out.replace(chr(92), '/').split('/')[-1][:-6]} · W046 + {json.dumps(spec, ensure_ascii=False)}\n"]}
text = json.dumps(nb, ensure_ascii=False, indent=1) + '\n'
open(out, 'w', encoding='utf-8', newline='\n').write(text)
raw = text.encode('utf-8')
code = '\n'.join(''.join(c['source']) for c in nb['cells'] if c['cell_type'] == 'code')
print(json.dumps({'out': out, 'cells': len(nb['cells']), 'bytes': len(raw), 'file_sha256': hashlib.sha256(raw).hexdigest(),
                  'code_sha256': hashlib.sha256(code.encode()).hexdigest(), 'spec': spec}, ensure_ascii=False))
