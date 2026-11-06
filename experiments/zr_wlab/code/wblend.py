"""Re-weight the leak-free W046 members (base kernel + six sealed heads) and score the full ZF05-style chain per year.

Rebuild of W046 cell 3 with the notebook's own helpers (_head_exposure with the causal lag, _head_z, _head_residualise),
then wgrid2.chain2 post-processing (trim, bar1m-vol tilt, 11:30 repair, hysteresis).
usage: python wblend.py GRID_JSON OUT_LOG      grid value = {"w": {member: weight}, "power": 1.25, "chain": {...}}
"""
import json
import os
import sys
import time

os.environ.setdefault('OMP_NUM_THREADS', '1')
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import pandas as pd

import feval
import wgrid2

R = '/home/aiuser/work/agent/rows/'
NB = '/home/aiuser/work/submission/W046fix.ipynb'
_G = {}


def load_ns():
    nb = json.load(open(NB, encoding='utf-8'))
    ns = {'__name__': 'wlab'}
    for c in nb['cells']:
        if c['cell_type'] == 'code':
            exec(compile(''.join(c['source']), NB, 'exec'), ns)
    return ns


def build_s1(w, power, swap=None):
    ns, comp, expo = _G['ns'], _G['comp'], _G['expo']
    if swap:
        comp = comp.copy()
        for dst, src in swap.items():
            comp[dst] = comp[src]
    members = [k for k, v in w.items() if v]
    frame = ns['_head_z'](comp[['date', 'instrument', 'day'] + members], members)
    raw = np.zeros(len(frame))
    for k in members:
        raw += float(w[k]) * frame[k].to_numpy(float)
    crude = frame[['date', 'instrument', 'day']].copy()
    crude['factor'] = raw
    parts, _ = ns['_head_residualise'](crude, expo, ['factor'])
    parts = ns['_head_z'](parts, ['factor'])
    v = parts['factor'].to_numpy(float)
    parts['factor'] = np.sign(v) * np.abs(v) ** float(power)
    return parts[['date', 'instrument', 'factor']].sort_values(['date', 'instrument']).reset_index(drop=True)


def work(item):
    name, spec = item
    import contextlib, io
    with contextlib.redirect_stdout(io.StringIO()):
        if 'styles' in spec:
            _G['ns']['RISK_STYLES'] = list(spec['styles'])
        s1 = build_s1(spec['w'], spec.get('power', 1.25), spec.get('swap'))
        d = wgrid2.chain2(s1, _G['vol'], spec.get('chain', {}))
    out = {y: feval.evaluate(d, _G['ctx'], a, b) for y, a, b in wgrid2.YEARS}
    return name, spec, out


if __name__ == '__main__':
    import multiprocessing as mp
    grid = json.load(open(sys.argv[1]))
    t0 = time.time()
    _G['ns'] = load_ns()
    comp = pd.concat([pd.read_parquet(R + f'w046fix{p}_comp.parquet') for p in 'abcd'], ignore_index=True)
    comp['date'] = pd.to_datetime(comp['date'])
    comp['instrument'] = comp['instrument'].astype(str)
    comp = comp.drop_duplicates(['date', 'instrument']).sort_values(['date', 'instrument']).reset_index(drop=True)
    gv = R + 'gbvar_oos.parquet'
    if os.path.exists(gv):
        g = pd.read_parquet(gv)
        g['date'] = pd.to_datetime(g['date'])
        g['instrument'] = g['instrument'].astype(str)
        comp = comp.merge(g, on=['date', 'instrument'], how='left')
    comp['day'] = comp['date'].dt.normalize()
    _G['comp'] = comp
    lo = comp['date'].min().normalize() - pd.Timedelta(days=10 * (_G['ns']['RISK_LAG'] + 1) + 30)
    _G['expo'] = _G['ns']['_head_exposure'](lo, comp['date'].max())
    _G['vol'] = wgrid2.bar_vol()
    _G['ctx'] = feval.load_ctx('2024-01-01', '2025-12-31')
    print('loaded comp', comp.shape, 'members', [c for c in comp.columns if c not in ('date', 'instrument', 'day')], round(time.time() - t0), 's', flush=True)
    with mp.get_context('fork').Pool(7) as pool, open(sys.argv[2], 'a') as log:
        for name, spec, out in pool.imap_unordered(work, list(grid.items())):
            line = '%-22s | 2024 %s | 2025 %s' % (name, wgrid2.fmt(out['2024']), wgrid2.fmt(out['2025']))
            print(line, flush=True)
            log.write(line + '\n')
