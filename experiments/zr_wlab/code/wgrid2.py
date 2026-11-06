"""Selection-rule grid on the leak-free W046 stage outputs, compliant volatility (bar1m daily closes), scored per year.

Variants on top of wgrid.chain:
  tf=1      apply the vol tilt BEFORE the trim (tilted factor decides which names are dropped)
  snr=a     keep the (1-trim) fraction with the largest |z| * exp(-a*(volrank-0.5)*2)  (no equal-sides constraint)
  asym=s    shift the kept tails: keep rank <= cut+s or rank >= 1-cut+s
usage: python wgrid2.py GRID_JSON OUT_LOG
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
import wgrid

R = '/home/aiuser/work/agent/rows/'


def bar_vol():
    D = pd.read_parquet(R + 'daily.parquet')
    for c in ('c_last', 'adj'):
        D[c] = pd.to_numeric(D[c], errors='coerce').astype(float)
    D = D.sort_values(['instrument', 'td'])
    D['r'] = np.log(D['c_last'] * D['adj']).groupby(D['instrument']).diff()
    D['tilt_vol'] = D.groupby('instrument')['r'].transform(lambda s: s.rolling(5, min_periods=3).std().shift(1))
    v = D[['td', 'instrument', 'tilt_vol']].rename(columns={'td': 'day'}).dropna()
    v['day'] = pd.to_datetime(v['day'])
    v['instrument'] = v['instrument'].astype(str)
    return v


def volrank(df, vol):
    m = df.assign(day=df['date'].dt.normalize()).merge(vol, on=['day', 'instrument'], how='left')
    g = m.groupby('date')['tilt_vol']
    return ((g.rank(method='average') - 0.5) / g.transform('count').replace(0, np.nan)).fillna(0.5).to_numpy(float)


def select(df, vol, t, snr=0.0, asym=0.0):
    if t <= 0:
        return df
    if snr:
        score = df['factor'].abs().to_numpy(float) * np.exp(-snr * (volrank(df, vol) - 0.5) * 2.0)
        s = pd.Series(score, index=df.index)
        r = s.groupby(df['date']).rank(method='first', ascending=False) / s.groupby(df['date']).transform('count')
        return df.loc[r <= 1.0 - t]
    g = df.groupby('date')['factor']
    rank = (g.rank(method='average') - 0.5) / g.transform('count')
    cut = (1.0 - t) / 2.0
    return df.loc[(rank <= cut + asym) | (rank >= 1.0 - cut + asym)]


def chain2(s1, vol, p):
    t, k = p.get('trim', 0.37), p.get('tilt', -0.6)
    if p.get('tf'):
        d = wgrid.tilt(s1, vol, k)
        d = select(d, vol, t, p.get('snr', 0.0), p.get('asym', 0.0))
        g = d.groupby('date')['factor']
        d = d.assign(factor=(d['factor'] - g.transform('mean')) / g.transform('std'))
    else:
        d = select(s1, vol, t, p.get('snr', 0.0), p.get('asym', 0.0))
        d = wgrid.tilt(d, vol, k)
    if p.get('repair', True):
        d = wgrid.repair(d)
    d = wgrid.ewma(d, p.get('alpha', 1.0))
    d = wgrid.hysteresis(d, p.get('hyst', 0.5), p.get('hfrac', 0.1))
    return d


_G = {}
YEARS = [('2024', '2024-01-01', '2024-12-31 23:59:59'), ('2025', '2025-01-01', '2025-12-30 23:59:59')]


def work(item):
    name, p = item
    d = chain2(_G['s1'], _G['vol'], p)
    out = {}
    for y, a, b in YEARS:
        out[y] = feval.evaluate(d, _G['ctx'], a, b)
    out['cov'] = int(d.groupby('date').size().min())
    return name, p, out


def fmt(r):
    return 'IC=%.4f IR=%.3f SR=%.1f TO=%.4f MDD=%.4f' % (r['ic_mean'], r['ic_ir'], r['sharpe_ratio'], r['turnover'], r['max_drawdown'])


if __name__ == '__main__':
    import multiprocessing as mp
    grid = json.load(open(sys.argv[1]))
    t0 = time.time()
    _G['s1'], _ = wgrid.load(R + 'w046fix')
    _G['vol'] = bar_vol()
    _G['ctx'] = feval.load_ctx('2024-01-01', '2025-12-31')
    print('loaded', round(time.time() - t0), 's', flush=True)
    res = []
    with mp.get_context('fork').Pool(7) as pool, open(sys.argv[2], 'a') as log:
        for name, p, out in pool.imap_unordered(work, list(grid.items())):
            line = '%-22s cov=%3d | 2024 %s | 2025 %s' % (name, out['cov'], fmt(out['2024']), fmt(out['2025']))
            print(line, flush=True)
            log.write(line + '\n')
            res.append(dict(name=name, params=p, **{k: v for k, v in out.items()}))
    json.dump(res, open(sys.argv[2] + '.json', 'w'), indent=1, default=float)
