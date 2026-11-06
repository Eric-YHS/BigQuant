"""Offline grid over the W046 post-processing chain, scored with the fast gifp_eval replica (studio container only).

Chain (mirrors W046 cells 3-7): S1 (blend -> neutralise -> power) -> trim middle t -> vol tilt k -> repair 11:30<-11:15
-> intraday EWMA alpha -> optional extras (quantise to q bins, extreme-membership hysteresis h).
usage: python wgrid.py PREFIX OUT_JSON  (PREFIX_{a,b,c,d}_s1.parquet / _vol.parquet produced by wgen.py)
"""
import json
import os
import sys
import time

os.environ.setdefault('OMP_NUM_THREADS', '1')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import feval

WIN = ('2024-01-01', '2025-12-30 23:59:59')


def load(prefix, parts='abcd'):
    s1 = pd.concat([pd.read_parquet(f'{prefix}{p}_s1.parquet') for p in parts], ignore_index=True)
    vol = pd.concat([pd.read_parquet(f'{prefix}{p}_vol.parquet') for p in parts], ignore_index=True)
    vol = vol.dropna(subset=['tilt_vol']).drop_duplicates(['day', 'instrument'], keep='last')
    s1['date'] = pd.to_datetime(s1['date'])
    s1['instrument'] = s1['instrument'].astype(str)
    s1 = s1.drop_duplicates(['date', 'instrument']).sort_values(['date', 'instrument']).reset_index(drop=True)
    vol['day'] = pd.to_datetime(vol['day'])
    vol['instrument'] = vol['instrument'].astype(str)
    return s1, vol


def _std(frame):
    g = frame.groupby('date')['factor']
    frame['factor'] = (frame['factor'] - g.transform('mean')) / g.transform('std').replace(0.0, 1.0).fillna(1.0)
    return frame


def trim(df, t):
    if t <= 0:
        return df
    g = df.groupby('date')['factor']
    rank = (g.rank(method='average') - 0.5) / g.transform('count')
    cut = (1.0 - t) / 2.0
    return df.loc[(rank <= cut) | (rank >= 1.0 - cut)]


def tilt(df, vol, k):
    if k == 0:
        return df
    m = df.assign(day=df['date'].dt.normalize()).merge(vol, on=['day', 'instrument'], how='left')
    g = m.groupby('date')['tilt_vol']
    rank = ((g.rank(method='average') - 0.5) / g.transform('count').replace(0, np.nan)).fillna(0.5).to_numpy(float)
    v = m['factor'].to_numpy(float) * np.exp(k * (rank - 0.5) * 2.0)
    s = pd.Series(v)
    gg = s.groupby(m['date'].to_numpy())
    m['factor'] = ((s - gg.transform('mean')) / gg.transform('std').replace(0, np.nan)).fillna(0.0).to_numpy()
    return m[['date', 'instrument', 'factor']].sort_values(['date', 'instrument']).reset_index(drop=True)


def repair(df, slot='1130', src='1115'):
    f = df[['date', 'instrument', 'factor']].copy()
    sl = f['date'].dt.strftime('%H%M')
    s = f.loc[sl == src, ['date', 'instrument', 'factor']].copy()
    s['date'] = s['date'] + pd.Timedelta(minutes=15)
    f = f.merge(s.rename(columns={'factor': '_r'}), on=['date', 'instrument'], how='left')
    hit = (f['date'].dt.strftime('%H%M') == slot) & f['_r'].notna()
    f.loc[hit, 'factor'] = f.loc[hit, '_r']
    f = _std(f.drop(columns=['_r']))
    return f.sort_values(['date', 'instrument'], kind='mergesort').reset_index(drop=True)


def ewma(df, a):
    if a >= 1:
        return df
    f = df[['date', 'instrument', 'factor']].copy()
    f['_d'] = f['date'].dt.normalize()
    f = f.sort_values(['instrument', '_d', 'date'], kind='mergesort')
    f['factor'] = f.groupby(['instrument', '_d'], sort=False)['factor'].transform(lambda s: s.ewm(alpha=a, adjust=False).mean())
    f = _std(f.drop(columns=['_d']))
    return f.sort_values(['date', 'instrument'], kind='mergesort').reset_index(drop=True)


def quant(df, q):
    if q <= 1:
        return df
    f = df.copy()
    g = f.groupby('date')['factor']
    n = g.transform('count').to_numpy(float)
    r = (g.rank(method='first').to_numpy(float) - 1.0) / np.maximum(n, 1.0)
    b = np.minimum((r * q).astype(int), q - 1)
    f['factor'] = (b - (q - 1) / 2.0) / max((q - 1) / 2.0, 1e-9)
    return f


def hysteresis(df, h, frac=0.1):
    """Within a day, add +h to names that were in the top `frac` of the previous section's (modified) factor and -h to the
    previous bottom `frac`; causal (uses only the factor already output for the previous section)."""
    if h <= 0:
        return df
    W = df.pivot(index='date', columns='instrument', values='factor')
    A = W.to_numpy(float).copy()
    days = W.index.normalize()
    prev_top = prev_bot = None
    for i in range(len(A)):
        if i > 0 and days[i] == days[i - 1] and prev_top is not None:
            A[i] = A[i] + h * (prev_top.astype(float) - prev_bot.astype(float))
        row = A[i]
        ok = np.isfinite(row)
        n = ok.sum()
        top = np.zeros(len(row), bool)
        bot = np.zeros(len(row), bool)
        if n:
            r = pd.Series(row).rank(method='first').to_numpy()
            top = ok & (r > n * (1 - frac))
            bot = ok & (r <= n * frac)
        prev_top, prev_bot = top, bot
    out = pd.DataFrame(A, index=W.index, columns=W.columns).stack().rename('factor').reset_index()
    out.columns = ['date', 'instrument', 'factor']
    return _std(out)


def chain(s1, vol, p):
    d = trim(s1, p.get('trim', 0.35))
    d = tilt(d, vol, p.get('tilt', -0.9))
    if p.get('repair', True):
        d = repair(d)
    d = ewma(d, p.get('alpha', 0.7))
    d = hysteresis(d, p.get('hyst', 0.0), p.get('hfrac', 0.1))
    d = quant(d, p.get('quant', 0))
    return d


_G = {}


def _work(item):
    name, p = item
    t = time.time()
    d = chain(_G['s1'], _G['vol'], p)
    r = feval.evaluate(d, _G['ctx'], *WIN)
    r['secs'] = round(time.time() - t)
    r['coverage_min'] = int(d.groupby('date').size().min())
    return name, p, r


def run(prefix, grid, out_json, procs=6):
    import multiprocessing as mp
    t = time.time()
    _G['s1'], _G['vol'] = load(prefix)
    _G['ctx'] = feval.load_ctx('2024-01-01', '2025-12-31')
    print('loaded', len(_G['s1']), 'rows', round(time.time() - t), 's', flush=True)
    res = []
    with mp.get_context('fork').Pool(procs) as pool:
        for name, p, r in pool.imap_unordered(_work, list(grid.items())):
            res.append(dict(name=name, params=p, **r))
            print(f"{name:28s} IC={r['ic_mean']:.5f} IR={r['ic_ir']:.4f} SR={r['sharpe_ratio']:.2f} TO={r['turnover']:.4f} MDD={r['max_drawdown']:.4f} cov={r['coverage_min']} ({r['secs']}s)", flush=True)
            json.dump(res, open(out_json, 'w'), indent=1)
    return res


if __name__ == '__main__':
    prefix, out_json = sys.argv[1], sys.argv[2]
    grid = json.loads(open(sys.argv[3]).read()) if len(sys.argv) > 3 else {'w046': {}}
    run(prefix, grid, out_json)
