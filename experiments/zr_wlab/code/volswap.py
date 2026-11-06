"""Replace the tilt volatility (return-table 15:00 rows, 5d std, lag 2) by the same quantity computed from bar1m daily
closes (log return of day S-1 back 5 days, known at the S-1 close) and re-score ZF05 on 2025."""
import os, sys
os.environ.setdefault('OMP_NUM_THREADS', '1')
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd
import feval, wgrid
s1, vol = wgrid.load('/home/aiuser/work/agent/rows/w046fix', 'cd')
D = pd.read_parquet('/home/aiuser/work/agent/rows/daily.parquet')
for c in ('c_last', 'adj'):
    D[c] = pd.to_numeric(D[c], errors='coerce').astype(float)
D = D.sort_values(['instrument', 'td'])
D['r'] = np.log(D['c_last'] * D['adj']).groupby(D['instrument']).diff()
D['tilt_vol'] = D.groupby('instrument')['r'].transform(lambda s: s.rolling(5, min_periods=3).std().shift(1))
v2 = D[['td', 'instrument', 'tilt_vol']].rename(columns={'td': 'day'})
v2['day'] = pd.to_datetime(v2['day']); v2['instrument'] = v2['instrument'].astype(str)
m = vol.merge(v2, on=['day', 'instrument'], suffixes=('_ret', '_bar'))
m = m[m['day'] >= '2025-01-01']
print('rows', len(m), 'corr', round(m[['tilt_vol_ret', 'tilt_vol_bar']].corr().iloc[0, 1], 4),
      'rank corr by day', round(m.groupby('day').apply(lambda g: g['tilt_vol_ret'].rank().corr(g['tilt_vol_bar'].rank())).mean(), 4))
ctx = feval.load_ctx('2025-01-01', '2025-12-31')
p = {'trim': 0.37, 'tilt': -0.6, 'alpha': 1.0, 'hyst': 0.5}
for name, vv in (('ret-table vol', vol), ('bar1m vol', v2.dropna())):
    r = feval.evaluate(wgrid.chain(s1, vv, p), ctx, '2025-01-01', '2025-12-30 23:59:59')
    print('%-14s IC=%.4f IR=%.3f SR=%.1f TO=%.4f MDD=%.4f' % (name, r['ic_mean'], r['ic_ir'], r['sharpe_ratio'], r['turnover'], r['max_drawdown']), flush=True)
