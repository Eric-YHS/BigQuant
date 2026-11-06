"""Slow-factor screen with the gifp_eval replica (container only).  Daily features are known by 09:45 of day d and held for
all 16 sections of the day (turnover contribution 0); slot features change within the day.
usage: python slowlab.py OUT_JSON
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

R = '/home/aiuser/work/agent/rows/'
D = pd.read_parquet(R + 'daily.parquet').sort_values(['instrument', 'td']).reset_index(drop=True)
S = pd.read_parquet(R + 'slotc.parquet')
for _c in ('o', 'c_last', 'c0945', 'c1430', 'hi', 'lo', 'amt', 'vol', 'adj'):
    D[_c] = pd.to_numeric(D[_c], errors='coerce').astype(float)
S['c'] = S['c'].astype(float)
S['adj'] = S['adj'].astype(float)
D['p'] = D['c_last'] * D['adj']
g = D.groupby('instrument')
D['lp'] = np.log(D['p'])
D['r'] = g['lp'].diff()
F = pd.DataFrame({'instrument': D['instrument'], 'td': D['td']})
lp1 = g['lp'].shift(1)
F['r1'] = g['r'].shift(1)
F['r2'] = g['r'].shift(2)
F['r5'] = lp1 - g['lp'].shift(6)
F['r20'] = lp1 - g['lp'].shift(21)
F['r5x1'] = F['r5'] - F['r1']
F['gap'] = np.log(D['o'] * D['adj']) - lp1
F['m15'] = np.log(D['c0945'] / D['o'])
F['g15'] = np.log(D['c0945'] * D['adj']) - lp1
F['last30'] = g['c_last'].shift(1).pipe(np.log) - np.log(g['c1430'].shift(1))
F['vwapdev'] = np.log(g['c_last'].shift(1) / (g['amt'].shift(1) / g['vol'].shift(1)))
F['amtr'] = np.log(g['amt'].shift(1) / g['amt'].transform(lambda s: s.shift(2).rolling(5, min_periods=3).mean()))
F['rng'] = np.log(g['hi'].shift(1) / g['lo'].shift(1))
F['vol5'] = g['r'].transform(lambda s: s.shift(1).rolling(5, min_periods=3).std())
F['vol20'] = g['r'].transform(lambda s: s.shift(1).rolling(20, min_periods=10).std())
F['intra1'] = np.log(g['c_last'].shift(1) / g['o'].shift(1))
F = F[F['td'] >= '2024-01-01']

S['day'] = S['slot'].dt.normalize()
S = S.merge(D[['instrument', 'td', 'p', 'o', 'adj']].assign(plast_prev=lambda x: x.groupby('instrument')['p'].shift(1)).rename(columns={'td': 'day', 'adj': 'adj_d'}),
            on=['instrument', 'day'], how='left')
S['dsf'] = np.log(S['c'] * S['adj'] / S['plast_prev'])
S['dso'] = np.log(S['c'] / S['o'])
S = S[S['slot'] >= '2024-01-01']

ctx = feval.load_ctx('2024-01-01', '2025-12-31')
slots = ctx['P'][['date', 'instrument']].drop_duplicates()
slots['day'] = slots['date'].dt.normalize()
X = slots.merge(F.rename(columns={'td': 'day'}), on=['day', 'instrument'], how='left')
X = X.merge(S[['slot', 'instrument', 'dsf', 'dso']].rename(columns={'slot': 'date'}), on=['date', 'instrument'], how='left')
X.to_parquet(R + 'slowX.parquet')
cols = [c for c in X.columns if c not in ('date', 'instrument', 'day')]
res = {}
for c in cols:
    t = time.time()
    d = X[['date', 'instrument']].copy()
    d['factor'] = X[c].replace([np.inf, -np.inf], np.nan)
    r = feval.evaluate(d, ctx, '2024-01-01', '2025-12-30 23:59:59')
    res[c] = r
    print(f"{c:8s} IC={r['ic_mean']:+.4f} IR={r['ic_ir']:+.3f} SR={r['sharpe_ratio']:+.1f} TO={r['turnover']:.4f} MDD={r['max_drawdown']:.3f} ({time.time()-t:.0f}s)", flush=True)
json.dump(res, open(sys.argv[1], 'w'), indent=1)
