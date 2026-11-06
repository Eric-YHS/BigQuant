"""Check that wgrid.chain(S1) reproduces the real W046 notebook output on 2024-03."""
import json, sys, time
import numpy as np, pandas as pd
sys.path.insert(0, '/home/aiuser/work/agent/wlab')
import wgrid
nb = json.load(open('/home/aiuser/work/agent/W046.ipynb', encoding='utf-8'))
ns = {'__name__': 'wlab'}
for c in nb['cells']:
    if c['cell_type'] == 'code':
        exec(compile(''.join(c['source']), 'W046', 'exec'), ns)
t = time.time()
real = ns['main']({'bar1m': 'cpt_gifp_2026_stock_bar1m'}, '2024-03-01 00:00:00', '2024-03-29 23:59:59')
real['instrument'] = real['instrument'].astype(str); real['date'] = pd.to_datetime(real['date'])
s1, vol = wgrid.load('/home/aiuser/work/agent/rows/w046', 'a')
s1 = s1[(s1['date'] >= '2024-03-01') & (s1['date'] <= '2024-03-29 23:59:59')]
mine = wgrid.chain(s1, vol, {})
m = real.merge(mine, on=['date', 'instrument'], how='outer', suffixes=('_r', '_m'), indicator=True)
print('rows real', len(real), 'mine', len(mine), m['_merge'].value_counts().to_dict())
both = m[m['_merge'] == 'both']
print('max|diff|', float((both['factor_r'] - both['factor_m']).abs().max()), 'corr', float(both[['factor_r', 'factor_m']].corr().iloc[0, 1]), round(time.time() - t), 's')
