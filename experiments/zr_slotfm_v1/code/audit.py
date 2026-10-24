import sys, time
import numpy as np, pandas as pd
sys.path.insert(0, '/home/aiuser/work/agent')
import importlib
mod = importlib.import_module(sys.argv[1])
DS = {'bar1m': 'cpt_gifp_2026_stock_bar1m'}
t = time.time()
a = mod.main(DS, '2024-03-01 00:00:00', '2024-03-15 23:59:59')
print('A rows', len(a), 'sec', round(time.time() - t, 1), flush=True)
t = time.time()
b = mod.main(DS, '2024-03-01 00:00:00', '2024-03-29 23:59:59')
print('B rows', len(b), 'sec', round(time.time() - t, 1), flush=True)
c = mod.main(DS, '2024-03-08 00:00:00', '2024-03-29 23:59:59')
print('C rows', len(c), flush=True)

def cmp(x, y, name):
    m = x.merge(y, on=['date', 'instrument'], suffixes=('_x', '_y'))
    d = (m['factor_x'] - m['factor_y']).abs()
    print(f'{name}: overlap={len(m)} of {len(x)} max|diff|={d.max():.3e} mean|diff|={d.mean():.3e}')

# future-leak audit: values on dates <= 03-15 must not depend on later data
cmp(a, b[b['date'] <= pd.Timestamp('2024-03-15 23:59:59')], 'end-date audit (A vs B<=03-15)')
# history audit: same dates computed from a later start must agree (lookback is sufficient)
cmp(b[b['date'] >= pd.Timestamp('2024-03-08')], c, 'start-date audit (B>=03-08 vs C)')
slots = sorted(b['date'].dt.strftime('%H:%M').unique())
print('slots', len(slots), slots)
g = b.groupby('date')['instrument'].nunique()
print('per-slot instruments min/med/max', g.min(), g.median(), g.max())
print('dtypes', dict(b.dtypes.astype(str)))
print('dups', b.duplicated(['date', 'instrument']).sum(), 'nonfinite', (~np.isfinite(b['factor'])).sum(), 'cols', list(b.columns))
