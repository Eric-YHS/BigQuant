import inspect, time, sys
import numpy as np, pandas as pd, dai
from bigmodule import M

sys.path.insert(0, '/home/aiuser/work/agent')
from factor_demo import main

f = M.gifp_eval._latest
print('SIG', inspect.signature(f))
print('DOC', (f.__doc__ or '')[:4000])

BAR = 'cpt_gifp_2026_stock_bar1m'
t = time.time()
try:
    print(dai.query(f"SELECT min(date) mn, max(date) mx FROM {BAR}").df())
except Exception as e:
    print('minmax err', repr(e)[:300])
print('t', round(time.time() - t, 1))
try:
    print(dai.query("SELECT min(date) mn, max(date) mx, count(DISTINCT instrument) n FROM cpt_gifp_2026_instruments").df())
except Exception as e:
    print('inst err', repr(e)[:300])

t = time.time()
df = main({'bar1m': BAR}, '2024-01-02 00:00:00', '2024-01-31 23:59:59')
print('factor', df.shape, 'sec', round(time.time() - t, 1))
print(df.dtypes)
df['instrument'] = df['instrument'].astype(str)
df['factor'] = df['factor'].astype('float64')
t = time.time()
try:
    res = M.gifp_eval._latest(factor_data=df, show=False)
    print('eval sec', round(time.time() - t, 1), type(res))
    if hasattr(res, 'keys'):
        print('keys', list(res.keys()))
    print(repr(res)[:5000])
except Exception:
    import traceback; traceback.print_exc()
