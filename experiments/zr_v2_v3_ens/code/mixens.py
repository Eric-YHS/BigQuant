"""Official-evaluator test of ensembles of v3 / M008 / v2tr on the exact rows of the v3 output.

usage: python mixens.py NAME:w_v3,w_m008,w_v2 ...
"""
import sys, re, io, contextlib
import numpy as np, pandas as pd
from bigmodule import M
V3 = pd.read_parquet('/tmp/v3_comps.parquet', columns=['date', 'instrument', 'factor']).rename(columns={'factor': 'v3'})
V3['instrument'] = V3['instrument'].astype(str)
for tag, path in (('m008', '/tmp/m008.parquet'), ('v2', '/tmp/v2tr.parquet')):
    X = pd.read_parquet(path).rename(columns={'factor': tag}); X['instrument'] = X['instrument'].astype(str)
    V3 = V3.merge(X, on=['date', 'instrument'], how='left')
print('rows', len(V3), 'coverage m008', round(V3['m008'].notna().mean(), 4), 'v2', round(V3['v2'].notna().mean(), 4), flush=True)
def zcol(c):
    g = V3.groupby('date')[c]
    z = (V3[c] - g.transform('mean')) / g.transform('std')
    return z.clip(-3, 3).fillna(0.0).values
Z = {c: zcol(c) for c in ('v3', 'm008', 'v2')}
WINS = [('2024-01-01', '2024-06-30'), ('2024-07-01', '2024-12-31'), ('2025-01-01', '2025-06-30'), ('2025-07-01', '2025-12-30')]
for spec in sys.argv[1:]:
    name, ws = spec.split(':'); w = [float(x) for x in ws.split(',')]
    f = w[0] * Z['v3'] + w[1] * Z['m008'] + w[2] * Z['v2']
    res = []
    for a, b in WINS:
        m = (V3['date'] >= a) & (V3['date'] <= b + ' 23:59:59')
        df = V3.loc[m, ['date', 'instrument']].copy(); df['factor'] = f[m.values]
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(buf):
            fa = M.gifp_eval._latest(factor_data=df, show=False)['factor_analyze']
        res.append((fa['ic_mean'], fa['ic_ir'], fa['sharpe_ratio'], fa['max_drawdown'], fa['turnover']))
        print(f'  {name} {a}~{b}: ic={fa["ic_mean"]:.4f} ir={fa["ic_ir"]:.3f} sr={fa["sharpe_ratio"]:.1f} mdd={fa["max_drawdown"]:.4f} to={fa["turnover"]:.4f}', flush=True)
    r = np.mean(res, axis=0)
    print(f'MIX {name} w={w}: AVG ic={r[0]:.4f} ir={r[1]:.3f} sr={r[2]:.1f} mdd={r[3]:.4f} to={r[4]:.4f}', flush=True)
