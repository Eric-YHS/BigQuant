"""Official-evaluator comparison of component mixes using the saved out-of-sample component predictions (2024-25).

usage: python evalmix.py NAME1:w_lin,w_gb,w_c5,w_c12,w_c25,w_book  NAME2:...   (windows: 4 half years)
"""
import sys, time
import numpy as np, pandas as pd
sys.path.insert(0, '/home/aiuser/work/agent')
import feat
from bigmodule import M

S = pd.read_parquet('/tmp/panel/slots3.parquet', columns=['slot', 'instrument', 'obi5'])
slots = np.sort(S['slot'].unique()); inst = np.sort(S['instrument'].unique())
ti = np.searchsorted(slots, S['slot'].values); ci = np.searchsorted(inst, S['instrument'].values)
T, N = len(slots), len(inst)
mask = np.zeros((T, N), bool); mask[ti, ci] = True
obi5 = np.full((T, N), np.nan, np.float32); obi5[ti, ci] = S['obi5'].values
del S
comp = {n: np.load(f'/tmp/panel/valcomp_{n}.npy') for n in ('lin', 'gb', 'clf5', 'clf12', 'clf25')}
assert comp['gb'].shape == (T, N), (comp['gb'].shape, T, N)
book = -feat.roll(obi5, 3)
dates = pd.DatetimeIndex(slots)

def zs(F, clip=3.0):
    F = F.astype(np.float64)
    with np.errstate(all='ignore'):
        m = np.nanmean(F, axis=1, keepdims=True); s = np.nanstd(F, axis=1, keepdims=True)
        Z = np.clip((F - m) / np.where(s > 0, s, np.nan), -clip, clip)
        m = np.nanmean(Z, axis=1, keepdims=True); s = np.nanstd(Z, axis=1, keepdims=True)
        return (Z - m) / np.where(s > 0, s, np.nan)

Zc = {}
for n, Mx in comp.items():
    Zc[n] = np.nan_to_num(zs(np.where(mask, Mx, np.nan)))
Zc['book'] = np.nan_to_num(zs(np.where(mask, book, np.nan)))
valid = mask & np.isfinite(comp['gb'])
WINS = [('2024-01-01', '2024-06-30'), ('2024-07-01', '2024-12-31'), ('2025-01-01', '2025-06-30'), ('2025-07-01', '2025-12-31')]
for spec in sys.argv[1:]:
    name, ws = spec.split(':'); w = [float(x) for x in ws.split(',')]
    F = w[0] * Zc['lin'] + w[1] * Zc['gb'] + w[2] * Zc['clf5'] + w[3] * Zc['clf12'] + w[4] * Zc['clf25'] + w[5] * Zc['book']
    F = np.where(valid, F, np.nan)
    tt, nn = np.nonzero(np.isfinite(F))
    df = pd.DataFrame({'date': dates[tt], 'instrument': inst[nn], 'factor': F[tt, nn]})
    res = []
    for a, b in WINS:
        sub = df[(df['date'] >= a) & (df['date'] <= b + ' 23:59:59')].copy()
        fa = M.gifp_eval._latest(factor_data=sub, show=False)['factor_analyze']
        res.append((fa['ic_mean'], fa['ic_ir'], fa['sharpe_ratio'], fa['max_drawdown'], fa['turnover']))
        print(f'  {name} {a}~{b}: ic={fa["ic_mean"]:.4f} ir={fa["ic_ir"]:.3f} sr={fa["sharpe_ratio"]:.1f} mdd={fa["max_drawdown"]:.4f} to={fa["turnover"]:.4f}', flush=True)
    r = np.mean(res, axis=0)
    print(f'MIX {name} w={w}: AVG ic={r[0]:.4f} ir={r[1]:.3f} sr={r[2]:.1f} mdd={r[3]:.4f} to={r[4]:.4f}', flush=True)
