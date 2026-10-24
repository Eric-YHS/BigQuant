"""Train/serve skew check: compare the submitted notebook's output with the research-side reconstruction, day by day."""
import json, sys, time
import numpy as np, pandas as pd
sys.path.insert(0, '/home/aiuser/work/agent')
import feat
nbp, start, end = sys.argv[1], sys.argv[2], sys.argv[3]
nb = json.load(open(nbp, encoding='utf-8'))
ns = {'__name__': 'submission_module'}
exec(compile(''.join(nb['cells'][0]['source']), 'nb', 'exec'), ns)
t0 = time.time()
A = ns['main']({'bar1m': 'cpt_gifp_2026_stock_bar1m'}, start + ' 00:00:00', end + ' 23:59:59')
print('main rows', len(A), 'sec', round(time.time() - t0), flush=True)

S = pd.read_parquet('/tmp/panel/slots3.parquet', columns=['slot', 'instrument', 'obi5'])
slots = np.sort(S['slot'].unique()); inst = np.sort(S['instrument'].unique())
ti = np.searchsorted(slots, S['slot'].values); ci = np.searchsorted(inst, S['instrument'].values)
T, N = len(slots), len(inst)
mask = np.zeros((T, N), bool); mask[ti, ci] = True
obi5 = np.full((T, N), np.nan, np.float32); obi5[ti, ci] = S['obi5'].values
comp = {n: np.load(f'/tmp/panel/valcomp_{n}.npy') for n in ('lin', 'gb', 'clf5', 'clf12', 'clf25')}
def zs(F, clip=3.0):
    F = F.astype(np.float64)
    with np.errstate(all='ignore'):
        m = np.nanmean(F, axis=1, keepdims=True); s = np.nanstd(F, axis=1, keepdims=True)
        Z = np.clip((F - m) / np.where(s > 0, s, np.nan), -clip, clip)
        m = np.nanmean(Z, axis=1, keepdims=True); s = np.nanstd(Z, axis=1, keepdims=True)
        return (Z - m) / np.where(s > 0, s, np.nan)
W = dict(lin=0.5, gb=1.0, clf5=1.0, clf12=1.0, clf25=1.0)
F = np.zeros((T, N))
for n, w in W.items():
    F += w * np.nan_to_num(zs(np.where(mask, comp[n], np.nan)))
F += 0.5 * np.nan_to_num(zs(np.where(mask, -feat.roll(obi5, 3), np.nan)))
F = np.where(mask & np.isfinite(comp['gb']), F, np.nan)
tt, nn = np.nonzero(np.isfinite(F))
B = pd.DataFrame({'date': pd.DatetimeIndex(slots[tt]), 'instrument': inst[nn], 'factor': F[tt, nn]})
B = B[(B['date'] >= start) & (B['date'] <= end + ' 23:59:59')]
m = A.merge(B, on=['date', 'instrument'], suffixes=('_main', '_res'))
print('overlap', len(m), 'main', len(A), 'research', len(B))
def spear(g):
    return g['factor_main'].rank().corr(g['factor_res'].rank())
c = m.groupby('date').apply(spear)
cd = c.groupby(c.index.normalize()).mean()
print('mean per-slot rank corr main vs research:', round(float(c.mean()), 4), ' min', round(float(c.min()), 4))
bad = cd[cd < 0.98]
print('days with mean corr < 0.98:', len(bad)); print(bad.round(3).to_string())
byslot = c.groupby(c.index.strftime('%H:%M')).mean()
print('corr by slot:', byslot.round(3).to_dict())
