import time, sys
import numpy as np, pandas as pd
sys.path.insert(0, '/home/aiuser/work/agent')
from rlib import Panel

t = time.time()
P = Panel(start='2024-01-02', end='2024-01-31 23:59:59')
print('panel', P.T, P.N, 'D', P.D, 'sec', round(time.time() - t, 1))
F = P.mat('obi5', np.float64)
print('OFFICIAL: ic=-0.0348 ir=-0.485 sr=-20.83 to=0.594 mdd=0.489')

R = P.label()
print('label nan frac', np.isnan(R[P.mask]).mean().round(4))
for neutral in (False, True):
    G = P.neutralize(F) if neutral else P.zscore(F)
    for kind in ('pearson', 'spearman'):
        ic = P.ic(G, kind)
        print(f'neutral={neutral} {kind}: ic={np.nanmean(ic):+.4f} ir={np.nanmean(ic)/np.nanstd(ic):+.3f} n={np.isfinite(ic).sum()}')
    for q in (0.1, 0.2, 0.3, 0.5):
        ls, to = P.long_short(G, q)
        l = ls[np.isfinite(ls)]
        sr = l.mean() / l.std()
        eq_sum = np.cumsum(np.nan_to_num(ls)); mdd_sum = (np.maximum.accumulate(eq_sum) - eq_sum).max()
        eq_c = np.cumprod(1 + np.nan_to_num(ls)); mdd_c = ((np.maximum.accumulate(eq_c) - eq_c) / np.maximum.accumulate(eq_c)).max()
        print(f'  q={q}: sr_per={sr:+.3f} sr_ann16x252={sr*np.sqrt(16*252):+.2f} sr_ann252={sr*np.sqrt(252):+.2f} to={np.nanmean(to):.3f} mdd_sum={mdd_sum:.3f} mdd_comp={mdd_c:.3f} mean_ls={l.mean():+.5f}')
