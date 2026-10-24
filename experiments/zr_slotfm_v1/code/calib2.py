import time, sys
import numpy as np, pandas as pd
sys.path.insert(0, '/home/aiuser/work/agent')
from rlib import Panel, STYLES

P = Panel(start='2024-01-02', end='2024-01-31 23:59:59')
F = P.mat('obi5', np.float64)
print('OFFICIAL: ic=-0.0348 ir=-0.485 sr=-20.83 to=0.594 mdd=0.489')
Xfull = P.X.copy()
ns = len(STYLES)
variants = {
    'style+ind': slice(None),
    'style only (+const)': None,
    'ind only': None,
}
def run(name, X):
    P.X = X
    G = P.neutralize(F)
    for kind in ('pearson', 'spearman'):
        ic = P.ic(G, kind)
        print(f'{name:22s} {kind:8s}: ic={np.nanmean(ic):+.4f} ir={np.nanmean(ic)/np.nanstd(ic):+.3f}', end='  ')
    ls, to = P.long_short(G, 0.1)
    l = ls[np.isfinite(ls)]
    eq = np.cumsum(np.nan_to_num(ls))
    print(f'| q.1 sr={l.mean()/l.std()*np.sqrt(16*252):+.1f} to={np.nanmean(to):.3f} mdd={(np.maximum.accumulate(eq)-eq).max():.3f}')

run('style+ind', Xfull)
Xs = np.concatenate([Xfull[:, :, :ns], np.ones((P.D, P.N, 1), np.float32)], axis=2)
run('style only (+const)', Xs)
for k in range(ns):  # drop one style at a time to see which style drives it
    cols = [j for j in range(Xfull.shape[2]) if j != k]
    run(f'drop {STYLES[k]}', Xfull[:, :, cols])
run('ind only', Xfull[:, :, ns:])
Xc = np.ones((P.D, P.N, 1), np.float32)
run('const only', Xc)
# size only / liquidity only
for nm in ('SIZE', 'LIQUIDTY', 'RESVOL', 'BETA'):
    k = STYLES.index(nm)
    run(f'{nm}+const', np.concatenate([Xfull[:, :, [k]], Xc], axis=2))
