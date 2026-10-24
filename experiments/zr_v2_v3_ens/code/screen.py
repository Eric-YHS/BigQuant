"""Screen candidate features: neutralised Pearson IC overall and per year (parallel, fork)."""
import multiprocessing as mp
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, '/home/aiuser/work/agent')
from rlib import Panel
import feat

P = None
FE = None


def work(name):
    F = FE[name]
    G = P.neutralize(F)
    ic = P.ic(G, 'pearson')
    row = {'name': name, 'cov': float(np.isfinite(F[P.mask]).mean())}
    mu, sd = np.nanmean(ic), np.nanstd(ic)
    row['ic'] = mu
    row['ir'] = mu / sd
    for y in range(2021, 2026):
        row[str(y)] = np.nanmean(ic[P.year == y])
    return row


if __name__ == '__main__':
    t0 = time.time()
    P = Panel()
    print('panel', P.T, P.N, round(time.time() - t0, 1), flush=True)
    B = feat.base_series(P)
    FE = feat.expand(B)
    print('features', len(FE), round(time.time() - t0, 1), flush=True)
    P.label()
    names = list(FE)
    ctx = mp.get_context('fork')
    with ctx.Pool(7) as pool:
        rows = pool.map(work, names, chunksize=4)
    df = pd.DataFrame(rows)
    df['same'] = (np.sign(df[[str(y) for y in range(2021, 2026)]]).nunique(axis=1) == 1)
    df['minabs'] = df[[str(y) for y in range(2021, 2026)]].abs().min(axis=1)
    df = df.sort_values('ic', key=lambda s: -s.abs())
    df.to_csv('/home/aiuser/work/agent/screen_v1.csv', index=False)
    pd.set_option('display.width', 250)
    pd.set_option('display.max_rows', 500)
    print(df.round(4).head(70).to_string(index=False))
    print('sec', round(time.time() - t0, 1))
