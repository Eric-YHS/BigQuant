"""Batch screening of all candidate features (single process, day-batched BLAS)."""
import sys, time
import numpy as np, pandas as pd
sys.path.insert(0, '/home/aiuser/work/agent')
from rlib import Panel
import feat

t0 = time.time()
P = Panel()
B = feat.base_series(P)
names, FE = feat.expand_array(B)
print('features', len(names), FE.shape, round(time.time() - t0, 1), flush=True)
P.label()
ICn, ICr = P.batch_ic(FE)
print('batch ic done', round(time.time() - t0, 1), flush=True)
np.save('/tmp/panel/ic_neu_v1.npy', ICn)
pd.Series(names).to_csv('/tmp/panel/names_v1.csv', index=False)
rows = []
cov = np.array([np.isfinite(FE[i][P.mask]).mean() for i in range(len(names))])
for i, nm in enumerate(names):
    ic = ICn[:, i]
    r = {'name': nm, 'cov': cov[i], 'ic': np.nanmean(ic), 'ir': np.nanmean(ic) / np.nanstd(ic), 'raw_ic': np.nanmean(ICr[:, i])}
    for y in range(2021, 2026):
        r[str(y)] = np.nanmean(ic[P.year == y])
    rows.append(r)
df = pd.DataFrame(rows)
ys = [str(y) for y in range(2021, 2026)]
df['same'] = np.sign(df[ys]).nunique(axis=1) == 1
df = df.sort_values('ic', key=lambda s: -s.abs())
df.to_csv('/home/aiuser/work/agent/screen_v2.csv', index=False)
pd.set_option('display.width', 250); pd.set_option('display.max_rows', 500)
print(df.round(4).head(60).to_string(index=False))
print('sec', round(time.time() - t0, 1))
