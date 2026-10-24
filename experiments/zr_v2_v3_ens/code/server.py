"""Persistent research session: loads the panel + base series once, then executes query scripts dropped in agent/q/."""
import contextlib, glob, importlib, io, os, sys, time, traceback
sys.path.insert(0, '/home/aiuser/work/agent')
import numpy as np, pandas as pd
import rlib, feat
from rlib import Panel

t0 = time.time()
P = Panel()
B = feat.base_series(P)
P._cache.clear()
P.label()
YRS = [str(y) for y in range(2021, 2026)]


def summarize(ICn, ICr, names):
    rows = []
    for i, nm in enumerate(names):
        ic = ICn[:, i]
        r = {'name': nm, 'ic': np.nanmean(ic), 'ir': np.nanmean(ic) / np.nanstd(ic), 'raw': np.nanmean(ICr[:, i])}
        r['tr'] = np.nanmean(ic[P.year <= 2023])
        r['va'] = np.nanmean(ic[P.year >= 2024])
        for y in range(2021, 2026):
            r[str(y)] = np.nanmean(ic[P.year == y])
        rows.append(r)
    return pd.DataFrame(rows)


def evalset(dct, sort=True):
    """dct: name -> (T,N) matrix. Returns summary DataFrame (neutralised Pearson IC), and the per-slot IC array."""
    names = list(dct)
    FE = np.stack([np.asarray(dct[k], np.float32) for k in names])
    ICn, ICr = P.batch_ic(FE)
    df = summarize(ICn, ICr, names)
    if sort:
        df = df.sort_values('ic', key=lambda s: -s.abs())
    return df, ICn


def zs(x):
    return P.zscore(x).astype(np.float32)


def show(df, n=40):
    with pd.option_context('display.width', 250, 'display.max_rows', 500, 'display.max_columns', 30):
        print(df.round(4).head(n).to_string(index=False))


def log(msg):
    """Progress line visible while a query is still running (agent/progress.log)."""
    with open('/home/aiuser/work/agent/progress.log', 'a', encoding='utf-8') as fh:
        fh.write(time.strftime('%H:%M:%S ') + str(msg) + chr(10))


def free(*names):
    import gc
    for n in names:
        G.pop(n, None)
    gc.collect()


G = dict(globals())
Q = '/home/aiuser/work/agent/q'
os.makedirs(Q, exist_ok=True)
print('ready', round(time.time() - t0, 1), 'bases', len(B), flush=True)
while True:
    for f in sorted(glob.glob(Q + '/*.py')):
        out = io.StringIO()
        t1 = time.time()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(out):
            try:
                exec(compile(open(f, encoding='utf-8').read(), f, 'exec'), G)
            except BaseException:
                traceback.print_exc()
        out.write(f'\n[query sec {time.time() - t1:.1f}]\n')
        open(f + '.out', 'w', encoding='utf-8').write(out.getvalue())
        os.rename(f, f + '.ran')
        open(f + '.fin', 'w').write('1')
    time.sleep(0.3)
