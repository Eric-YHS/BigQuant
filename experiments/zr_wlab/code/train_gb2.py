"""Stronger / bagged GBDT regression heads on the strict v3 feature set, sealed by year; saves out-of-sample predictions.

Reads the training matrices cached by `SAVE_X=1 python train2.py` (/tmp/panel/xcache) and the v3 input list
(names_all_v3.json) so the feature set equals the submitted v3 heads.  For seal year Y the model is fitted on rows with
year < Y and predicts rows with year == Y (Y = 2024, 2025), i.e. exactly how the sealed heads are used by the notebook.
Output: /home/aiuser/work/agent/rows/gbvar_oos.parquet  (date, instrument, gbA, gbB, ...)
usage: python train_gb2.py VARIANTS   e.g. A,B,C,D
"""
import gc
import json
import os
import sys
import time

import lightgbm as lgb
import numpy as np
import pandas as pd

OUT = '/home/aiuser/work/agent'
XC = '/tmp/panel/xcache'
t0 = time.time()


def log(m):
    print(time.strftime('%H:%M:%S ') + m, flush=True)


meta = json.load(open(f'{XC}/meta.json'))
names = meta['names']
v3 = json.load(open(f'{OUT}/names_all_v3.json'))
keep = [names.index(k) for k in v3] + [len(names)]          # v3 inputs + slot column, in the v3 order
X = np.load(f'{XC}/X.npy', mmap_mode='r')
X = np.ascontiguousarray(np.asarray(X)[:, keep])
y, rt, rn, yr = (np.load(f'{XC}/{k}.npy') for k in ('y', 'rt', 'rn', 'yr'))
log(f'loaded X {X.shape} ({time.time()-t0:.0f}s)')

S = pd.read_parquet('/tmp/panel/slots3.parquet', columns=['slot', 'instrument'])
slots = np.sort(S['slot'].unique())
inst = np.sort(S['instrument'].astype(str).unique())
del S
gc.collect()

BASE = dict(objective='regression', learning_rate=0.1, num_leaves=15, min_data_in_leaf=5000, feature_fraction=0.7, bagging_fraction=0.5,
            bagging_freq=1, lambda_l2=20.0, num_threads=8, verbose=-1, seed=7, deterministic=True, force_row_wise=True)
VARIANTS = {
    'A': [(dict(BASE), 120)],                                                    # = submitted v3 gb head (reference)
    'B': [(dict(BASE, learning_rate=0.03, num_leaves=31), 600)],                 # slower, deeper
    'C': [(dict(BASE, seed=s), 120) for s in (7, 11, 13, 17, 19)],               # 5-seed bagging of the v3 recipe
    'D': [(dict(BASE, learning_rate=0.05), 400)],                                # more trees, same depth
    'E': [(dict(BASE, objective='huber', alpha=0.02), 120)],                     # robust loss
}
want = sys.argv[1].split(',') if len(sys.argv) > 1 else list(VARIANTS)
res = {}
for v in want:
    pred = np.full(len(y), np.nan)
    for sy in (2024, 2025):
        trn, ev = yr < sy, yr == sy
        p = np.zeros(int(ev.sum()))
        for params, rounds in VARIANTS[v]:
            b = lgb.train(params, lgb.Dataset(X[trn], y[trn]), num_boost_round=rounds)
            p += b.predict(X[ev], raw_score=True) / len(VARIANTS[v])
            del b
            gc.collect()
        pred[ev] = p
        log(f'variant {v} seal {sy} done ({time.time()-t0:.0f}s)')
    res['gb' + v] = pred
m = (yr == 2024) | (yr == 2025)
out = pd.DataFrame({'date': pd.DatetimeIndex(slots[rt[m]]), 'instrument': inst[rn[m]]})
for k, p in res.items():
    out[k] = p[m].astype(np.float32)
path = f'{OUT}/rows/gbvar_oos.parquet'
if os.path.exists(path):
    old = pd.read_parquet(path)
    out = old.drop(columns=[c for c in out.columns if c in old.columns and c not in ('date', 'instrument')]).merge(out, on=['date', 'instrument'], how='outer')
out.to_parquet(path)
log(f'saved {path} {out.shape} cols {list(out.columns)}')
