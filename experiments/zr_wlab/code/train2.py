"""train2: same as train.py plus feature-matrix cache (SAVE_X / LOAD_X) and feature exclusion (EXCL) for controlled A/B runs.

Standalone sealed training for v3 (does not use the research server; frees raw features early; saves every model to disk).

Outputs (in /home/aiuser/work/agent):
  models_v3_<seal>_<component>.json   linear weights or flattened trees
  config_v3.json                      model-input names, seals, components
  /tmp/panel/valcomp_<component>.npy  out-of-sample component predictions (rows of year == seal) for research evaluation
"""
import gc
import json
import os
import sys
import time

TAG = os.environ.get('TAG', 'v3')
EXCL = tuple(x for x in os.environ.get('EXCL', '').split(',') if x)   # drop features whose name starts with one of these
XC = '/tmp/panel/xcache'                                               # cached training matrices (skip the 55-min feature build)
SAVE_X = os.environ.get('SAVE_X') == '1'
LOAD_X = os.environ.get('LOAD_X') == '1'
os.environ.setdefault('SLOTS_FILE', 'slots3.parquet')
sys.path.insert(0, '/home/aiuser/work/agent')
import lightgbm as lgb
import numpy as np
import pandas as pd

import feat
import fmlib
from rlib import Panel

OUT = '/home/aiuser/work/agent'
t0 = time.time()


def log(m):
    with open(f'{OUT}/progress.log', 'a', encoding='utf-8') as f:
        f.write(time.strftime('%H:%M:%S ') + m + chr(10))


if LOAD_X:
    meta = json.load(open(f'{XC}/meta.json'))
    names_all, T_, N_ = meta['names'], meta['T'], meta['N']
    X = np.load(f'{XC}/X.npy', mmap_mode='r')
    y, rt, rn, yr_ = (np.load(f'{XC}/{k}.npy') for k in ('y', 'rt', 'rn', 'yr'))
    cls_all = {p: np.load(f'{XC}/cls{p}.npy') for p in (5, 12, 25)}
    log(f'train2 loaded cache rows={len(rt)} feats={len(names_all)}')
else:
    P = Panel()
    B = feat.base_series(P)
    P._cache.clear()
    P.label()
    names_all = [k for k in B if np.isfinite(B[k][P.mask]).mean() > 0.9]
    Kall = len(names_all)
    Y = fmlib.target(P)
    Yr = P.resid_many(Y[None])[0]
    rt, rn = np.nonzero(P.mask & np.isfinite(Yr))
    yr_ = P.year[rt]
    y = Yr[rt, rn]
    T_, N_ = P.T, P.N
    yv = np.full((T_, N_), np.nan, np.float32)
    yv[rt, rn] = y
    X = np.empty((len(rt), Kall + 1), np.float32)
    for i, k in enumerate(names_all):
        X[:, i] = np.nan_to_num(P.zscore(B[k]))[rt, rn]
    X[:, Kall] = (rt % 16).astype(np.float32)
    del B, Y, Yr
    gc.collect()
    cls_all = {}
    for pct in (5, 12, 25):
        lo_ = np.nanpercentile(np.where(P.mask, yv, np.nan), pct, axis=1, keepdims=True)
        hi_ = np.nanpercentile(np.where(P.mask, yv, np.nan), 100 - pct, axis=1, keepdims=True)
        cls_all[pct] = np.where(yv >= hi_, 1.0, np.where(yv <= lo_, 0.0, np.nan))[rt, rn].astype(np.float32)
    del yv
    gc.collect()
    log(f'train2 X built rows={len(rt)} feats={Kall} {time.time()-t0:.0f}s')
    if SAVE_X:
        os.makedirs(XC, exist_ok=True)
        np.save(f'{XC}/X.npy', X)
        for k, v in (('y', y), ('rt', rt), ('rn', rn), ('yr', yr_)):
            np.save(f'{XC}/{k}.npy', v)
        for p in (5, 12, 25):
            np.save(f'{XC}/cls{p}.npy', cls_all[p])
        json.dump(dict(names=names_all, T=int(T_), N=int(N_)), open(f'{XC}/meta.json', 'w'))
        log('train2 cache saved')
    del P
    gc.collect()

if EXCL:
    keep = [i for i, k in enumerate(names_all) if not k.startswith(EXCL)] + [len(names_all)]
    names_all = [k for k in names_all if not k.startswith(EXCL)]
    X = np.ascontiguousarray(np.asarray(X)[:, keep])
else:
    X = np.ascontiguousarray(np.asarray(X))
Kall = len(names_all)
slot_i = (rt % 16).astype(int)
json.dump(names_all, open(f'{OUT}/names_all_{TAG}.json', 'w'))
log(f'train2 {TAG} feats={Kall} excl={EXCL} {time.time()-t0:.0f}s')

SEALS = [2024, 2025, 2026]
COMP = [('lin', 'linear', 0.5), ('gb', 'gbdt', 1.0), ('clf5', 'gbdt', 1.0), ('clf12', 'gbdt', 1.0), ('clf25', 'gbdt', 1.0)]
BOOK_W = 0.5
params = dict(objective='regression', learning_rate=0.1, num_leaves=15, min_data_in_leaf=5000, feature_fraction=0.7, bagging_fraction=0.5,
              bagging_freq=1, lambda_l2=20.0, num_threads=8, verbose=-1, seed=7, deterministic=True, force_row_wise=True)


def flatten(ts):
    feats, thrs, lefts, rights, leaves = [], [], [], [], []

    def rec(node):
        if 'leaf_value' in node:
            leaves.append(float(node['leaf_value']))
            return ~(len(leaves) - 1)
        idx = len(feats)
        feats.append(int(node['split_feature']))
        thrs.append(float(node['threshold']))
        lefts.append(None)
        rights.append(None)
        assert node['decision_type'] == '<='
        lefts[idx] = rec(node['left_child'])
        rights[idx] = rec(node['right_child'])
        return idx
    rec(ts)
    return dict(feat=feats, thr=thrs, left=lefts, right=rights, leaf=leaves)


def np_predict(Xm, trees):
    out = np.zeros(len(Xm))
    rows = np.arange(len(Xm))
    for t in trees:
        m = len(t['feat'])
        nl = len(t['leaf'])
        f = np.asarray(t['feat'] + [0] * nl, np.int64)
        th = np.asarray(t['thr'] + [np.inf] * nl)
        conv = lambda c: c if c >= 0 else m + ~c
        l = np.asarray([conv(c) for c in t['left']] + [m + i for i in range(nl)], np.int64)
        r = np.asarray([conv(c) for c in t['right']] + [m + i for i in range(nl)], np.int64)
        node = np.zeros(len(Xm), np.int64)
        for _ in range(16):
            node = np.where(Xm[rows, f[node]] <= th[node], l[node], r[node])
        out += np.asarray(t['leaf'])[node - m]
    return out


def pooled_ridge(mask, lam=50.0):
    W = np.zeros((16, Kall))
    for s in range(16):
        m = mask & (slot_i == s)
        A = X[m][:, :Kall].astype(np.float64)
        W[s] = np.linalg.solve(A.T @ A + lam * len(A) / 300 * np.eye(Kall), A.T @ y[m].astype(np.float64))
    return W


val = {name: np.full((T_, N_), np.nan, np.float32) for name, _, _ in COMP}
smp = np.random.default_rng(3).choice(len(X), 100000, replace=False)
for sy in SEALS:
    trn = yr_ < sy
    ev = (yr_ == sy) if sy <= 2025 else np.zeros(len(yr_), bool)
    W = pooled_ridge(trn)
    json.dump({k: [float(v) for v in W[:, i]] for i, k in enumerate(names_all)}, open(f'{OUT}/models_{TAG}_{sy}_lin.json', 'w'))
    if ev.any():
        val['lin'][rt[ev], rn[ev]] = np.einsum('nk,nk->n', X[ev][:, :Kall].astype(np.float64), W[slot_i[ev]])
    log(f'train_v3 seal {sy} lin done {time.time()-t0:.0f}s')
    for name, kind, _ in COMP[1:]:
        if name == 'gb':
            m_ = trn
            b_ = lgb.train(params, lgb.Dataset(X[m_], y[m_]), num_boost_round=120)
        else:
            c_ = cls_all[int(name[3:])]
            m_ = trn & np.isfinite(c_)
            b_ = lgb.train(dict(params, objective='binary'), lgb.Dataset(X[m_], c_[m_]), num_boost_round=120)
        trees = [flatten(t['tree_structure']) for t in b_.dump_model()['tree_info']]
        json.dump(trees, open(f'{OUT}/models_{TAG}_{sy}_{name}.json', 'w'))
        a = b_.predict(X[smp].astype(np.float64), raw_score=True)
        b2 = np_predict(X[smp].astype(np.float64), trees)
        log(f'train_v3 seal {sy} {name} done {time.time()-t0:.0f}s  numpy-vs-lgb max diff {float(np.abs(a-b2).max()):.2e}')
        if ev.any():
            val[name][rt[ev], rn[ev]] = b_.predict(X[ev], raw_score=True)
        del b_, m_
        gc.collect()
json.dump(dict(tag=TAG, sql=('v4' if TAG == 'v4' else 'v3'), inputs=names_all, seals=SEALS, components=[dict(name=n, kind=k, weight=w) for n, k, w in COMP], book_weight=BOOK_W),
          open(f'{OUT}/config_{TAG}.json', 'w'))
for name in val:
    np.save(f'/tmp/panel/valcomp_{TAG}_{name}.npy', val[name])
log(f'train_v3 ALL DONE {time.time()-t0:.0f}s')
