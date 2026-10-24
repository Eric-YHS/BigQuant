import time, json
import lightgbm as lgb
t0 = time.time()
names_all = json.load(open('/home/aiuser/work/agent/names_all_v3.json'))
Kall = len(names_all)
assert X_all.shape[1] == Kall + 1
SEALS = [2024, 2025, 2026]
COMP = [('lin', 'linear', 0.5), ('gb', 'gbdt', 1.0), ('clf5', 'gbdt', 1.0), ('clf12', 'gbdt', 1.0), ('clf25', 'gbdt', 1.0)]
BOOK_W = 0.5
def flatten(ts):
    feats, thrs, lefts, rights, leaves = [], [], [], [], []
    def rec(node):
        if 'leaf_value' in node:
            leaves.append(float(node['leaf_value'])); return ~(len(leaves) - 1)
        idx = len(feats)
        feats.append(int(node['split_feature'])); thrs.append(float(node['threshold'])); lefts.append(None); rights.append(None)
        assert node['decision_type'] == '<='
        lefts[idx] = rec(node['left_child']); rights[idx] = rec(node['right_child'])
        return idx
    rec(ts)
    return dict(feat=feats, thr=thrs, left=lefts, right=rights, leaf=leaves)
def trees_of(b): return [flatten(t['tree_structure']) for t in b.dump_model()['tree_info']]
def np_predict(Xm, trees):
    out = np.zeros(len(Xm)); rows = np.arange(len(Xm))
    for t in trees:
        f = np.asarray(t['feat'] + [0] * len(t['leaf']), np.int64); m = len(t['feat'])
        th = np.asarray([float(f'{v:.9g}') for v in t['thr']] + [np.inf] * len(t['leaf']))
        conv = lambda c: c if c >= 0 else m + ~c
        l = np.asarray([conv(c) for c in t['left']] + [m + i for i in range(len(t['leaf']))], np.int64)
        r = np.asarray([conv(c) for c in t['right']] + [m + i for i in range(len(t['leaf']))], np.int64)
        lv = np.asarray([float(f'{v:.9g}') for v in t['leaf']])
        node = np.zeros(len(Xm), np.int64)
        for _ in range(16):
            node = np.where(Xm[rows, f[node]] <= th[node], l[node], r[node])
        out += lv[node - m]
    return out
yv = np.full((P.T, P.N), np.nan, np.float32); yv[rt, rn] = y
cut = {}
for pct in (5, 12, 25):
    cut[pct] = (np.nanpercentile(np.where(P.mask, yv, np.nan), pct, axis=1, keepdims=True), np.nanpercentile(np.where(P.mask, yv, np.nan), 100 - pct, axis=1, keepdims=True))
cls_all = {}
for pct in (5, 12, 25):
    lo_, hi_ = cut[pct]
    cls_all[pct] = np.where(yv >= hi_, 1.0, np.where(yv <= lo_, 0.0, np.nan))[rt, rn]
models = {}
val_comp = {c[0]: np.full((P.T, P.N), np.nan, np.float32) for c in COMP}
for sy in SEALS:
    trn = yr_ < sy
    ev = (yr_ == sy) if sy <= 2025 else np.zeros(len(yr_), bool)
    models[str(sy)] = {}
    # linear
    W = pooled_ridge(X_all, trn, Kall)
    models[str(sy)]['lin'] = {k: [float(v) for v in W[:, i]] for i, k in enumerate(names_all)}
    if ev.any():
        val_comp['lin'][rt[ev], rn[ev]] = np.einsum('nk,nk->n', X_all[ev][:, :Kall].astype(np.float64), W[slot_i[ev]])
    # regression + classifiers
    for name, kind, _ in COMP[1:]:
        if name == 'gb':
            m_ = trn; tgt = y
            prm = base_params
            b_ = lgb.train(prm, lgb.Dataset(X_all[m_], tgt[m_], free_raw_data=False), num_boost_round=120)
        else:
            pct = int(name[3:]); c_ = cls_all[pct]; m_ = trn & np.isfinite(c_)
            b_ = lgb.train(dict(base_params, objective='binary'), lgb.Dataset(X_all[m_], c_[m_], free_raw_data=False), num_boost_round=120)
        tr_ = trees_of(b_)
        models[str(sy)][name] = tr_
        smp = np.random.default_rng(3).choice(len(X_all), 100000, replace=False)
        a = b_.predict(X_all[smp].astype(np.float64), raw_score=True); b2 = np_predict(X_all[smp].astype(np.float64), tr_)
        log(f'q26 seal {sy} {name} trained {time.time()-t0:.0f}s  numpy-vs-lgb max diff {float(np.abs(a-b2).max()):.2e}')
        if ev.any():
            val_comp[name][rt[ev], rn[ev]] = b_.predict(X_all[ev], raw_score=True)
json.dump(models, open('/home/aiuser/work/agent/models_v3.json', 'w'))
json.dump(dict(tag='v3', inputs=names_all, seals=SEALS, components=[dict(name=n, kind=k, weight=w) for n, k, w in COMP], book_weight=BOOK_W),
          open('/home/aiuser/work/agent/config_v3.json', 'w'))
# ---- research metrics of the sealed protocol (2024 rows with the 2024 seal, 2025 rows with the 2025 seal) ----
Fv = np.zeros((P.T, P.N), np.float32)
okrow = (P.year >= 2024)
for name, kind, w in COMP:
    M = val_comp[name]
    Fv += w * np.nan_to_num(P.zscore(np.where(okrow[:, None], M, np.nan))).astype(np.float32)
Fv += BOOK_W * np.nan_to_num(P.zscore(np.where(okrow[:, None], -feat.roll(B['obi5'], 3), np.nan))).astype(np.float32)
Fv = np.where(okrow[:, None] & P.mask & np.isfinite(val_comp['gb']), Fv, np.nan)
rows_ = [metrics_q(Fv, 'v3_sealed', 0.1), metrics(Fv, 'v3_sealed_q.2')]
df = pd.DataFrame(rows_).set_index('tag')
with pd.option_context('display.width', 200): print(df.round(4).to_string())
yrs = P.year
G = P.neutralize(Fv); ic = P.ic(G)
print('IC by year  2024: %.4f   2025: %.4f' % (np.nanmean(ic[yrs == 2024]), np.nanmean(ic[yrs == 2025])))
print('sec', round(time.time() - t0, 1))
