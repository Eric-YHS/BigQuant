import time, json, zlib
import lightgbm as lgb
t0 = time.time()
ALLF = json.load(open('/home/aiuser/work/agent/all_feats_v2.json'))
K2 = len(ALLF)
assert X74.shape[1] == K2 + 1
# ---- validation protocol (train <= 2023, validate 2024-2025): linear on 73 raw inputs + blend with the 73-feature GBDT ----
def pooled_ridge(Xm, ym, sl, mask, lam_scale=50.0):
    W = np.zeros((16, K2))
    for s in range(16):
        m = mask & (sl == s)
        A = Xm[m][:, :K2].astype(np.float64)
        W[s] = np.linalg.solve(A.T @ A + lam_scale * len(A) / 300 * np.eye(K2), A.T @ ym[m].astype(np.float64))
    return W
slot_i = slot.astype(int)
W_tr = pooled_ridge(X74, y, slot_i, tr)
lin_va = np.einsum('nk,nk->n', X74[va][:, :K2].astype(np.float64), W_tr[slot_i[va]]).astype(np.float32)
def to_mat2(vals, rows):
    M = np.full((P.T, P.N), np.nan, np.float32); M[rt[rows], rn[rows]] = vals; return M
lin73 = to_mat2(lin_va, va)
gb73 = cands['B_all_feats_120']
zz = lambda M: np.nan_to_num(P.zscore(M)).astype(np.float32)
blend = np.where(np.isfinite(gb73), zz(lin73) + zz(gb73), np.nan)
df, _ = evalset({'linear73': lin73, 'gbdt73': gb73, 'blend73': blend}, sort=False)
show(df, 5)
log(f'q17 validation done {time.time()-t0:.0f}s')

# ---- final fit on ALL rows (2021-2025) ----
W_all = pooled_ridge(X74, y, slot_i, np.ones(len(y), bool))
json.dump({k: [float(v) for v in W_all[:, i]] for i, k in enumerate(ALLF)}, open('/home/aiuser/work/agent/final_linear_v2.json', 'w'))
params = dict(objective='regression', learning_rate=0.1, num_leaves=15, min_data_in_leaf=5000, feature_fraction=0.7, bagging_fraction=0.5,
              bagging_freq=1, lambda_l2=20.0, num_threads=8, verbose=-1, seed=7, deterministic=True, force_row_wise=True)
bst = lgb.train(params, lgb.Dataset(X74, y, free_raw_data=False), num_boost_round=120)
log(f'q17 final gbdt trained {time.time()-t0:.0f}s')
bst.save_model('/home/aiuser/work/agent/gbdt_final_v2.txt')

def flatten(ts):
    feats, thrs, lefts, rights, leaves = [], [], [], [], []
    def rec(node):
        if 'leaf_value' in node:
            leaves.append(float(node['leaf_value'])); return ~(len(leaves) - 1)
        idx = len(feats)
        feats.append(int(node['split_feature'])); thrs.append(float(node['threshold'])); lefts.append(None); rights.append(None)
        assert node['decision_type'] == '<=', node['decision_type']
        lefts[idx] = rec(node['left_child']); rights[idx] = rec(node['right_child'])
        return idx
    root = rec(ts)
    assert root == 0 or root < 0
    return dict(feat=feats, thr=thrs, left=lefts, right=rights, leaf=leaves)
trees = [flatten(t['tree_structure']) for t in bst.dump_model()['tree_info']]
json.dump(trees, open('/home/aiuser/work/agent/final_trees_v2.json', 'w'))

def np_predict(Xm, trees):
    out = np.zeros(len(Xm))
    for t in trees:
        f = np.asarray(t['feat'], np.int64); th = np.asarray([float(f'{v:.9g}') for v in t['thr']]); l = np.asarray(t['left'], np.int64); r = np.asarray(t['right'], np.int64); lv = np.asarray([float(f'{v:.9g}') for v in t['leaf']])
        if len(f) == 0:
            out += lv[0]; continue
        node = np.zeros(len(Xm), np.int64)
        while True:
            act = np.nonzero(node >= 0)[0]
            if len(act) == 0: break
            n = node[act]
            node[act] = np.where(Xm[act, f[n]] <= th[n], l[n], r[n])
        out += lv[~node]
    return out
rng = np.random.default_rng(1)
smp = rng.choice(len(X74), 300000, replace=False)
a = bst.predict(X74[smp].astype(np.float64)); b = np_predict(X74[smp].astype(np.float64), trees)
print('numpy vs lightgbm: max|diff|', float(np.abs(a - b).max()), ' corr', float(np.corrcoef(a, b)[0, 1]), ' pred std', float(a.std()))
print('trees', len(trees), 'internal nodes total', sum(len(t['feat']) for t in trees), 'compressed bytes', len(zlib.compress(json.dumps(trees).encode())))
print('sec', round(time.time() - t0, 1))
