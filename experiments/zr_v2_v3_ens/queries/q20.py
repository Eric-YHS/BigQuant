import time, json, sys
import lightgbm as lgb
sys.path.insert(0, '/home/aiuser/work/agent')
import importlib, fmlib; importlib.reload(fmlib)
t0 = time.time()
Y = fmlib.target(P)
Yr = P.resid_many(Y[None])[0]
rt, rn = np.nonzero(P.mask & np.isfinite(Yr))
yr_ = P.year[rt]
slot = (rt % 16).astype(np.float32)
y = Yr[rt, rn]
tr = yr_ <= 2023
va = yr_ >= 2024
names_all = [k for k in B.keys() if np.isfinite(B[k][P.mask]).mean() > 0.9]
Kall = len(names_all)
X_all = np.empty((len(rt), Kall + 1), np.float32)
for i, k in enumerate(names_all):
    X_all[:, i] = np.nan_to_num(P.zscore(B[k]))[rt, rn]
    if i % 30 == 0: log(f'q20 X col {i}/{Kall} {time.time()-t0:.0f}s')
X_all[:, Kall] = slot
log(f'q20 X built rows={len(rt)} feats={Kall} {time.time()-t0:.0f}s')
f48 = json.load(open('/home/aiuser/work/agent/final_feats_v1.json'))
f73 = json.load(open('/home/aiuser/work/agent/all_feats_v2.json'))
base_params = dict(objective='regression', learning_rate=0.1, num_leaves=15, min_data_in_leaf=5000, feature_fraction=0.7, bagging_fraction=0.5,
                   bagging_freq=1, lambda_l2=20.0, num_threads=8, verbose=-1, seed=7, deterministic=True, force_row_wise=True)
slot_i = slot.astype(int)
def pooled_ridge(Xm, mask, K, lam=50.0):
    W = np.zeros((16, K))
    for s in range(16):
        m = mask & (slot_i == s)
        A = Xm[m][:, :K].astype(np.float64)
        W[s] = np.linalg.solve(A.T @ A + lam * len(A) / 300 * np.eye(K), A.T @ y[m].astype(np.float64))
    return W
def to_mat(vals, rows):
    M = np.full((P.T, P.N), np.nan, np.float32); M[rt[rows], rn[rows]] = vals; return M
cands = {}
def run(names, tag, rounds=120):
    cidx = [names_all.index(k) for k in names if k in names_all]
    Xs = X_all[:, cidx + [Kall]]
    K = len(cidx)
    W = pooled_ridge(Xs, tr, K)
    lin = np.einsum('nk,nk->n', Xs[va][:, :K].astype(np.float64), W[slot_i[va]]).astype(np.float32)
    cands[tag + '_lin'] = to_mat(lin, va)
    b = lgb.train(base_params, lgb.Dataset(Xs[tr], y[tr], free_raw_data=False), num_boost_round=rounds)
    cands[tag + '_gbdt'] = to_mat(b.predict(Xs[va]), va)
    log(f'q20 {tag} done K={K} {time.time()-t0:.0f}s')
    return b
b48 = run(f48, 'S0_48')
b73 = run(f73, 'S1_73')
ball = run(names_all, 'S2_all')
zz = lambda M: np.nan_to_num(P.zscore(M)).astype(np.float32)
cands['S2_blend'] = np.where(np.isfinite(cands['S2_all_gbdt']), zz(cands['S2_all_lin']) + zz(cands['S2_all_gbdt']), np.nan)
df, ICn = evalset(cands, sort=False)
show(df, 12)
tod = np.tile(np.arange(16), P.D)
names = list(cands)
print('IC by slot (2024-25), strict panel:')
for k in ('S0_48_gbdt', 'S2_all_gbdt', 'S2_blend'):
    i = names.index(k)
    print(f'{k:12s}', [round(float(np.nanmean(ICn[(tod == s) & (P.year >= 2024), i])), 3) for s in range(16)])
imp = pd.Series(ball.feature_importance('gain'), index=names_all + ['slot']).sort_values(ascending=False)
print((imp / imp.sum()).round(3).head(18).to_string())
json.dump(names_all, open('/home/aiuser/work/agent/names_all_v3.json', 'w'))
print('sec', round(time.time() - t0, 1))
