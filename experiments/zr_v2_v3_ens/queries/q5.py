import time, importlib, sys
import lightgbm as lgb
t0 = time.time()
Zs = np.load('/tmp/panel/Zs_v2.npy', mmap_mode='r')
K = Zs.shape[0]
Y = fmlib.target(P) if 'fmlib' in globals() else None
if Y is None:
    sys.path.insert(0, '/home/aiuser/work/agent'); import fmlib; Y = fmlib.target(P)
F1 = np.load('/tmp/panel/F1_v2.npy')
rt, rn = np.nonzero(P.mask & np.isfinite(Y))
yr = P.year[rt]
X = np.empty((len(rt), K + 1), np.float32)
for k in range(K):
    X[:, k] = np.nan_to_num(np.asarray(Zs[k])[rt, rn])
X[:, K] = rt % 16
y = Y[rt, rn]
tr = yr <= 2023
va = yr >= 2024
print('rows', len(rt), 'train', int(tr.sum()), 'valid', int(va.sum()), 'build sec', round(time.time() - t0, 1), flush=True)
params = dict(objective='regression', learning_rate=0.05, num_leaves=63, min_data_in_leaf=3000, feature_fraction=0.8,
              bagging_fraction=0.5, bagging_freq=1, lambda_l2=10.0, num_threads=8, verbose=-1, seed=7, deterministic=True, force_row_wise=True)
dtr = lgb.Dataset(X[tr], y[tr], categorical_feature=[K], free_raw_data=False)
bst = lgb.train(params, dtr, num_boost_round=450)
print('train sec', round(time.time() - t0, 1), flush=True)
cands = {'linearFM': F1}
for it in (150, 300, 450):
    p = bst.predict(X[va], num_iteration=it)
    M = np.full((P.T, P.N), np.nan, np.float32)
    M[rt[va], rn[va]] = p
    cands[f'gbdt{it}'] = M
    print('predicted', it, round(time.time() - t0, 1), flush=True)
df, ICn = evalset(cands, sort=False)
show(df, 10)
# validation-only IC per candidate (2024-25), rank IC style skipped
imp = pd.Series(bst.feature_importance('gain'), index=POOL_NAMES + ['slot'] if 'POOL_NAMES' in globals() else None)
print('sec', round(time.time() - t0, 1))
