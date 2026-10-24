import time, zlib, json, sys
import lightgbm as lgb
sys.path.insert(0, '/home/aiuser/work/agent')
import importlib, fmlib; importlib.reload(fmlib)
t0 = time.time()
FEATS = json.load(open('/home/aiuser/work/agent/final_feats_v1.json'))
K = len(FEATS)
# inputs: RAW cross-sectionally standardised features (what the submitted code can compute), NaN -> 0
Xz = np.zeros((K, P.T, P.N), np.float32)
for i, k in enumerate(FEATS):
    Xz[i] = np.nan_to_num(P.zscore(B[k])).astype(np.float32)
log(f'q14 inputs {time.time()-t0:.0f}s')
# target: standardised next-day return, residualised on lagged BARRA style + industry
Y = fmlib.target(P)
Yr = P.resid_many(Y[None])[0]
rt, rn = np.nonzero(P.mask & np.isfinite(Yr))
yr_ = P.year[rt]
slot = (rt % 16).astype(np.float32)
X = np.empty((len(rt), K + 1), np.float32)
for i in range(K):
    X[:, i] = Xz[i][rt, rn]
X[:, K] = slot
y = Yr[rt, rn]
tr = yr_ <= 2023
va = yr_ >= 2024
log(f'q14 rows {len(rt)} train {int(tr.sum())} valid {int(va.sum())}')

# --- linear baseline on the same inputs: slot-specific pooled ridge ---
W = np.zeros((16, K))
for s in range(16):
    m = tr & (slot == s)
    A = X[m][:, :K].astype(np.float64)
    W[s] = np.linalg.solve(A.T @ A + 50.0 * len(A) / 300 * np.eye(K), A.T @ y[m].astype(np.float64))
lin_pred = np.einsum('nk,nk->n', X[:, :K].astype(np.float64), W[slot.astype(int)]).astype(np.float32)
def to_mat(vals, rows):
    M = np.full((P.T, P.N), np.nan, np.float32)
    M[rt[rows], rn[rows]] = vals[rows] if len(vals) == len(rt) else vals
    return M
cands = {'linear_pooled': to_mat(lin_pred, va)}

# --- compact GBDT ---
params = dict(objective='regression', learning_rate=0.1, num_leaves=15, min_data_in_leaf=5000, feature_fraction=0.7, bagging_fraction=0.5,
              bagging_freq=1, lambda_l2=20.0, num_threads=8, verbose=-1, seed=7, deterministic=True, force_row_wise=True)
dtr = lgb.Dataset(X[tr], y[tr], categorical_feature=[K], free_raw_data=False)
bst = lgb.train(params, dtr, num_boost_round=160)
log(f'q14 trained {time.time()-t0:.0f}s')
sizes = {}
for it in (40, 80, 120, 160):
    p = bst.predict(X[va], num_iteration=it)
    M = np.full((P.T, P.N), np.nan, np.float32); M[rt[va], rn[va]] = p
    cands[f'gbdt{it}'] = M
    sizes[it] = len(zlib.compress(bst.model_to_string(num_iteration=it).encode()))
def zz(M):
    return np.nan_to_num(P.zscore(M)).astype(np.float32)
for it in (80, 120):
    cands[f'blend_lin+gbdt{it}'] = np.where(np.isfinite(cands[f'gbdt{it}']), zz(cands['linear_pooled']) + zz(cands[f'gbdt{it}']), np.nan)
df, ICn = evalset(cands, sort=False)
show(df, 10)
print('compressed model bytes by iterations:', sizes)
imp = pd.Series(bst.feature_importance('gain'), index=FEATS + ['slot']).sort_values(ascending=False)
print((imp / imp.sum()).round(3).head(12).to_string())
bst.save_model('/home/aiuser/work/agent/gbdt_q14.txt', num_iteration=120)
np.save('/tmp/panel/W_pooled_raw.npy', W)
print('sec', round(time.time() - t0, 1))
