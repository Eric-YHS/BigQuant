import time, json
import lightgbm as lgb
t0 = time.time()
base = dict(objective='regression', learning_rate=0.1, num_leaves=15, min_data_in_leaf=5000, feature_fraction=0.7, bagging_fraction=0.5,
            bagging_freq=1, lambda_l2=20.0, num_threads=8, verbose=-1, seed=7, deterministic=True, force_row_wise=True)

def fit_eval(Xm, params, rounds):
    dtr = lgb.Dataset(Xm[tr], y[tr], free_raw_data=False)
    b = lgb.train(params, dtr, num_boost_round=rounds)
    M = np.full((P.T, P.N), np.nan, np.float32)
    M[rt[va], rn[va]] = b.predict(Xm[va])
    log(f'q16 fitted rounds={rounds} {time.time()-t0:.0f}s')
    return b, M

cands = {}
_, cands['A_slotnum_120'] = fit_eval(X, base, 120)
_, cands['F_lr05_240'] = fit_eval(X, dict(base, learning_rate=0.05), 240)
_, cands['C_leaves31_120'] = fit_eval(X, dict(base, num_leaves=31, min_data_in_leaf=3000), 120)
_, cands['G_leaves7_200'] = fit_eval(X, dict(base, num_leaves=7, min_data_in_leaf=8000), 200)
# all usable bases as inputs
ALL = [k for k in B.keys() if np.isfinite(B[k][P.mask]).mean() > 0.9]
X74 = np.empty((len(rt), len(ALL) + 1), np.float32)
for i, k in enumerate(ALL):
    X74[:, i] = np.nan_to_num(P.zscore(B[k]))[rt, rn].astype(np.float32)
X74[:, -1] = slot
log(f'q16 X74 built {len(ALL)} feats {time.time()-t0:.0f}s')
_, cands['B_all_feats_120'] = fit_eval(X74, base, 120)
df, ICn = evalset(cands, sort=False)
show(df, 10)
json.dump(ALL, open('/home/aiuser/work/agent/all_feats_v2.json', 'w'))
print('n all feats', len(ALL), 'sec', round(time.time() - t0, 1))
