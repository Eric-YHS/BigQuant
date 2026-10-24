import time
import lightgbm as lgb
t0 = time.time()
clfs = {}
def train_clf(pct, tag, rounds=120):
    lo_ = np.nanpercentile(np.where(P.mask, yv, np.nan), pct, axis=1, keepdims=True)
    hi_ = np.nanpercentile(np.where(P.mask, yv, np.nan), 100 - pct, axis=1, keepdims=True)
    c_ = np.where(yv >= hi_, 1.0, np.where(yv <= lo_, 0.0, np.nan))[rt, rn]
    m_ = tr & np.isfinite(c_)
    b_ = lgb.train(dict(base_params, objective='binary'), lgb.Dataset(X_all[m_], c_[m_], free_raw_data=False), num_boost_round=rounds)
    Zm = to_mat(b_.predict(X_all[va], raw_score=True), va)
    clfs[tag] = np.where(np.isfinite(Zm), z(Zm), np.nan)
    log(f'q24 {tag} trained {time.time()-t0:.0f}s')
    return b_
train_clf(5, 'clf5'); train_clf(25, 'clf25'); train_clf(12, 'clf12')
lin_z = np.where(np.isfinite(cands['S2_all_lin']), z(cands['S2_all_lin']), np.nan)
gb_z = np.where(np.isfinite(cands['S2_all_gbdt']), z(cands['S2_all_gbdt']), np.nan)
N = lambda M: np.nan_to_num(M)
combos = {
 'clf5':            clfs['clf5'],
 'clf12':           clfs['clf12'],
 'clf25':           clfs['clf25'],
 'clf5+12+25':      z(N(clfs['clf5']) + N(clfs['clf12']) + N(clfs['clf25'])),
 'gb+clf12':        z(N(gb_z) + N(clfs['clf12'])),
 'gb+clf(5,12,25)': z(N(gb_z) + N(clfs['clf5']) + N(clfs['clf12']) + N(clfs['clf25'])),
 'lin+gb+clf12':    z(N(lin_z) + N(gb_z) + N(clfs['clf12'])),
 'lin+gb+2clf12':   z(N(lin_z) + N(gb_z) + 2 * N(clfs['clf12'])),
 'lin+gb+clf3':     z(N(lin_z) + N(gb_z) + N(clfs['clf5']) + N(clfs['clf12']) + N(clfs['clf25'])),
 'lin+gb+clf3+book':z(N(lin_z) + N(gb_z) + N(clfs['clf5']) + N(clfs['clf12']) + N(clfs['clf25']) + 0.5 * N(slowbook)),
 'gb+clf3+book':    z(N(gb_z) + N(clfs['clf5']) + N(clfs['clf12']) + N(clfs['clf25']) + 0.5 * N(slowbook)),
}
rows = []
for k, F in combos.items():
    r10 = metrics_q(np.where(vrows[:, None] & np.isfinite(cands['S2_all_gbdt']), F, np.nan), k, 0.1)
    rows.append(r10)
df = pd.DataFrame(rows).set_index('tag')
with pd.option_context('display.width', 200):
    print('decile proxy, strict, 2024-25:')
    print(df.round(4).to_string())
np.save('/tmp/panel/clf12_val.npy', clfs['clf12'])
print('sec', round(time.time() - t0, 1))
