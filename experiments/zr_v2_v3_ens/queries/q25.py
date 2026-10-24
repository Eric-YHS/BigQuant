import time
import lightgbm as lgb
t0 = time.time()
# ---- one-sided detectors: P(top 10%) and P(bottom 10%) against the whole cross-section ----
def detector(pct, top, tag, rounds=120):
    cut = np.nanpercentile(np.where(P.mask, yv, np.nan), 100 - pct if top else pct, axis=1, keepdims=True)
    c_ = (np.where(yv >= cut, 1.0, 0.0) if top else np.where(yv <= cut, 1.0, 0.0))[rt, rn]
    b_ = lgb.train(dict(base_params, objective='binary'), lgb.Dataset(X_all[tr], c_[tr], free_raw_data=False), num_boost_round=rounds)
    M = to_mat(b_.predict(X_all[va], raw_score=True), va)
    log(f'q25 {tag} trained {time.time()-t0:.0f}s')
    return M
Lg = detector(10, True, 'long10'); Sh = detector(10, False, 'short10')
det = np.where(np.isfinite(Lg) & np.isfinite(Sh), z(Lg) - z(Sh), np.nan)
Zdet = np.where(np.isfinite(det), z(det), np.nan)
# ---- LambdaRank: relevance = decile of the residualised return inside each (day, slot) cross-section ----
def decile_labels(M, sign=1.0):
    X = sign * M
    r = pd.DataFrame(np.where(P.mask, X, np.nan)).rank(axis=1, pct=True).values
    return np.clip(np.floor(r * 10), 0, 9)
dec_up = decile_labels(yv)[rt, rn]
cnt = np.bincount(rt, minlength=P.T)
def rank_model(labels, tag, rounds=100):
    idx = np.nonzero(tr)[0]
    grp = cnt[np.unique(rt[idx])]
    prm = dict(base_params, objective='lambdarank', metric='ndcg', lambdarank_truncation_level=60, label_gain=list(range(10)), num_leaves=15)
    d_ = lgb.Dataset(X_all[idx], labels[idx], group=grp, free_raw_data=False)
    b_ = lgb.train(prm, d_, num_boost_round=rounds)
    M = to_mat(b_.predict(X_all[va]), va)
    log(f'q25 {tag} trained {time.time()-t0:.0f}s')
    return M
Rk_up = rank_model(dec_up, 'rank_up')
Rk_dn = rank_model(9 - dec_up, 'rank_dn')
rk = np.where(np.isfinite(Rk_up) & np.isfinite(Rk_dn), z(Rk_up) - z(Rk_dn), np.nan)
Zrk = np.where(np.isfinite(rk), z(rk), np.nan)
best_prev = z(N(lin_z) + N(gb_z) + N(clfs['clf5']) + N(clfs['clf12']) + N(clfs['clf25']) + 0.5 * N(slowbook))
combos = {
  'detectors (long-short)': Zdet,
  'lambdarank pair': Zrk,
  'best_prev': best_prev,
  'best_prev + detectors': z(N(best_prev) + N(Zdet)),
  'best_prev + lambdarank': z(N(best_prev) + N(Zrk)),
  'best_prev + det + rank': z(N(best_prev) + N(Zdet) + N(Zrk)),
}
rows = []
for k, F in combos.items():
    rows.append(metrics_q(np.where(vrows[:, None] & np.isfinite(cands['S2_all_gbdt']), F, np.nan), k, 0.1))
df = pd.DataFrame(rows).set_index('tag')
with pd.option_context('display.width', 200):
    print('decile proxy, strict, 2024-25:'); print(df.round(4).to_string())
print('sec', round(time.time() - t0, 1))
