import time
import lightgbm as lgb
t0 = time.time()
def metrics_q(F, tag, q=0.1):
    G = P.neutralize(np.where(vrows[:, None], F, np.nan))
    ic = P.ic(G)[vrows]
    ls, to = P.long_short(G, q)
    ls, to = ls[vrows], to[vrows]
    ok = np.isfinite(ls)
    sr = ls[ok].mean() / ls[ok].std() * np.sqrt(16 * 252)
    eq = np.cumsum(np.nan_to_num(ls)); mdd = (np.maximum.accumulate(eq) - eq).max()
    r = dict(tag=tag, ic=np.nanmean(ic), ir=np.nanmean(ic) / np.nanstd(ic), sr=sr, to=np.nanmean(to[1:]), mdd=mdd, mean_ls=np.nanmean(ls) * 1e4)
    log(f"q23 {tag} ic={r['ic']:.4f} sr={sr:.1f} {time.time()-t0:.0f}s")
    return r
rows = [metrics_q(Z0, 'base_fast_blend')]
# ---- extreme-focused classifier: top vs bottom 12% of the residualised next-day return, per slot cross-section ----
yv = np.full((P.T, P.N), np.nan, np.float32); yv[rt, rn] = y
lo = np.nanpercentile(np.where(P.mask, yv, np.nan), 12, axis=1, keepdims=True)
hi = np.nanpercentile(np.where(P.mask, yv, np.nan), 88, axis=1, keepdims=True)
cls = np.where(yv >= hi, 1.0, np.where(yv <= lo, 0.0, np.nan))[rt, rn]
okc = np.isfinite(cls)
trc = tr & okc
pcls = dict(base_params, objective='binary')
bc = lgb.train(pcls, lgb.Dataset(X_all[trc], cls[trc], free_raw_data=False), num_boost_round=120)
pr = bc.predict(X_all[va], raw_score=True)
clf = to_mat(pr, va)
Zc = np.where(np.isfinite(clf), z(clf), np.nan)
log(f'q23 classifier trained {time.time()-t0:.0f}s')
rows.append(metrics_q(Zc, 'extreme_classifier'))
for w in (0.5, 1.0):
    rows.append(metrics_q(z(Z0 + w * np.nan_to_num(Zc)), f'fast+{w}*clf'))
# ---- extreme-weighted regression: samples weighted by 1+|y| ----
wts = (1.0 + np.abs(y)).astype(np.float32)
bw = lgb.train(base_params, lgb.Dataset(X_all[tr], y[tr], weight=wts[tr], free_raw_data=False), num_boost_round=120)
wr = to_mat(bw.predict(X_all[va]), va)
Zw = np.where(np.isfinite(wr), z(wr), np.nan)
rows.append(metrics_q(Zw, 'weighted_regression'))
rows.append(metrics_q(z(Z0 + np.nan_to_num(Zw)), 'fast+weighted'))
rows.append(metrics_q(z(Z0 + np.nan_to_num(Zw) + np.nan_to_num(Zc)), 'fast+weighted+clf'))
# reference points at the decile level
rows.append(metrics_q(z(Z0 + 0.25 * slowbook), 'fast+.25book'))
rows.append(metrics_q(z(Z0 + 0.5 * np.nan_to_num(Zs_) + 0.25 * slowbook), 'fast+.5slow+.25book'))
df = pd.DataFrame(rows).set_index('tag')
with pd.option_context('display.width', 200):
    print('decile long-short (q=0.1) proxy, strict, 2024-25:')
    print(df.round(4).to_string())
print('sec', round(time.time() - t0, 1))
