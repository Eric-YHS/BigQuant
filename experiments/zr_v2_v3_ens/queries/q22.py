import time, json
import lightgbm as lgb
t0 = time.time()
# ---------- (A) slow model: smoothed / day-level inputs ----------
SLOWBASE = ['dev_l5','ret_l1','ret_l3','lastpos','close_pos','vwap_dev','sell_r','buy_r','abuy','ofi_n','tick_a','obi5_last','obi1_last','onoi1','obi10',
            'obi5','obi5_vw','micro','d_obi','depth_asym','lnsz','obi1','obi5_l5','obif','obim_last','rv','hl_range','rskew','a_surge','dn_surge','spr','amihud','ret_prev']
STATE = ['ret_day','ret_1d','gap','ret_5d','ret_2d','hl_5d','rv_5d','amt_5d','mkt_ret_day','mkt_ret_1d','mkt_breadth']
slow_feats = {}
for k in SLOWBASE:
    if k in B:
        slow_feats[k + '_m4'] = feat.roll(B[k], 4)
        slow_feats[k + '_m8'] = feat.roll(B[k], 8)
        slow_feats[k + '_dc'] = feat.day_cummean(B[k])
for k in STATE:
    if k in B:
        slow_feats[k] = B[k]
slow_names = list(slow_feats)
Xs = np.empty((len(rt), len(slow_names) + 1), np.float32)
for i, k in enumerate(slow_names):
    Xs[:, i] = np.nan_to_num(P.zscore(slow_feats[k]))[rt, rn]
Xs[:, -1] = slot
log(f'q22 slow X {len(slow_names)} feats {time.time()-t0:.0f}s')
bs = lgb.train(base_params, lgb.Dataset(Xs[tr], y[tr], free_raw_data=False), num_boost_round=120)
slow_pred = to_mat(bs.predict(Xs[va]), va)
log(f'q22 slow gbdt trained {time.time()-t0:.0f}s')
rows = [metrics(np.where(np.isfinite(slow_pred), z(slow_pred), np.nan), 'slow_gbdt')]
Zs_ = np.where(np.isfinite(slow_pred), z(slow_pred), np.nan)
for w in (0.25, 0.5, 1.0, 2.0):
    rows.append(metrics(z(Z0 + w * np.nan_to_num(Zs_)), f'fast+{w}*slow'))
# combined with the simple slow book too
for w in (0.5, 1.0):
    rows.append(metrics(z(Z0 + w * np.nan_to_num(Zs_) + 0.25 * slowbook), f'fast+{w}*slow+.25book'))

# ---------- (B) denoised training target: average of neighbouring slots' labels ----------
def nb_mean(M):
    S3 = np.stack([feat.shift(M, 1), M, np.vstack([M[1:], np.full((1, M.shape[1]), np.nan, np.float32)])])
    with np.errstate(all='ignore'):
        return np.nanmean(S3, axis=0).astype(np.float32)
Yr_s = nb_mean(Yr)
y_s = Yr_s[rt, rn]
ok = np.isfinite(y_s)
trs = tr & ok
Xf = X_all[:, [names_all.index(k) for k in names_all] + [Kall]]
bf = lgb.train(base_params, lgb.Dataset(X_all[trs], y_s[trs], free_raw_data=False), num_boost_round=120)
smooth_t = to_mat(bf.predict(X_all[va]), va)
rows.append(metrics(np.where(np.isfinite(smooth_t), z(smooth_t), np.nan), 'fast_gbdt_smoothed_target'))
rows.append(metrics(np.where(np.isfinite(cands['S2_all_gbdt']), z(cands['S2_all_gbdt']), np.nan), 'fast_gbdt_plain_target'))
log(f'q22 smoothed target done {time.time()-t0:.0f}s')
df = pd.DataFrame(rows).set_index('tag')
with pd.option_context('display.width', 200):
    print(df.round(4).to_string())
np.save('/tmp/panel/slow_pred_val.npy', slow_pred)
print('sec', round(time.time() - t0, 1))
