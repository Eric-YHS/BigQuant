import time
t0 = time.time()
POOL = ['dev_l5', 'ret_l1', 'ret_l3', 'lastpos', 'close_pos', 'vwap_dev', 'ret_l10', 'dev_f5', 'mid_ret', 'ret_prev', 'ret_day', 'ret_1d',
        'sell_r', 'buy_r', 'abuy', 'ofi_n', 'tdir_avg', 'tick_a', 'obi5_last', 'obi1_last', 'onoi1', 'obi10', 'obi5', 'obi5_vw', 'micro',
        'd_obi', 'd_dep', 'rv_asym', 'rskew', 'rv', 'hl_range', 'jump', 'a_surge', 'dn_surge', 'share_l5', 'max_size_rel', 'spr', 'amihud', 'lnsz', 'depth_asym']
POOL = [k for k in POOL if k in B]
print('pool', len(POOL))

def resid_stack(names):
    out = np.zeros((len(names), P.T, P.N), np.float32)
    for i, k in enumerate(names):
        out[i] = P.neutralize(B[k]).astype(np.float32)   # z-scored, clipped, residualised on lagged BARRA style+industry
    return out

def tgt():
    R = P.label().astype(np.float64)
    return np.clip(P.zscore(R, clip=3.0), -3, 3).astype(np.float32)

def fm_beta(Zs, Y, ridge=50.0):
    """Per day & slot cross-sectional ridge regression of Y on stacked features Zs (K,T,N). Returns BETA (D,16,K)."""
    K = Zs.shape[0]
    BETA = np.full((P.D, 16, K), np.nan, np.float32)
    for d in range(P.D):
        r0, r1 = 16 * d, 16 * d + 16
        cols = np.where(P.mask[r0:r1].any(0))[0]
        Z = np.nan_to_num(Zs[:, r0:r1][:, :, cols].astype(np.float64)).transpose(1, 2, 0)   # (16,n,K)
        y = Y[r0:r1][:, cols].astype(np.float64)                                          # (16,n)
        ok = np.isfinite(y)
        y0 = np.where(ok, y, 0.0)
        Z = Z * ok[..., None]
        A = np.einsum('snk,snj->skj', Z, Z) + ridge * np.eye(K)[None]
        b = np.einsum('snk,sn->sk', Z, y0)
        BETA[d] = np.linalg.solve(A, b[..., None])[..., 0]
    return BETA

def composite(Zs, W):
    """W: (16,K) slot-specific weights -> (T,N) factor."""
    Wt = np.tile(W, (P.D, 1))                         # (T,K)
    F = np.zeros((P.T, P.N), np.float32)
    for k in range(Zs.shape[0]):
        F += Wt[:, k:k + 1] * np.nan_to_num(Zs[k])
    return F

Zs = resid_stack(POOL)
Y = tgt()
print('stack done', round(time.time() - t0, 1), flush=True)
BETA = fm_beta(Zs, Y, ridge=50.0)
trd = np.where(P.days.year <= 2023)[0]
W_tr = np.nanmean(BETA[trd], axis=0)                                      # (16,K) train-period mean
t_stat = np.nanmean(BETA[trd], axis=0) / (np.nanstd(BETA[trd], axis=0) / np.sqrt(len(trd)))
print('train mean |t| by feature (avg over slots):')
tt = pd.Series(np.abs(t_stat).mean(0), index=POOL).sort_values(ascending=False)
print(tt.round(2).head(25).to_string())
F1 = composite(Zs, W_tr)
W_all = np.nanmean(BETA, axis=0)
F2 = composite(Zs, W_all)
Wm = np.tile(np.nanmean(W_tr, axis=0), (16, 1))     # slot-independent weights
F3 = composite(Zs, Wm)
df, ICn = evalset({'FM_slot_train': F1, 'FM_slot_all(insample)': F2, 'FM_const_train': F3}, sort=False)
show(df, 5)
np.save('/tmp/panel/W_tr_v1.npy', W_tr)
pd.Series(POOL).to_csv('/tmp/panel/pool_v1.csv', index=False)
print('sec', round(time.time() - t0, 1))
