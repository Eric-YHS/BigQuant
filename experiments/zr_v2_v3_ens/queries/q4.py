import time, importlib, sys
sys.path.insert(0, '/home/aiuser/work/agent')
import fmlib; importlib.reload(fmlib)
t0 = time.time()
POOL = ['dev_l5', 'ret_l1', 'ret_l3', 'lastpos', 'close_pos', 'vwap_dev', 'ret_l10', 'dev_f5', 'mid_ret', 'ret_prev', 'ret_day', 'ret_1d',
        'sell_r', 'buy_r', 'abuy', 'ofi_n', 'tdir_avg', 'tick_a', 'obi5_last', 'obi1_last', 'onoi1', 'obi10', 'obi5', 'obi5_vw', 'micro',
        'd_obi', 'd_dep', 'rv_asym', 'rskew', 'rv', 'hl_range', 'jump', 'a_surge', 'dn_surge', 'share_l5', 'max_size_rel', 'spr', 'amihud', 'lnsz', 'depth_asym',
        'dev_l2', 'abuy_l5', 'ofi_l5n', 'onoi_l5', 'obi5_l5', 'im20_last', 'im50_last', 'lim50_last']
POOL = [k for k in POOL if k in B]
print('pool', len(POOL), flush=True)
Zs = fmlib.resid_stack(P, B, POOL)
np.save('/tmp/panel/Zs_v2.npy', Zs)
pd.Series(POOL).to_csv('/tmp/panel/pool_v2.csv', index=False)
Y = fmlib.target(P)
print('stack', round(time.time() - t0, 1), flush=True)
BETA = fmlib.fm_beta(P, Zs, Y, ridge=50.0)
np.save('/tmp/panel/BETA_v2.npy', BETA)
trd = np.where(P.days.year <= 2023)[0]
W_tr = np.nanmean(BETA[trd], axis=0)
F1 = fmlib.composite(P, Zs, W_tr)
res = P.evaluate(F1, neutral=True)
print('FM40+8 slot weights (train 2021-23):')
for k in ['all', 2021, 2022, 2023, 2024, 2025]:
    r = res[k]; print(f"  {k}: ic={r['ic']:+.4f} ir={r['ir']:+.3f} sr={r['sr']:+.2f} to={r['to']:.3f} mdd={r['mdd']:.3f}")
# smoothing for turnover
for a in (0.7, 0.5):
    Fs = fmlib.ema_rows(F1, a)
    r = P.evaluate(Fs, neutral=True, by_year=False)['all']
    print(f"  EMA a={a}: ic={r['ic']:+.4f} ir={r['ir']:+.3f} sr={r['sr']:+.2f} to={r['to']:.3f} mdd={r['mdd']:.3f}")
np.save('/tmp/panel/F1_v2.npy', F1)
print('sec', round(time.time() - t0, 1))
