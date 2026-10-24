import time, sys, importlib
sys.path.insert(0, '/home/aiuser/work/agent')
import fmlib; importlib.reload(fmlib)
t0 = time.time()
ALL = [k for k in B.keys() if np.isfinite(B[k][P.mask]).mean() > 0.9]
log(f'all bases {len(B)} usable {len(ALL)}')
Zs = fmlib.resid_stack(P, B, ALL)
log(f'stack done {time.time()-t0:.0f}s')
Y = fmlib.target(P)
trd = np.where(P.days.year <= 2023)[0]
def oos(F):
    G = P.neutralize(F)
    ic = P.ic(G)
    return np.nanmean(ic[P.year <= 2023]), np.nanmean(ic[P.year >= 2024]), np.nanmean(ic[P.year == 2024]), np.nanmean(ic[P.year == 2025]), np.nanmean(ic) / np.nanstd(ic)
for ridge in (20.0, 100.0, 400.0):
    BETA = fmlib.fm_beta(P, Zs, Y, ridge=ridge, log=log)
    W = np.nanmean(BETA[trd], axis=0)
    Wm = W.mean(0, keepdims=True)
    for lam in (1.0, 0.5):
        F = fmlib.composite(P, Zs, lam * W + (1 - lam) * Wm)
        tr, va, v24, v25, ir = oos(F)
        print(f'ridge={ridge:5.0f} lam={lam}: tr={tr:.4f} va={va:.4f} (2024 {v24:.4f}, 2025 {v25:.4f}) ir_all={ir:.3f}  [{round(time.time()-t0)}s]')
        log(f'ridge {ridge} lam {lam} va={va:.4f}')
        if ridge == 100.0 and lam == 1.0:
            np.save('/tmp/panel/BETA_all_v3.npy', BETA)
pd.Series(ALL).to_csv('/tmp/panel/pool_v3.csv', index=False)
np.save('/tmp/panel/Zs_v3.npy', Zs)
