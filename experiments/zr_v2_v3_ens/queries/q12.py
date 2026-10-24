import sys, importlib
sys.path.insert(0, '/home/aiuser/work/agent')
import fmlib; importlib.reload(fmlib)
F1 = np.load('/tmp/panel/F1_v2.npy')
Zc = P.neutralize(F1).astype(np.float32)
shifts = [0, 1, 2, 3, 4, 8, 16, 32, 48]
Zl = np.stack([np.nan_to_num(feat.shift(Zc, s)) if s else np.nan_to_num(Zc) for s in shifts])
Y = fmlib.target(P)
BETA = fmlib.fm_beta(P, Zl, Y, ridge=50.0)
trd = np.where(P.days.year <= 2023)[0]
m = np.nanmean(BETA[trd], axis=(0, 1))
t = m / (np.nanstd(BETA[trd].mean(1), axis=0) / np.sqrt(len(trd)))
print('mean beta on composite lags (train):')
for s, mm, tt in zip(shifts, m, t):
    print(f'  lag {s:3d} rows: beta={mm:+.4f}  t={tt:+.1f}')
W = np.nanmean(BETA[trd], axis=0)
Fz = fmlib.composite(P, Zl, W)
G = P.neutralize(Fz); ic = P.ic(G)
print('IC with temporal lags (slot-specific weights): tr=%.4f va=%.4f (2024 %.4f 2025 %.4f)' % (
    np.nanmean(ic[P.year <= 2023]), np.nanmean(ic[P.year >= 2024]), np.nanmean(ic[P.year == 2024]), np.nanmean(ic[P.year == 2025])))
G0 = P.neutralize(F1); ic0 = P.ic(G0)
print('baseline composite:                           tr=%.4f va=%.4f (2024 %.4f 2025 %.4f)' % (
    np.nanmean(ic0[P.year <= 2023]), np.nanmean(ic0[P.year >= 2024]), np.nanmean(ic0[P.year == 2024]), np.nanmean(ic0[P.year == 2025])))
ls, to = P.long_short(G, 0.2)
print('turnover with lags', round(float(np.nanmean(to)), 3))
