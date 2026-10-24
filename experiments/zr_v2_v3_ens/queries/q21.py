import time
t0 = time.time()
Fb = cands['S2_blend']          # strict blend (val rows only, NaN before 2024)
vrows = P.year >= 2024
def metrics(F, tag):
    G = P.neutralize(np.where(vrows[:, None], F, np.nan))
    ic = P.ic(G)[vrows]
    ls, to = P.long_short(G, 0.2)
    ls, to = ls[vrows], to[vrows]
    ok = np.isfinite(ls)
    sr = ls[ok].mean() / ls[ok].std() * np.sqrt(16 * 252)
    eq = np.cumsum(np.nan_to_num(ls)); mdd = (np.maximum.accumulate(eq) - eq).max()
    r = dict(tag=tag, ic=np.nanmean(ic), ir=np.nanmean(ic) / np.nanstd(ic), sr=sr, to=np.nanmean(to[1:]), mdd=mdd)
    log(f"q21 {tag} ic={r['ic']:.4f} to={r['to']:.3f} {time.time()-t0:.0f}s")
    return r
def z(M): return np.nan_to_num(P.zscore(np.where(np.isfinite(M), M, np.nan))).astype(np.float32)
Z0 = np.where(np.isfinite(Fb), z(Fb), np.nan)

def ema_x(F, a):      # cross-day causal EMA
    return fmlib.ema_rows(F, a)
def ema_day(F, a):    # within-day EMA (reset at 09:45)
    A = F.reshape(P.D, 16, P.N); out = np.full_like(A, np.nan); out[:, 0] = A[:, 0]
    for s in range(1, 16):
        prev, cur = out[:, s - 1], A[:, s]
        out[:, s] = np.where(np.isfinite(prev) & np.isfinite(cur), a * cur + (1 - a) * prev, np.where(np.isfinite(cur), cur, prev))
    return out.reshape(P.T, P.N)
def hysteresis(F, theta):   # keep previous value unless the new value moved by more than theta (in z units)
    out = np.full_like(F, np.nan); prev = np.full(F.shape[1], np.nan, np.float32)
    for t in range(F.shape[0]):
        cur = F[t]; ok = np.isfinite(cur); has = np.isfinite(prev)
        new = np.where(has & (np.abs(cur - prev) < theta), prev, cur)
        new = np.where(ok, new, prev)
        out[t] = new; prev = new
    return out

rows = [metrics(Z0, 'raw')]
for a in (0.8, 0.6):
    rows.append(metrics(ema_x(Z0, a), f'ema_x{a}'))
for a in (0.7, 0.5):
    rows.append(metrics(ema_day(Z0, a), f'ema_day{a}'))
for th in (0.3, 0.6, 1.0):
    rows.append(metrics(hysteresis(Z0, th), f'hyst{th}'))
# volatility-aware: shrink the signal of volatile stocks so the long/short legs are not dominated by them
rv5 = B['rv_5d']
for g in (0.5, 1.0):
    rows.append(metrics(z(Z0 / np.power(np.where(np.isfinite(rv5), rv5, np.nan) / np.nanmedian(rv5), g)), f'volnorm{g}'))
# slow book component (B004-like): -rolling 3-slot mean of 5-level book imbalance
slowbook = z(-feat.roll(B['obi5'], 3))
for w in (0.25, 0.5):
    rows.append(metrics(z(Z0 + w * slowbook), f'+slowbook{w}'))
# slow persistence: add a 5-day EMA of the factor
slowself = z(fmlib.ema_rows(Z0, 0.03))
for w in (0.5, 1.0):
    rows.append(metrics(z(Z0 + w * slowself), f'+slowself{w}'))
df = pd.DataFrame(rows).set_index('tag')
with pd.option_context('display.width', 200):
    print('strict S2_blend, 2024-25, proxy metrics (q=0.2):')
    print(df.round(4).to_string())
print('sec', round(time.time() - t0, 1))
