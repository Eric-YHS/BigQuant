import time
t0 = time.time()
F1 = np.load('/tmp/panel/F1_v2.npy')
def mask_window(F, a, b):
    m = (P.sdates >= pd.Timestamp(a)) & (P.sdates <= pd.Timestamp(b))
    return np.where(m[:, None], F, np.nan)
Fm = mask_window(F1, '2024-03-01', '2024-03-29 23:59:59')
for q in (0.2, 0.1):
    r = P.evaluate(Fm, neutral=True, by_year=False, q=q)['all']
    print(f'proxy Mar-2024 q={q}: ic={r["ic"]:+.4f} ir={r["ir"]:+.3f} sr={r["sr"]:+.2f} to={r["to"]:.3f} mdd={r["mdd"]:.3f}   [official: ic=0.0435 ir=0.730 sr=21.95 to=0.832 mdd=0.062]')

def ema_day(F, a):
    """EMA within each trading day (state reset at the first slot)."""
    A = F.reshape(P.D, 16, P.N)
    out = np.full_like(A, np.nan)
    out[:, 0] = A[:, 0]
    for s in range(1, 16):
        prev, cur = out[:, s - 1], A[:, s]
        out[:, s] = np.where(np.isfinite(prev) & np.isfinite(cur), a * cur + (1 - a) * prev, np.where(np.isfinite(cur), cur, prev))
    return out.reshape(P.T, P.N)

def row(name, F):
    res = P.evaluate(F, neutral=True, by_year=True, q=0.2)
    a = res['all']
    ics = ' '.join(f'{res[y]["ic"]:.4f}' for y in (2021, 2022, 2023, 2024, 2025))
    print(f'{name:14s} ic={a["ic"]:.4f} ir={a["ir"]:.3f} sr={a["sr"]:.1f} to={a["to"]:.3f} mdd={a["mdd"]:.3f} | by-year ic {ics} | mdd24={res[2024]["mdd"]:.3f}', flush=True)

row('raw', F1)
for a in (0.8, 0.7, 0.6, 0.5, 0.4):
    row(f'ema_x{a}', fmlib.ema_rows(F1, a))
for a in (0.6, 0.5, 0.4):
    row(f'ema_day{a}', ema_day(F1, a))
print('sec', round(time.time() - t0, 1))
