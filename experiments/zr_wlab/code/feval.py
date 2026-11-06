"""Fast replica of M.gifp_eval.v1 for offline grids (runs in the studio container; reads only the evaluation tables).

Steps per 15-minute section (readme of gifp_eval.v1): align to the cpt_gifp_2026_instruments pool, 3-sigma winsorise,
z-score, regress on the 10 BARRA styles + industry dummies of cpt_gifp_2026_exposure and keep the residual; label =
return_rate minus the pool's equal-weight mean; IC = Spearman rank IC; decile long-short -> Sharpe (x sqrt(16*242)),
compounded NAV max drawdown; turnover = one-sided change of top / bottom decile between adjacent intraday sections.
Sections whose pool has any missing label are dropped (the official evaluator drops such whole sections).

usage (library):  ctx = load_ctx('2024-01-01', '2025-12-31'); evaluate(df, ctx) -> dict of five metrics
"""
import time

import numpy as np
import pandas as pd

STYLES = ['SIZE', 'BETA', 'MOMENTUM', 'RESVOL', 'SIZENL', 'BTOP', 'LIQUIDTY', 'EARNYILD', 'GROWTH', 'LEVERAGE']
ANN = np.sqrt(16 * 242)


def load_ctx(start, end, expo_lag_days=0):
    import dai
    qs, qe = str(start)[:10], str(end)[:10] + ' 23:59:59'
    pool = dai.query("SELECT date, instrument FROM cpt_gifp_2026_instruments", filters={'date': [qs, qe]}).df()
    ret = dai.query("SELECT date, instrument, return_rate FROM cpt_gifp_2026_return", filters={'date': [qs, qe]}).df()
    expo = dai.query("SELECT * FROM cpt_gifp_2026_exposure", filters={'date': [qs, qe]}).df()
    for d in (pool, ret, expo):
        d['instrument'] = d['instrument'].astype(str)
        d['date'] = pd.to_datetime(d['date'])
    inds = [c for c in expo.columns if c not in STYLES + ['date', 'instrument', 'industry_level1_code', 'float_market_cap', 'weights', 'ret']]
    expo['day'] = expo['date'].dt.normalize()
    if expo_lag_days:
        days = np.sort(expo['day'].unique())
        shift = {d: days[i + expo_lag_days] for i, d in enumerate(days) if i + expo_lag_days < len(days)}
        expo['day'] = expo['day'].map(shift)
        expo = expo.dropna(subset=['day'])
    P = pool.merge(ret, on=['date', 'instrument'], how='left')
    P['day'] = P['date'].dt.normalize()
    P = P.merge(expo[['day', 'instrument'] + STYLES + inds], on=['day', 'instrument'], how='left')
    P = P.sort_values(['date', 'instrument']).reset_index(drop=True)
    sec = P.groupby('date')['return_rate'].apply(lambda s: s.notna().all())
    ok = sec[sec].index
    P = P[P['date'].isin(ok)].reset_index(drop=True)
    P['exret'] = P['return_rate'] - P.groupby('date')['return_rate'].transform('mean')
    return dict(P=P, inds=inds, dropped=int((~sec).sum()))


def _rank(a):
    return pd.Series(a).rank().to_numpy()


def evaluate(df, ctx, start=None, end=None, return_series=False):
    P = ctx['P']
    if start is not None:
        P = P[(P['date'] >= pd.Timestamp(start)) & (P['date'] <= pd.Timestamp(end))]
    f = df[['date', 'instrument', 'factor']].copy()
    f['instrument'] = f['instrument'].astype(str)
    f['date'] = pd.to_datetime(f['date'])
    D = P.merge(f, on=['date', 'instrument'], how='left')
    D = D[D['date'].isin(f['date'].unique())]
    X_cols = STYLES + ctx['inds']
    ics, ls, tos = [], [], []
    prev_day, prev_top, prev_bot = None, None, None
    dates = []
    for dt, g in D.groupby('date', sort=True):
        g = g[np.isfinite(g['factor'].to_numpy(float))]
        if len(g) < 30:
            continue
        v = g['factor'].to_numpy(float)
        m, s = v.mean(), v.std(ddof=1)
        v = np.clip(v, m - 3 * s, m + 3 * s)
        s2 = v.std(ddof=1)
        v = (v - v.mean()) / (s2 if s2 > 0 else 1.0)
        X = g[X_cols].to_numpy(float)
        okx = np.isfinite(X).all(axis=1)
        X = np.column_stack([np.ones(len(g)), np.nan_to_num(X)])
        beta, *_ = np.linalg.lstsq(X[okx], v[okx], rcond=None)
        r = v - X @ beta
        y = g['exret'].to_numpy(float)
        ics.append(np.corrcoef(_rank(r), _rank(y))[0, 1])
        q = pd.qcut(pd.Series(r).rank(method='first'), 10, labels=False).to_numpy()
        top, bot = q == 9, q == 0
        ls.append(y[top].mean() - y[bot].mean())
        ins = g['instrument'].to_numpy()
        tset, bset = set(ins[top]), set(ins[bot])
        day = dt.normalize()
        if prev_day is not None and day == prev_day:
            tos.append(0.5 * ((1 - len(tset & prev_top) / max(len(tset), 1)) + (1 - len(bset & prev_bot) / max(len(bset), 1))))
        prev_day, prev_top, prev_bot = day, tset, bset
        dates.append(dt)
    ics, ls = np.asarray(ics), np.asarray(ls)
    nav = np.cumprod(1 + ls)
    mdd = float(np.max(1 - nav / np.maximum.accumulate(nav))) if len(nav) else np.nan
    out = dict(ic_mean=float(ics.mean()), ic_ir=float(ics.mean() / ics.std(ddof=1)), sharpe_ratio=float(ls.mean() / ls.std(ddof=1) * ANN),
               turnover=float(np.mean(tos)), max_drawdown=mdd, sections=len(ics))
    if return_series:
        out['series'] = pd.DataFrame({'date': dates, 'ic': ics, 'ls': ls})
    return out


if __name__ == '__main__':
    import sys
    t = time.time()
    ctx = load_ctx('2024-01-01', '2025-12-31')
    print('ctx rows', len(ctx['P']), 'dropped sections', ctx['dropped'], 'inds', len(ctx['inds']), round(time.time() - t), 's', flush=True)
    for path in sys.argv[1:]:
        t = time.time()
        d = pd.read_parquet(path, columns=['date', 'instrument', 'factor'])
        r = evaluate(d, ctx, '2024-01-01', '2025-12-30 23:59:59')
        print(path, {k: round(v, 5) if isinstance(v, float) else v for k, v in r.items()}, round(time.time() - t), 's', flush=True)
