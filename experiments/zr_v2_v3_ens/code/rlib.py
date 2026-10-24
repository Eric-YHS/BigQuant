"""Research library: wide (time x stock) matrices, neutralisation, IC / long-short metrics.

Label is built ONLY from bar1m closes (c_slot * adj_slot); cpt_gifp_2026_return is never read.
"""
import time

import numpy as np
import pandas as pd

STYLES = ['SIZE', 'BETA', 'MOMENTUM', 'RESVOL', 'SIZENL', 'BTOP', 'LIQUIDTY', 'EARNYILD', 'GROWTH', 'LEVERAGE']


class Panel:
    def __init__(self, path='/tmp/panel', start=None, end=None, expo=True):
        S = pd.read_parquet(f'{path}/' + __import__('os').environ.get('SLOTS_FILE', 'slots.parquet'))
        if start is not None:
            S = S[S['slot'] >= pd.Timestamp(start)]
        if end is not None:
            S = S[S['slot'] <= pd.Timestamp(end)]
        S = S.reset_index(drop=True)
        self.S = S
        self.slots = np.sort(S['slot'].unique())
        self.inst = np.sort(S['instrument'].unique())
        self.T, self.N = len(self.slots), len(self.inst)
        assert self.T % 16 == 0, f'T={self.T} not multiple of 16'
        self.D = self.T // 16
        self.ti = np.searchsorted(self.slots, S['slot'].values)
        self.ci = np.searchsorted(self.inst, S['instrument'].values)
        self.mask = np.zeros((self.T, self.N), bool)
        self.mask[self.ti, self.ci] = True
        self.sdates = pd.DatetimeIndex(self.slots)
        self.days = pd.DatetimeIndex(self.sdates[::16].normalize())
        assert (self.sdates.normalize()[::16] == self.sdates.normalize()[15::16]).all()
        self.year = np.repeat(self.days.year.values, 16)
        self._cache = {}
        self.X = None
        if expo:
            self.load_expo(path)

    def mat(self, col, dtype=np.float32):
        key = (col, dtype)
        if key not in self._cache:
            a = np.full((self.T, self.N), np.nan, dtype)
            a[self.ti, self.ci] = self.S[col].values.astype(dtype)
            self._cache[key] = a
        return self._cache[key]

    # ---------- label (from bar1m only) ----------
    def label(self):
        if 'R' not in self._cache:
            c = self.mat('c_slot', np.float64)
            adj = self.mat('adj_slot', np.float64)
            p = c * adj
            R = np.full_like(p, np.nan)
            R[:-16] = p[16:] / p[:-16] - 1.0
            R[~np.isfinite(R)] = np.nan
            self._cache['R'] = R.astype(np.float32)
        return self._cache['R']

    # ---------- exposures ----------
    def load_expo(self, path):
        E = pd.read_parquet(f'{path}/expo.parquet')
        E = E[E['instrument'].isin(self.inst)]
        di = self.days.get_indexer(pd.DatetimeIndex(E['date']).normalize())
        keep = di >= 0
        E, di = E[keep], di[keep]
        ci = np.searchsorted(self.inst, E['instrument'].values)
        inds = sorted(E['industry_level1_code'].unique())
        K = len(STYLES) + len(inds)
        X = np.zeros((self.D, self.N, K), np.float32)
        X[di, ci, :len(STYLES)] = E[STYLES].fillna(0.0).values.astype(np.float32)
        ii = np.searchsorted(inds, E['industry_level1_code'].values)
        X[di, ci, len(STYLES) + ii] = 1.0
        # information timing: use the previous trading day's exposures
        Xl = np.zeros_like(X)
        Xl[1:] = X[:-1]
        Xl[0] = X[0]
        self.X = Xl

    # ---------- cross-sectional helpers ----------
    @staticmethod
    def zscore(F, clip=3.0):
        F = F.astype(np.float64)
        m = np.nanmean(F, axis=1, keepdims=True)
        s = np.nanstd(F, axis=1, keepdims=True)
        Z = (F - m) / np.where(s > 0, s, np.nan)
        if clip:
            Z = np.clip(Z, -clip, clip)
            m = np.nanmean(Z, axis=1, keepdims=True)
            s = np.nanstd(Z, axis=1, keepdims=True)
            Z = (Z - m) / np.where(s > 0, s, np.nan)
        return Z

    def neutralize(self, F, ridge=1e-6):
        """Residual of z-scored F on lagged BARRA style + industry exposures, per time slice."""
        Z = self.zscore(F)
        out = np.full_like(Z, np.nan)
        K = self.X.shape[2]
        eye = np.eye(K) * ridge
        for d in range(self.D):
            r0, r1 = 16 * d, 16 * d + 16
            cols = np.where(self.mask[r0:r1].any(0))[0]
            if len(cols) < 30:
                continue
            Xd = self.X[d][cols].astype(np.float64)
            A = Z[r0:r1][:, cols]
            ok = np.isfinite(A)
            A0 = np.where(ok, A, 0.0)
            beta = np.linalg.solve(Xd.T @ Xd + eye, Xd.T @ A0.T)
            res = A0.T - Xd @ beta
            res = np.where(ok.T, res, np.nan).T
            blk = out[r0:r1]
            blk[:, cols] = res
        return out


    def batch_ic(self, FE, ridge=1e-6, clip=3.0):
        """Per-slot Pearson IC for a stack of candidate factors FE (C,T,N), after (a) cross-sectional z-score,
        (b) residualisation on lagged BARRA style+industry, and also without (b).  Returns (IC_neu, IC_raw), each (T,C)."""
        C = FE.shape[0]
        R = self.label()
        K = self.X.shape[2]
        eye = np.eye(K) * ridge
        ICn = np.full((self.T, C), np.nan, np.float32)
        ICr = np.full((self.T, C), np.nan, np.float32)

        def corr(res, ok, Rd):
            Rm = np.where(np.isfinite(Rd), Rd, 0.0)[None]
            cnt = ok.sum(2)
            with np.errstate(all='ignore'):
                mf = (res * ok).sum(2) / cnt
                mr = (Rm * ok).sum(2) / cnt
                fd = (res - mf[..., None]) * ok
                rd = (Rm - mr[..., None]) * ok
                ic = (fd * rd).sum(2) / np.sqrt((fd ** 2).sum(2) * (rd ** 2).sum(2))
            ic[cnt < 50] = np.nan
            return ic  # (C,16)

        for d in range(self.D):
            r0, r1 = 16 * d, 16 * d + 16
            cols = np.where(self.mask[r0:r1].any(0))[0]
            n = len(cols)
            if n < 30:
                continue
            Xd = self.X[d][cols].astype(np.float64)
            H = Xd @ np.linalg.solve(Xd.T @ Xd + eye, Xd.T)
            Z = FE[:, r0:r1][:, :, cols].astype(np.float64)
            ok = np.isfinite(Z)
            for _ in range(2):
                Z0 = np.where(ok, Z, 0.0)
                cnt = ok.sum(2, keepdims=True)
                with np.errstate(all='ignore'):
                    m = Z0.sum(2, keepdims=True) / cnt
                    sd = np.sqrt((((Z0 - m) * ok) ** 2).sum(2, keepdims=True) / cnt)
                    Z = (Z - m) / np.where(sd > 0, sd, np.nan)
                Z = np.clip(Z, -clip, clip)
                ok = np.isfinite(Z)
            Z0 = np.where(ok, Z, 0.0)
            res = Z0 - (Z0.reshape(-1, n) @ H).reshape(Z0.shape)
            Rd = R[r0:r1][:, cols]
            okr = ok & np.isfinite(Rd)[None]
            ICn[r0:r1] = corr(res, okr, Rd).T
            ICr[r0:r1] = corr(Z0, okr, Rd).T
        return ICn, ICr


    def hat_matrices(self, ridge=1e-6):
        """Per-day projection (hat) matrices onto lagged BARRA style+industry exposures; computed once and cached."""
        if getattr(self, '_H', None) is None:
            K = self.X.shape[2]
            eye = np.eye(K) * ridge
            self._cols, self._H = [], []
            for d in range(self.D):
                cols = np.where(self.mask[16 * d:16 * d + 16].any(0))[0]
                Xd = self.X[d][cols].astype(np.float64)
                H = Xd @ np.linalg.solve(Xd.T @ Xd + eye, Xd.T)
                self._cols.append(cols)
                self._H.append(H.astype(np.float32))
        return self._cols, self._H

    def resid_many(self, FE, clip=3.0, progress=None):
        """Z-score (clipped, twice) then residualise a stack FE (K,T,N) on BARRA style+industry in one pass.
        Equivalent to calling neutralize() on every feature, but the projection is computed once per day."""
        cols_l, H_l = self.hat_matrices()
        out = np.full(FE.shape, np.nan, np.float32)
        for d in range(self.D):
            r0, r1 = 16 * d, 16 * d + 16
            cols = cols_l[d]
            n = len(cols)
            if n < 30:
                continue
            Z = np.asarray(FE[:, r0:r1][:, :, cols], dtype=np.float32).astype(np.float64)
            ok = np.isfinite(Z)
            for _ in range(2):
                Z0 = np.where(ok, Z, 0.0)
                cnt = ok.sum(2, keepdims=True)
                with np.errstate(all='ignore'):
                    m = Z0.sum(2, keepdims=True) / cnt
                    sd = np.sqrt((((Z0 - m) * ok) ** 2).sum(2, keepdims=True) / cnt)
                    Z = (Z - m) / np.where(sd > 0, sd, np.nan)
                Z = np.clip(Z, -clip, clip)
                ok = np.isfinite(Z)
            Z0 = np.where(ok, Z, 0.0).astype(np.float32)
            res = Z0 - (Z0.reshape(-1, n) @ H_l[d]).reshape(Z0.shape)
            res = np.where(ok, res, np.nan).astype(np.float32)
            blk = out[:, r0:r1]
            blk[:, :, cols] = res
            if progress and d % 200 == 0:
                progress(f'resid_many day {d}/{self.D}')
        return out

    # ---------- metrics ----------
    @staticmethod
    def rank_rows(A):
        return pd.DataFrame(A).rank(axis=1).values

    def ic(self, F, kind='pearson', min_n=50):
        """Per-slot cross-sectional IC of F vs next-day same-slot return."""
        R = self.label()
        ok = np.isfinite(F) & np.isfinite(R)
        if kind == 'spearman':
            F = np.where(ok, F, np.nan)
            Rr = np.where(ok, R, np.nan)
            F = self.rank_rows(F)
            Rr = self.rank_rows(Rr)
        else:
            Rr = R
        n = ok.sum(1)
        Fm = np.where(ok, F, 0.0).astype(np.float64)
        Rm = np.where(ok, Rr, 0.0).astype(np.float64)
        with np.errstate(invalid='ignore', divide='ignore'):
            mf = Fm.sum(1) / n
            mr = Rm.sum(1) / n
            fd = np.where(ok, Fm - mf[:, None], 0.0)
            rd = np.where(ok, Rm - mr[:, None], 0.0)
            ic = (fd * rd).sum(1) / np.sqrt((fd ** 2).sum(1) * (rd ** 2).sum(1))
        ic[n < min_n] = np.nan
        return ic

    def long_short(self, F, q=0.2):
        """Equal-weight top-q minus bottom-q return per slot, plus long-leg turnover."""
        R = self.label()
        ok = np.isfinite(F) & np.isfinite(R)
        Fr = self.rank_rows(np.where(np.isfinite(F), F, np.nan))
        n = np.isfinite(F).sum(1)
        pct = Fr / n[:, None]
        top = (pct > 1 - q) & ok
        bot = (pct <= q) & ok
        with np.errstate(invalid='ignore', divide='ignore'):
            rl = np.where(top, R, 0.0).sum(1) / top.sum(1)
            rs = np.where(bot, R, 0.0).sum(1) / bot.sum(1)
        # turnover of long-short membership between consecutive slots
        topf = (pct > 1 - q) & np.isfinite(F)
        botf = (pct <= q) & np.isfinite(F)
        to = np.full(self.T, np.nan)
        prev_t, cur_t = topf[:-1], topf[1:]
        prev_b, cur_b = botf[:-1], botf[1:]
        inter_t = (prev_t & cur_t).sum(1)
        inter_b = (prev_b & cur_b).sum(1)
        to[1:] = 1.0 - 0.5 * (inter_t / np.maximum(cur_t.sum(1), 1) + inter_b / np.maximum(cur_b.sum(1), 1))
        return rl - rs, to

    def evaluate(self, F, neutral=True, kind='pearson', q=0.2, by_year=True):
        """Return dict of IC mean / IR / L-S sharpe / turnover / MDD (overall and per year)."""
        G = self.neutralize(F) if neutral else self.zscore(F)
        ic = self.ic(G, kind)
        ls, to = self.long_short(G, q)
        out = {'all': self._summ(ic, ls, to)}
        if by_year:
            for y in np.unique(self.year):
                m = self.year == y
                out[int(y)] = self._summ(ic[m], ls[m], to[m])
        return out

    @staticmethod
    def _summ(ic, ls, to):
        ok = np.isfinite(ic)
        mu, sd = np.nanmean(ic), np.nanstd(ic)
        l = ls[np.isfinite(ls)]
        sh = l.mean() / l.std() * np.sqrt(16 * 252) if len(l) > 2 and l.std() > 0 else np.nan
        eq = np.cumsum(np.nan_to_num(ls))
        dd = (np.maximum.accumulate(eq) - eq).max() if len(eq) else np.nan
        return {'ic': mu, 'ir': mu / sd if sd > 0 else np.nan, 'sr': sh, 'to': np.nanmean(to), 'mdd': dd, 'n': int(ok.sum())}


def fmt(res, keys=('all',)):
    rows = []
    for k in keys:
        r = res[k]
        rows.append(f"{k}: ic={r['ic']:+.4f} ir={r['ir']:+.3f} sr={r['sr']:+.2f} to={r['to']:.3f} mdd={r['mdd']:.3f}")
    return ' | '.join(rows)
