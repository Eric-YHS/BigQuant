"""Fama-MacBeth style composite helpers (slot-specific ridge weights)."""
import numpy as np


def resid_stack(P, mats, names, chunk=16):
    """Residualised z-scored features (K,T,N); batched, projection matrices cached on P."""
    out = np.zeros((len(names), P.T, P.N), np.float32)
    for i in range(0, len(names), chunk):
        blk = np.stack([np.asarray(mats[k], np.float32) for k in names[i:i + chunk]])
        out[i:i + len(blk)] = P.resid_many(blk)
    return out


def target(P):
    R = P.label().astype(np.float64)
    return np.clip(P.zscore(R, clip=3.0), -3, 3).astype(np.float32)


def fm_beta(P, Zs, Y, ridge=50.0, log=None):
    """Per day & slot cross-sectional ridge regression of Y on Zs (K,T,N). Returns (D,16,K). Batched BLAS."""
    K = Zs.shape[0]
    BETA = np.full((P.D, 16, K), np.nan, np.float32)
    eye = np.eye(K)[None]
    for d in range(P.D):
        r0, r1 = 16 * d, 16 * d + 16
        cols = np.where(P.mask[r0:r1].any(0))[0]
        Z = np.nan_to_num(np.asarray(Zs[:, r0:r1][:, :, cols], dtype=np.float32)).transpose(1, 2, 0)   # (16,n,K)
        y = Y[r0:r1][:, cols]
        ok = np.isfinite(y)
        Z = Z * ok[..., None]
        yy = np.where(ok, y, 0.0).astype(np.float32)[..., None]
        Zt = np.ascontiguousarray(Z.transpose(0, 2, 1))
        A = (Zt @ Z).astype(np.float64) + ridge * eye
        b = (Zt @ yy).astype(np.float64)
        BETA[d] = np.linalg.solve(A, b)[..., 0]
        if log and d % 300 == 0:
            log(f'fm_beta day {d}/{P.D}')
    return BETA


def composite(P, Zs, W):
    """W (16,K) slot-specific weights -> (T,N) factor."""
    Wt = np.tile(W, (P.D, 1))
    F = np.zeros((P.T, P.N), np.float32)
    for k in range(Zs.shape[0]):
        F += Wt[:, k:k + 1] * np.nan_to_num(Zs[k])
    F[~P.mask] = np.nan
    return F


def ema_rows(F, alpha):
    """Causal exponential smoothing along time within a stock (NaN-aware)."""
    out = np.full_like(F, np.nan)
    prev = np.full(F.shape[1], np.nan, np.float32)
    for t in range(F.shape[0]):
        cur = F[t]
        ok = np.isfinite(cur)
        has = np.isfinite(prev)
        new = np.where(has, alpha * cur + (1 - alpha) * prev, cur)
        new = np.where(ok, new, np.where(has, prev, np.nan))
        out[t] = new
        prev = new
    return out
