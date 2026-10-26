"""Candidate feature factory on wide (time x stock) matrices. Every feature at row t only uses rows <= t."""
import numpy as np
import pandas as pd

NAN = np.nan


def clean(x):
    x = x.astype(np.float32)
    x[~np.isfinite(x)] = NAN
    return x


def roll(x, n, mp=None):
    """Trailing mean over n rows (NaN-aware) via cumulative sums."""
    mp = mp or max(2, n // 2)
    ok = np.isfinite(x)
    v = np.where(ok, x, 0.0).astype(np.float64)
    cs = np.cumsum(v, axis=0)
    cc = np.cumsum(ok, axis=0, dtype=np.int32)
    s = cs.copy()
    c = cc.copy()
    s[n:] -= cs[:-n]
    c[n:] -= cc[:-n]
    with np.errstate(all='ignore'):
        out = s / c
    out[c < mp] = NAN
    return out.astype(np.float32)


def rstd(x, n, mp=None):
    mp = mp or max(3, n // 2)
    m1 = roll(x, n, mp).astype(np.float64)
    m2 = roll(np.square(x.astype(np.float64)), n, mp).astype(np.float64)
    with np.errstate(all='ignore'):
        return clean(np.sqrt(np.maximum(m2 - m1 * m1, 0)))


def shift(x, k):
    out = np.full_like(x, NAN)
    out[k:] = x[:-k]
    return out


def tod_hist_mean(x, k=5):
    """Mean of the same slot over the previous k trading days (excludes today)."""
    sm = np.zeros(x.shape, np.float64)
    ct = np.zeros(x.shape, np.int16)
    for j in range(1, k + 1):
        sh = shift(x, 16 * j)
        ok = np.isfinite(sh)
        sm += np.where(ok, sh, 0.0)
        ct += ok
    with np.errstate(all='ignore'):
        out = sm / ct
    out[ct == 0] = NAN
    return clean(out)


def day_cummean(x):
    """Mean from today's first slot up to the current slot."""
    T, N = x.shape
    a = x.reshape(T // 16, 16, N)
    ok = np.isfinite(a)
    s = np.cumsum(np.where(ok, a, 0.0), axis=1)
    c = np.cumsum(ok, axis=1)
    with np.errstate(all='ignore'):
        r = s / c
    r[c == 0] = NAN
    return clean(r.reshape(T, N))


def day_cumsum(x):
    T, N = x.shape
    a = x.reshape(T // 16, 16, N)
    s = np.cumsum(np.where(np.isfinite(a), a, 0.0), axis=1)
    return clean(s.reshape(T, N))


def base_series(P):
    m = lambda c: P.mat(c, np.float64)
    B = {}
    for c in ['obi1', 'obi5', 'obi10', 'obi5_last', 'obi1_last', 'obi5_vw', 'onoi', 'onoi1', 'lnsz',
              'micro', 'tdir_a', 'tdir_avg', 'tick_a', 'spr', 'spr_last', 'spr_max', 'agap', 'bgap']:
        B[c] = clean(m(c))
    c, o, a, v, dn = m('c'), m('o'), m('a'), m('v'), m('dn')
    pc = m('pc')
    with np.errstate(all='ignore'):
        B['ret_slot'] = clean(np.log(c / o))
        cprev = shift(c, 1)
        B['ret_prev'] = clean(np.log(c / cprev))
        dayopen = np.repeat(o.reshape(-1, 16, o.shape[1])[:, 0:1, :], 16, axis=1).reshape(o.shape)
        B['ret_day'] = clean(np.log(c / dayopen))
        B['gap'] = clean(np.log(dayopen / pc))
        B['ret_1d'] = clean(np.log(c / shift(c, 16)))
        B['vwap_dev'] = clean(np.log(c / (a / v)))
        rv2 = m('rv2')
        B['rv'] = clean(np.sqrt(rv2))
        B['rskew'] = clean(m('r3') / rv2 ** 1.5)
        B['rkurt'] = clean(m('r4') / rv2 ** 2)
        B['rv_asym'] = clean((m('rv2u') - m('rv2d')) / rv2)
        B['amihud'] = clean(m('absr') / a)
        B['ln_a'] = clean(np.log(a))
        B['avg_size'] = clean(np.log(a / dn))
        B['depth_rel'] = clean(np.log((m('bamt5_last') + m('aamt5_last')) / a))
        B['depth_asym'] = clean(np.log(m('bamt5_last') / m('aamt5_last')))
        B['jump'] = clean(m('absr') / np.sqrt(rv2) / np.sqrt(15))
        B['hl_range'] = clean(np.log(m('hi') / m('lo')))
        B['close_pos'] = clean((c - m('lo')) / (m('hi') - m('lo')))
    if 'ofi' in P.S.columns:
        with np.errstate(all='ignore'):
            for k, col in (('ret_l1', 'c_m1'), ('ret_l3', 'c_m3'), ('ret_l5', 'c_m5'), ('ret_l10', 'c_m10')):
                B[k] = clean(np.log(c / m(col)))
            B['ret_f10'] = clean(np.log(m('c_m5') / o))
            B['dev_l5'] = clean(np.log(c / (m('a_l5') / m('v_l5'))))
            B['dev_f5'] = clean(np.log(c / (m('a_f5') / m('v_f5'))))
            B['share_l5'] = clean(m('v_l5') / v)
            B['ofi_n'] = clean(m('ofi') / m('dep1avg') / 14.0)
            B['d_obi'] = clean(m('obi5_last') - m('obi5_first'))
            B['d_dep'] = clean(np.log(m('bamt5_last') / m('bamt5_first')) - np.log(m('aamt5_last') / m('aamt5_first')))
            B['mid_ret'] = clean(np.log(m('mid_last') / m('mid_first')))
            B['abuy'] = clean((m('buy_a') - m('sell_a')) / a)
            B['buy_r'] = clean(m('buy_a') / a)
            B['sell_r'] = clean(m('sell_a') / a)
            B['lastpos'] = clean(m('lastpos'))
            B['avgpos'] = clean(m('avgpos'))
            B['max_size_rel'] = clean(np.log(m('max_size') / (a / dn)))
    if 'im50' in P.S.columns:
        with np.errstate(all='ignore'):
            for k in ('im20', 'im50', 'im100', 'im20_last', 'im50_last', 'im100_last', 'lim50_last', 'dep50_last',
                      'obi5_l5', 'obi1_l5', 'onoi_l5', 'micro_l5', 'im50_l5', 'spr_l5'):
                B[k] = clean(m(k))
            B['dep50_rel'] = clean(m('dep50_last') - np.log(a))
            B['ofi_l5n'] = clean(m('ofi_l5') / m('dep1avg') / 5.0)
            B['abuy_l5'] = clean((m('buy_l5') - m('sell_l5')) / m('a_l5'))
            B['dev_l2'] = clean(np.log(c / (m('a_l2') / m('v_l2'))))
    if 'cl0' in P.S.columns:
        with np.errstate(all='ignore'):
            cl = [m(f'cl{k}') for k in range(11)]
            for k in range(10):
                B[f'rm{k}'] = clean(np.log(cl[k] / cl[k + 1]))
            for k in range(5):
                B[f'ams{k}'] = clean(m(f'am{k}') / a)
                B[f'ob{k}'] = clean(m(f'ob{k}'))
            for k in range(3):
                B[f'bss{k}'] = clean(m(f'bs{k}') / a)
            B['obif_last'] = clean(m('obif_last'))
            B['obim_last'] = clean(m('obim_last'))
            B['obif'] = clean(m('obif'))
            B['rv_l5'] = clean(np.sqrt(m('rv2_l5')))
            B['n_act'] = clean(m('n_act'))
    # volume surprise vs same slot over the previous 5 days
    la = B['ln_a']
    B['a_surge'] = clean(la - tod_hist_mean(la, 5))
    ldn = clean(np.log(dn))
    B['dn_surge'] = clean(ldn - tod_hist_mean(ldn, 5))
    if 'cl0' in P.S.columns:
        with np.errstate(all='ignore'):
            for k in ('dev_l5', 'ret_l1', 'abuy', 'obi5_last', 'lastpos', 'ofi_n', 'ret_l5', 'onoi1'):
                if k in B:
                    B[k + '_p1'] = clean(shift(B[k], 1))
                    B[k + '_p2'] = clean(shift(B[k], 2))
            B['ret_2d'] = clean(np.log(c / shift(c, 32)))
            B['ret_5d'] = clean(np.log(c / shift(c, 80)))
            B['rv_5d'] = clean(np.sqrt(roll(m('rv2'), 80)))
            B['amt_5d'] = clean(roll(B['ln_a'], 80))
            B['hl_5d'] = clean(roll(B['hl_range'], 80))
            B['rv_rel'] = clean(np.log(B['rv'] / B['rv_5d']))
            # market state (equal-weight across the stocks present at that slot), broadcast to every stock
            def mk(x):
                mu = np.nanmean(x, axis=1, keepdims=True)
                return np.repeat(mu, x.shape[1], axis=1).astype(np.float32)
            for k in ('ret_day', 'ret_l5', 'ret_l1', 'ret_1d', 'a_surge', 'abuy'):
                if k in B:
                    B['mkt_' + k] = clean(mk(B[k]))
            B['mkt_disp_l5'] = clean(np.repeat(np.nanstd(B['ret_l5'], axis=1, keepdims=True), c.shape[1], axis=1))
            B['mkt_breadth'] = clean(np.repeat(np.nanmean((B['ret_day'] > 0).astype(np.float32) + 0 * B['ret_day'], axis=1, keepdims=True), c.shape[1], axis=1))
            B['ret_l5_rel'] = clean(B['ret_l5'] - B['mkt_ret_l5'])
            B['ret_day_rel'] = clean(B['ret_day'] - B['mkt_ret_day'])
            B['ret_1d_rel'] = clean(B['ret_1d'] - B['mkt_ret_1d'])
            B['dev_l5_x_rv'] = clean(B['dev_l5'] / (B['rv_5d'] + 1e-6))
    if 'auc_c' in P.S.columns:
        with np.errstate(all='ignore'):
            # opening call auction (known before the first slot of the day)
            ac = m('auc_c')
            B['auc_ret'] = clean(np.log(ac / m('auc_pc')))
            B['auc_rng'] = clean(np.log(m('auc_hi') / m('auc_lo')))
            B['auc_drift'] = clean(np.log(ac / m('auc_p20')))
            B['auc_obi'] = clean(m('auc_obi'))
            B['auc_spr'] = clean(m('auc_spr'))
            B['auc_vs_open'] = clean(np.log(dayopen / ac))
            B['ret_vs_auc'] = clean(np.log(c / ac))
            # previous trading day's last slot, broadcast over today's 16 slots
            def prev_last(x):
                A = x.reshape(-1, 16, x.shape[1])
                out = np.full_like(A, np.nan)
                out[1:] = A[:-1, 15:16, :]
                return out.reshape(x.shape)
            for k in ('dev_l5', 'ret_l1', 'abuy', 'obi5_last', 'lastpos', 'ofi_n', 'ret_slot', 'tdir_avg', 'close_pos'):
                if k in B:
                    B['pl_' + k] = clean(prev_last(B[k]))
            # day-cumulative state up to the current slot
            def day_cum(x, fn):
                A = x.reshape(-1, 16, x.shape[1]).astype(np.float64)
                ok = np.isfinite(A)
                return fn(A, ok).reshape(x.shape)
            cum_a = day_cum(a, lambda A, ok: np.cumsum(np.where(ok, A, 0.0), axis=1))
            cum_v = day_cum(v, lambda A, ok: np.cumsum(np.where(ok, A, 0.0), axis=1))
            hi_ = m('hi')
            lo_ = m('lo')
            cum_hi = day_cum(hi_, lambda A, ok: np.maximum.accumulate(np.where(ok, A, -np.inf), axis=1))
            cum_lo = day_cum(lo_, lambda A, ok: np.minimum.accumulate(np.where(ok, A, np.inf), axis=1))
            cum_hi[~np.isfinite(cum_hi)] = np.nan
            cum_lo[~np.isfinite(cum_lo)] = np.nan
            B['dc_vwap_dev'] = clean(np.log(c / (cum_a / cum_v)))
            B['dc_pos'] = clean((c - cum_lo) / (cum_hi - cum_lo))
            B['dc_rng'] = clean(np.log(cum_hi / cum_lo))
            net = day_cum(m('buy_a') - m('sell_a'), lambda A, ok: np.cumsum(np.where(ok, A, 0.0), axis=1))
            B['dc_abuy'] = clean(net / cum_a)
    return B


SUFFIXES = ['', '_m4', '_m16', '_m80', '_dcum', '_ab', '_ab16']


def variants(x):
    yield '', x
    yield '_m4', roll(x, 4)
    yield '_m16', roll(x, 16)
    yield '_m80', roll(x, 80)
    yield '_dcum', day_cummean(x)
    yield '_ab', clean(x - roll(x, 80))
    yield '_ab16', clean(roll(x, 16) - roll(x, 160, 80))


def expand_array(B, names=None):
    """Return (names, FE) where FE is a float32 array (C, T, N)."""
    keys = [k for k in B if names is None or k in names]
    T, N = next(iter(B.values())).shape
    FE = np.full((len(keys) * len(SUFFIXES), T, N), NAN, np.float32)
    out_names = []
    i = 0
    for k in keys:
        for suf, mat in variants(B[k]):
            FE[i] = mat
            out_names.append(k + suf)
            i += 1
    return out_names, FE
