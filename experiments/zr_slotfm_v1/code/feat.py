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
    # volume surprise vs same slot over the previous 5 days
    la = B['ln_a']
    B['a_surge'] = clean(la - tod_hist_mean(la, 5))
    ldn = clean(np.log(dn))
    B['dn_surge'] = clean(ldn - tod_hist_mean(ldn, 5))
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
