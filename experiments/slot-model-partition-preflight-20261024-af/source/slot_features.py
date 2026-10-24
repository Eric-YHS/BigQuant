"""Feature primitives adapted from zr_slotfm_v1, commit f72e6b9."""
import math
import numpy as np
import pandas as pd

def _sv(side, n, w=None, price=None):
    terms = []
    for k in range(1, n + 1):
        t = f"COALESCE({side}_volume{k},0)"
        if price:
            t = f"COALESCE({side}_price{k},0)*" + t
        wk = 1.0 if w is None else math.exp(-w * (k - 1))
        terms.append(f"{wk:.6f}*{t}")
    return "(" + " + ".join(terms) + ")"

def _no(side, n):
    return "(" + " + ".join(f"COALESCE({side}_num_orders{k},0)" for k in range(1, n + 1)) + ")"

def _dist_depth(side, k_bps):
    """Yuan depth (price*volume) within k bps of mid over 10 levels."""
    terms = []
    for j in range(1, 11):
        if side == 'bid':
            cond = f"bid_price{j} > 0 AND bid_price{j} >= mid*(1-{k_bps}/10000.0)"
            terms.append(f"CASE WHEN {cond} THEN bid_price{j}*COALESCE(bid_volume{j},0) ELSE 0 END")
        else:
            cond = f"ask_price{j} > 0 AND ask_price{j} <= mid*(1+{k_bps}/10000.0)"
            terms.append(f"CASE WHEN {cond} THEN ask_price{j}*COALESCE(ask_volume{j},0) ELSE 0 END")
    return "(" + " + ".join(terms) + ")"

def slot_sql(bar1m):
    return f"""
WITH base AS (
  SELECT
    instrument_id, date, CAST(date AS DATE) AS td,
    time_bucket(INTERVAL '15 minutes', date - INTERVAL '1 microsecond') + INTERVAL '15 minutes' AS slot,
    adjust_factor AS adj, pre_close AS pc,
    NULLIF(open,0) AS o, NULLIF(high,0) AS h, NULLIF(low,0) AS l, NULLIF(close,0) AS c,
    volume AS v, amount AS a, deal_number AS dn,
    CASE WHEN bid_price1>0 AND ask_price1>0 AND ask_price1>=bid_price1 THEN (bid_price1+ask_price1)/2 END AS mid,
    CASE WHEN bid_price1>0 AND ask_price1>0 AND ask_price1>=bid_price1
         THEN (ask_price1-bid_price1)/((ask_price1+bid_price1)/2)*1e4 END AS spr,
    COALESCE(bid_volume1,0) AS bv1, COALESCE(ask_volume1,0) AS av1,
    {_sv('bid',5,0.3)} AS wb5, {_sv('ask',5,0.3)} AS wa5,
    {_sv('bid',10)} AS bv10, {_sv('ask',10)} AS av10,
    {_sv('bid',5)} AS bvs5, {_sv('ask',5)} AS avs5,
    {_sv('bid',5,None,'bid_price')} AS bamt5, {_sv('ask',5,None,'ask_price')} AS aamt5,
    {_no('bid',5)} AS bn5, {_no('ask',5)} AS an5,
    {_no('bid',1)} AS bn1, {_no('ask',1)} AS an1,
    bid_price1, ask_price1, bid_price5, ask_price5,
    {_dist_depth('bid',20)} AS bd20, {_dist_depth('ask',20)} AS ad20,
    {_dist_depth('bid',50)} AS bd50, {_dist_depth('ask',50)} AS ad50,
    {_dist_depth('bid',100)} AS bd100, {_dist_depth('ask',100)} AS ad100
  FROM {bar1m}
  WHERE (strftime(date,'%H%M') BETWEEN '0931' AND '1130') OR (strftime(date,'%H%M') BETWEEN '1301' AND '1500')
),
b2 AS (
  SELECT *,
    lag(c) OVER w AS c_prev, lag(mid) OVER w AS mid_prev, lag(spr) OVER w AS spr_prev,
    lag(bid_price1) OVER w AS bp1_prev, lag(ask_price1) OVER w AS ap1_prev, lag(bv1) OVER w AS bv1_prev, lag(av1) OVER w AS av1_prev,
    (bv1-av1)/NULLIF(bv1+av1,0) AS obi1,
    (wb5-wa5)/NULLIF(wb5+wa5,0) AS obi5,
    (bv10-av10)/NULLIF(bv10+av10,0) AS obi10,
    (bn5-an5)/NULLIF(bn5+an5,0) AS onoi,
    (bn1-an1)/NULLIF(bn1+an1,0) AS onoi1,
    ln((bvs5/NULLIF(bn5,0))/NULLIF(avs5/NULLIF(an5,0),0)) AS lnsz,
    CASE WHEN mid>0 THEN ((ask_price1*bv1+bid_price1*av1)/NULLIF(bv1+av1,0))/mid-1 END AS micro,
    CASE WHEN mid>0 AND ask_price5>0 THEN (ask_price5-ask_price1)/mid END AS agap,
    CASE WHEN mid>0 AND bid_price5>0 THEN (bid_price1-bid_price5)/mid END AS bgap
  FROM base
  WINDOW w AS (PARTITION BY instrument_id, td ORDER BY date)
),
b3 AS (
  SELECT *,
    CASE WHEN c>0 AND c_prev>0 AND strftime(date,'%H%M')<>'1301' THEN ln(c/c_prev) END AS r1,
    CASE WHEN v>0 AND mid_prev>0 AND spr_prev>0
         THEN greatest(-1, least(1, ((a/v)-mid_prev)/(mid_prev*spr_prev*1e-4/2))) END AS tdir,
    CASE WHEN bp1_prev>0 AND ap1_prev>0 AND bid_price1>0 AND ask_price1>0 THEN
         (CASE WHEN bid_price1>=bp1_prev THEN bv1 ELSE 0 END) - (CASE WHEN bid_price1<=bp1_prev THEN bv1_prev ELSE 0 END)
       - (CASE WHEN ask_price1<=ap1_prev THEN av1 ELSE 0 END) + (CASE WHEN ask_price1>=ap1_prev THEN av1_prev ELSE 0 END) END AS ofi_e,
    CASE WHEN mid>0 AND spr>0 AND c>0 THEN (c-mid)/(mid*spr*1e-4/2) END AS cpos,
    (bd20-ad20)/NULLIF(bd20+ad20,0) AS im20, (bd50-ad50)/NULLIF(bd50+ad50,0) AS im50, (bd100-ad100)/NULLIF(bd100+ad100,0) AS im100
  FROM b2
)
SELECT
  instrument_id, td, slot,
  arg_min(o, date) FILTER (WHERE o IS NOT NULL) AS o,
  arg_max(c, date) FILTER (WHERE c IS NOT NULL) AS c,
  max(CASE WHEN date = slot THEN c END) AS c_slot,
  max(CASE WHEN date = slot THEN adj END) AS adj_slot,
  max(h) AS hi, min(l) AS lo, max(pc) AS pc,
  sum(v) AS v, sum(a) AS a, sum(dn) AS dn,
  count(*) AS nbar, count(*) FILTER (WHERE v>0) AS nvol,
  sum(r1*r1) AS rv2,
  sum(r1*r1) FILTER (WHERE r1>0) AS rv2u,
  sum(r1*r1) FILTER (WHERE r1<0) AS rv2d,
  sum(r1*r1*r1) AS r3, sum(r1*r1*r1*r1) AS r4,
  sum(abs(r1)) AS absr, sum(r1) AS rsum, count(r1) AS nr,
  avg(obi1) AS obi1, avg(obi5) AS obi5, avg(obi10) AS obi10,
  arg_max(obi5, date) FILTER (WHERE obi5 IS NOT NULL) AS obi5_last,
  arg_max(obi1, date) FILTER (WHERE obi1 IS NOT NULL) AS obi1_last,
  sum(obi5*v) FILTER (WHERE obi5 IS NOT NULL)/NULLIF(sum(v) FILTER (WHERE obi5 IS NOT NULL),0) AS obi5_vw,
  avg(onoi) AS onoi, avg(onoi1) AS onoi1, avg(lnsz) AS lnsz,
  avg(spr) AS spr, arg_max(spr, date) FILTER (WHERE spr IS NOT NULL) AS spr_last, max(spr) AS spr_max,
  avg(micro) AS micro, avg(agap) AS agap, avg(bgap) AS bgap,
  arg_max(bamt5, date) AS bamt5_last, arg_max(aamt5, date) AS aamt5_last,
  sum(tdir*a) FILTER (WHERE tdir IS NOT NULL)/NULLIF(sum(a) FILTER (WHERE tdir IS NOT NULL),0) AS tdir_a,
  avg(tdir) AS tdir_avg,
  sum(sign(c-c_prev)*a) FILTER (WHERE c>0 AND c_prev>0)/NULLIF(sum(a) FILTER (WHERE c>0 AND c_prev>0),0) AS tick_a,
  sum(ofi_e) AS ofi, avg(bv1+av1) AS dep1avg,
  avg(im20) AS im20, avg(im50) AS im50, avg(im100) AS im100,
  arg_max(im20, date) FILTER (WHERE im20 IS NOT NULL) AS im20_last,
  arg_max(im50, date) FILTER (WHERE im50 IS NOT NULL) AS im50_last,
  arg_max(im100, date) FILTER (WHERE im100 IS NOT NULL) AS im100_last,
  arg_max(ln((bd50+1)/(ad50+1)), date) AS lim50_last,
  arg_max(ln(bd50+ad50+1), date) AS dep50_last,
  avg(obi5) FILTER (WHERE date > slot - INTERVAL '5 minutes') AS obi5_l5,
  avg(obi1) FILTER (WHERE date > slot - INTERVAL '5 minutes') AS obi1_l5,
  avg(onoi) FILTER (WHERE date > slot - INTERVAL '5 minutes') AS onoi_l5,
  avg(micro) FILTER (WHERE date > slot - INTERVAL '5 minutes') AS micro_l5,
  avg(im50) FILTER (WHERE date > slot - INTERVAL '5 minutes') AS im50_l5,
  avg(spr) FILTER (WHERE date > slot - INTERVAL '5 minutes') AS spr_l5,
  sum(ofi_e) FILTER (WHERE date > slot - INTERVAL '5 minutes') AS ofi_l5,
  sum(a) FILTER (WHERE date > slot - INTERVAL '5 minutes' AND c>0 AND ap1_prev>0 AND c>=ap1_prev) AS buy_l5,
  sum(a) FILTER (WHERE date > slot - INTERVAL '5 minutes' AND c>0 AND bp1_prev>0 AND c<=bp1_prev) AS sell_l5,
  sum(a) FILTER (WHERE date > slot - INTERVAL '2 minutes') AS a_l2,
  sum(v) FILTER (WHERE date > slot - INTERVAL '2 minutes') AS v_l2,
  max(CASE WHEN date = slot - INTERVAL '1 minute' THEN c END) AS c_m1,
  max(CASE WHEN date = slot - INTERVAL '3 minutes' THEN c END) AS c_m3,
  max(CASE WHEN date = slot - INTERVAL '5 minutes' THEN c END) AS c_m5,
  max(CASE WHEN date = slot - INTERVAL '10 minutes' THEN c END) AS c_m10,
  sum(a) FILTER (WHERE date > slot - INTERVAL '5 minutes') AS a_l5,
  sum(v) FILTER (WHERE date > slot - INTERVAL '5 minutes') AS v_l5,
  sum(dn) FILTER (WHERE date > slot - INTERVAL '5 minutes') AS dn_l5,
  sum(a) FILTER (WHERE date <= slot - INTERVAL '10 minutes') AS a_f5,
  sum(v) FILTER (WHERE date <= slot - INTERVAL '10 minutes') AS v_f5,
  arg_min(obi5, date) FILTER (WHERE obi5 IS NOT NULL) AS obi5_first,
  arg_min(bamt5, date) AS bamt5_first, arg_min(aamt5, date) AS aamt5_first,
  arg_min(mid, date) FILTER (WHERE mid IS NOT NULL) AS mid_first,
  arg_max(mid, date) FILTER (WHERE mid IS NOT NULL) AS mid_last,
  sum(a) FILTER (WHERE c>0 AND ap1_prev>0 AND c>=ap1_prev) AS buy_a,
  sum(a) FILTER (WHERE c>0 AND bp1_prev>0 AND c<=bp1_prev) AS sell_a,
  arg_max(cpos, date) FILTER (WHERE cpos IS NOT NULL) AS lastpos,
  avg(cpos) AS avgpos,
  max(a/NULLIF(dn,0)) AS max_size,
  avg(CASE WHEN ask_price1<=0 OR ask_price1 IS NULL THEN 1.0 ELSE 0.0 END) AS lu,
  avg(CASE WHEN bid_price1<=0 OR bid_price1 IS NULL THEN 1.0 ELSE 0.0 END) AS ld
FROM b3
GROUP BY instrument_id, td, slot
"""

def clean(x):
    x = x.astype(np.float32)
    x[~np.isfinite(x)] = np.nan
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
    out[c < mp] = np.nan
    return out.astype(np.float32)

def shift(x, k):
    out = np.full_like(x, np.nan)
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
    out[ct == 0] = np.nan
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
    r[c == 0] = np.nan
    return clean(r.reshape(T, N))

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
