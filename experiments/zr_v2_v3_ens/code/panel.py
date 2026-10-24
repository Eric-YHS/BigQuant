"""15-minute slot panel builder from the 1-minute order-book table (bar1m).

Each output row = (instrument, trading day, slot) with raw microstructure aggregates computed from the
1-minute bars whose end time lies in (slot-15min, slot].  Only data available at the slot time is used.
"""
import math
import time

import numpy as np
import pandas as pd

SLOTS = ['0945', '1000', '1015', '1030', '1045', '1100', '1115', '1130',
         '1315', '1330', '1345', '1400', '1415', '1430', '1445', '1500']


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


def load_slots(start, end, bar1m='cpt_gifp_2026_stock_bar1m', lookback_days=0):
    """Return slot-level raw panel for [start, end]; instrument mapped from instrument_id."""
    import dai
    qs = (pd.to_datetime(start) - pd.Timedelta(days=lookback_days)).strftime('%Y-%m-%d %H:%M:%S')
    qe = (pd.to_datetime(end) + pd.Timedelta(days=1)).strftime('%Y-%m-%d %H:%M:%S')
    sql = f"""
    SELECT s.*, i.instrument FROM ({slot_sql(bar1m)}) s
    LEFT JOIN all_instruments i USING (instrument_id)
    """
    df = dai.query(sql, filters={'date': [qs, qe]}).df()
    df['instrument'] = df['instrument'].astype(str)
    df['td'] = pd.to_datetime(df['td'])
    df['slot'] = pd.to_datetime(df['slot'])
    return df


if __name__ == '__main__':
    import sys
    t = time.time()
    s, e = sys.argv[1], sys.argv[2]
    d = load_slots(s, e)
    print(d.shape, 'sec', round(time.time() - t, 1))
    print(d.isna().mean().round(3).to_string())
    print(d.describe(percentiles=[.01, .5, .99]).T.iloc[:, [1, 2, 3, 4, 5, 6, 7]].to_string())
