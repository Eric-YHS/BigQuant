"""Strict-causal 15-minute slot SQL (v3).

Differences from panel.slot_sql:
  * the 11:30 and 15:00 source bars are NOT used for the 11:30 / 15:00 slots (they accept snapshots up to one
    minute after the stamp); those two slots are built from bars ending at 11:29 / 14:59.
  * every "relative to the end of the window" offset is relative to labt = the last usable bar of the slot.
  * extra columns: last-10-minute closes (cl0..cl10), last-5-minute amounts (am0..am4), last-5-minute book imbalance
    (ob0..ob4), last-3-minute net aggressor amount (bs0..bs2), far / mid level book imbalance, last-5-minute variance.
The label-start columns c_slot / adj_slot are still taken from the exact slot bar (NULL for the two strict slots; the
research panel patches them from the loose panel, they are never used by the factor itself).
"""
import pandas as pd

import panel as _p


def _sv_rng(side, lo, hi):
    return "(" + " + ".join(f"COALESCE({side}_volume{k},0)" for k in range(lo, hi + 1)) + ")"


def slot_sql3(bar1m):
    q = _p.slot_sql(bar1m)

    old_where = "WHERE (strftime(date,'%H%M') BETWEEN '0931' AND '1130') OR (strftime(date,'%H%M') BETWEEN '1301' AND '1500')"
    new_where = ("WHERE ((strftime(date,'%H%M') BETWEEN '0931' AND '1130') OR (strftime(date,'%H%M') BETWEEN '1301' AND '1500'))"
                 " AND strftime(date,'%H%M') NOT IN ('1130','1500')")
    assert old_where in q
    q = q.replace(old_where, new_where)

    # offsets relative to the last usable bar (labt) instead of the nominal slot time
    q = q.replace("slot - INTERVAL", "labt - INTERVAL")

    bucket = "time_bucket(INTERVAL '15 minutes', date - INTERVAL '1 microsecond')"
    labt = (f"CASE WHEN strftime({bucket} + INTERVAL '15 minutes','%H%M') IN ('1130','1500') "
            f"THEN {bucket} + INTERVAL '14 minutes' ELSE {bucket} + INTERVAL '15 minutes' END AS labt")
    anchor = "adjust_factor AS adj, pre_close AS pc,"
    assert anchor in q
    q = q.replace(anchor, labt + ",\n    " + anchor)

    anchor = "    {bn1} AS bn1"  # placeholder, not used
    a1 = "    bid_price1, ask_price1, bid_price5, ask_price5,"
    assert a1 in q
    q = q.replace(a1, f"    {_sv_rng('bid', 6, 10)} AS bvf, {_sv_rng('ask', 6, 10)} AS avf, "
                      f"{_sv_rng('bid', 2, 5)} AS bvm, {_sv_rng('ask', 2, 5)} AS avm,\n" + a1)

    a2 = "(bn1-an1)/NULLIF(bn1+an1,0) AS onoi1,"
    assert a2 in q
    q = q.replace(a2, a2 + "\n    (bvf-avf)/NULLIF(bvf+avf,0) AS obif, (bvm-avm)/NULLIF(bvm+avm,0) AS obim,")

    a3 = "CASE WHEN mid>0 AND spr>0 AND c>0 THEN (c-mid)/(mid*spr*1e-4/2) END AS cpos,"
    assert a3 in q
    q = q.replace(a3, a3 + "\n    CASE WHEN c>0 AND ap1_prev>0 AND c>=ap1_prev THEN a ELSE 0 END AS ba,"
                           "\n    CASE WHEN c>0 AND bp1_prev>0 AND c<=bp1_prev THEN a ELSE 0 END AS sa,")

    extra = []
    for k in range(0, 11):
        extra.append(f"max(CASE WHEN date = labt - INTERVAL '{k} minutes' THEN c END) AS cl{k}")
    for k in range(0, 5):
        extra.append(f"max(CASE WHEN date = labt - INTERVAL '{k} minutes' THEN a END) AS am{k}")
        extra.append(f"max(CASE WHEN date = labt - INTERVAL '{k} minutes' THEN obi5 END) AS ob{k}")
    for k in range(0, 3):
        extra.append(f"max(CASE WHEN date = labt - INTERVAL '{k} minutes' THEN ba - sa END) AS bs{k}")
    extra += [
        "arg_max(obif, date) FILTER (WHERE obif IS NOT NULL) AS obif_last",
        "arg_max(obim, date) FILTER (WHERE obim IS NOT NULL) AS obim_last",
        "avg(obif) AS obif",
        "sum(r1*r1) FILTER (WHERE date > labt - INTERVAL '5 minutes') AS rv2_l5",
        "count(*) FILTER (WHERE a > 0) AS n_act",
    ]
    a4 = "  avg(CASE WHEN ask_price1<=0 OR ask_price1 IS NULL THEN 1.0 ELSE 0.0 END) AS lu,"
    assert a4 in q
    q = q.replace(a4, "  " + ",\n  ".join(extra) + ",\n" + a4)

    q = q.replace("  instrument_id, td, slot,\n  arg_min(o, date)", "  instrument_id, td, slot, labt,\n  arg_min(o, date)")
    assert "GROUP BY instrument_id, td, slot\n" in q
    q = q.replace("GROUP BY instrument_id, td, slot\n", "GROUP BY instrument_id, td, slot, labt\n")
    return q


def slot_sql4(bar1m):
    """slot_sql3 + opening call-auction columns (09:16-09:25 bars, known before the first slot of the day)."""
    q = slot_sql3(bar1m)
    # turn the final aggregate into a CTE and join the per-day auction summary
    marker = chr(10) + 'SELECT' + chr(10) + '  instrument_id, td, slot, labt,'
    head, tail = q.split(marker, 1)
    final = marker + tail
    auc = f"""
,
auc AS (
  SELECT instrument_id, CAST(date AS DATE) AS td,
    arg_max(NULLIF(close,0), date) AS auc_c,
    max(CASE WHEN strftime(date,'%H%M') = '0920' THEN NULLIF(close,0) END) AS auc_p20,
    max(NULLIF(close,0)) AS auc_hi, min(NULLIF(close,0)) AS auc_lo,
    arg_max(pre_close, date) AS auc_pc,
    arg_max((COALESCE(bid_volume1,0) - COALESCE(ask_volume1,0)) / NULLIF(COALESCE(bid_volume1,0) + COALESCE(ask_volume1,0), 0), date) AS auc_obi,
    arg_max(CASE WHEN bid_price1>0 AND ask_price1>0 THEN (ask_price1-bid_price1)/((ask_price1+bid_price1)/2)*1e4 END, date) AS auc_spr,
    arg_max(COALESCE(bid_volume1,0)+COALESCE(ask_volume1,0), date) AS auc_dep
  FROM {bar1m}
  WHERE strftime(date,'%H%M') BETWEEN '0916' AND '0925'
  GROUP BY instrument_id, CAST(date AS DATE)
),
g AS ({final.strip()})
SELECT g.*, a.auc_c, a.auc_p20, a.auc_hi, a.auc_lo, a.auc_pc, a.auc_obi, a.auc_spr, a.auc_dep
FROM g LEFT JOIN auc a USING (instrument_id, td)
"""
    return head + auc


def load_slots4(start, end, bar1m='cpt_gifp_2026_stock_bar1m'):
    import dai
    qs = pd.to_datetime(start).strftime('%Y-%m-%d %H:%M:%S')
    qe = (pd.to_datetime(end) + pd.Timedelta(days=1)).strftime('%Y-%m-%d %H:%M:%S')
    sql = f"SELECT s.*, i.instrument FROM ({slot_sql4(bar1m)}) s LEFT JOIN all_instruments i USING (instrument_id)"
    df = dai.query(sql, filters={'date': [qs, qe]}).df()
    df['instrument'] = df['instrument'].astype(str)
    df['td'] = pd.to_datetime(df['td'])
    df['slot'] = pd.to_datetime(df['slot'])
    return df


def load_slots3(start, end, bar1m='cpt_gifp_2026_stock_bar1m', lookback_days=0):
    import dai
    qs = (pd.to_datetime(start) - pd.Timedelta(days=lookback_days)).strftime('%Y-%m-%d %H:%M:%S')
    qe = (pd.to_datetime(end) + pd.Timedelta(days=1)).strftime('%Y-%m-%d %H:%M:%S')
    sql = f"SELECT s.*, i.instrument FROM ({slot_sql3(bar1m)}) s LEFT JOIN all_instruments i USING (instrument_id)"
    df = dai.query(sql, filters={'date': [qs, qe]}).df()
    df['instrument'] = df['instrument'].astype(str)
    df['td'] = pd.to_datetime(df['td'])
    df['slot'] = pd.to_datetime(df['slot'])
    return df


if __name__ == '__main__':
    import sys
    import time
    t = time.time()
    d = (load_slots4 if (len(sys.argv) > 3 and sys.argv[3] == 'v4') else load_slots3)(sys.argv[1], sys.argv[2])
    print(d.shape, 'sec', round(time.time() - t, 1))
    s = d[d['slot'].dt.strftime('%H%M').isin(['1130', '1500'])]
    n = d[~d['slot'].dt.strftime('%H%M').isin(['1130', '1500'])]
    print('nbar strict slots', s['nbar'].median(), ' normal', n['nbar'].median(), ' c_slot null strict', s['c_slot'].isna().mean().round(3), ' normal', n['c_slot'].isna().mean().round(3))
    print(d[['cl0', 'cl1', 'cl10', 'am0', 'ob0', 'bs0', 'obif_last', 'obim_last', 'rv2_l5']].isna().mean().round(3).to_string())
    if 'auc_c' in d.columns:
        print(d[['auc_c', 'auc_p20', 'auc_hi', 'auc_lo', 'auc_pc', 'auc_obi', 'auc_spr', 'auc_dep']].isna().mean().round(3).to_string())
        print(d[['auc_c', 'auc_p20', 'auc_obi']].describe().round(4).to_string())
