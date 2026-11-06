"""Daily and strict slot-close panel from bar1m for slow-factor research (studio container only; output stays there).

rows/daily.parquet : instrument, td, o (first open), c_last (last close), c0945, c1430, hi, lo, amt, vol, adj
rows/slotc.parquet : instrument, slot (15-minute stamp), c (close of the last usable bar: 11:29 / 14:59 for the 11:30 / 15:00
                     slots), adj
"""
import time

import dai
import pandas as pd

BAR = 'cpt_gifp_2026_stock_bar1m'
t = time.time()
parts, sparts = [], []
for y, m in [(y, m) for y in (2023, 2024, 2025) for m in range(1, 13)]:
    if (y, m) < (2023, 9):
        continue
    s = pd.Timestamp(y, m, 1)
    e = (s + pd.offsets.MonthEnd(0)).strftime('%Y-%m-%d') + ' 23:59:59'
    q = f"""
    SELECT i.instrument, d.* FROM (
      SELECT instrument_id, CAST(date AS DATE) AS td,
        arg_min(open, date) FILTER (WHERE open > 0) AS o,
        arg_max(close, date) FILTER (WHERE close > 0) AS c_last,
        max(CASE WHEN strftime(date, '%H%M') = '0945' THEN NULLIF(close, 0) END) AS c0945,
        max(CASE WHEN strftime(date, '%H%M') = '1430' THEN NULLIF(close, 0) END) AS c1430,
        max(NULLIF(high, 0)) AS hi, min(NULLIF(low, 0)) AS lo, sum(amount) AS amt, sum(volume) AS vol,
        arg_max(adjust_factor, date) AS adj
      FROM {BAR}
      WHERE strftime(date, '%H%M') BETWEEN '0931' AND '1500'
      GROUP BY instrument_id, CAST(date AS DATE)) d
    LEFT JOIN all_instruments i USING (instrument_id)"""
    parts.append(dai.query(q, filters={'date': [s.strftime('%Y-%m-%d'), e]}).df())
    qs = f"""
    SELECT i.instrument, b.date, b.close AS c, b.adjust_factor AS adj FROM {BAR} b LEFT JOIN all_instruments i USING (instrument_id)
    WHERE strftime(b.date, '%H%M') IN ('0945','1000','1015','1030','1045','1100','1115','1129','1315','1330','1345','1400','1415','1430','1445','1459')"""
    sp = dai.query(qs, filters={'date': [s.strftime('%Y-%m-%d'), e]}).df()
    sparts.append(sp)
    print(y, m, len(parts[-1]), len(sp), round(time.time() - t), 's', flush=True)
D = pd.concat(parts, ignore_index=True)
D['instrument'] = D['instrument'].astype(str)
D['td'] = pd.to_datetime(D['td'])
D.drop(columns=['instrument_id']).to_parquet('/home/aiuser/work/agent/rows/daily.parquet')
S = pd.concat(sparts, ignore_index=True)
S['instrument'] = S['instrument'].astype(str)
S['date'] = pd.to_datetime(S['date'])
hm = S['date'].dt.strftime('%H%M')
S['slot'] = S['date'].where(~hm.isin(['1129', '1459']), S['date'] + pd.Timedelta(minutes=1))
S[['instrument', 'slot', 'c', 'adj']].to_parquet('/home/aiuser/work/agent/rows/slotc.parquet')
print('daily', D.shape, 'slotc', S.shape, round(time.time() - t), 's', flush=True)
