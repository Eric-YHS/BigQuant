import time, os
import numpy as np, pandas as pd, dai
pd.set_option('display.width', 250); pd.set_option('display.max_columns', 60)
print('cpu', os.cpu_count())
BAR = 'cpt_gifp_2026_stock_bar1m'
for y in range(2021, 2027):
    t = time.time()
    try:
        r = dai.query(f"SELECT CAST(date AS DATE) d, count(*) n, count(DISTINCT instrument_id) k FROM {BAR} GROUP BY d ORDER BY d",
                      filters={'date': [f'{y}-01-01', f'{y}-12-31 23:59:59']}).df()
        print(y, 'days', len(r), str(r.d.min())[:10] if len(r) else None, str(r.d.max())[:10] if len(r) else None,
              'rows/day med', r.n.median() if len(r) else None, 'stocks/day med', r.k.median() if len(r) else None, 'sec', round(time.time() - t, 1))
    except Exception as e:
        print(y, 'err', repr(e)[:300])

d1 = dai.query(f"SELECT * FROM {BAR} WHERE instrument = '600519.SH' AND date >= '2024-01-03 09:30:00' AND date <= '2024-01-03 09:36:00'",
               filters={'date': ['2024-01-03', '2024-01-04']}).df()
print(d1.dtypes.to_string())
print(d1[['date', 'instrument', 'instrument_id', 'adjust_factor', 'pre_close', 'open', 'high', 'low', 'close', 'deal_number', 'volume', 'amount',
          'bid_price1', 'ask_price1', 'bid_volume1', 'ask_volume1', 'bid_num_orders1', 'ask_num_orders1']].to_string())

e = dai.query("SELECT * FROM cpt_gifp_2026_exposure WHERE instrument = '600519.SH'", filters={'date': ['2024-01-03', '2024-01-10']}).df()
print(e.dtypes.to_string())
print(e.iloc[:3, :18].to_string())
i = dai.query("SELECT date, count(*) n FROM cpt_gifp_2026_instruments GROUP BY date ORDER BY date", filters={'date': ['2024-01-03', '2024-01-04 23:59:59']}).df()
print(i.to_string())
