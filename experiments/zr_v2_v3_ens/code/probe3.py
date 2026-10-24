import dai, pandas as pd
pd.set_option('display.width', 250); pd.set_option('display.max_columns', 40)
BAR = 'cpt_gifp_2026_stock_bar1m'
q = f"""SELECT date, instrument, pre_close, open, high, low, close, volume, amount, deal_number,
  bid_price1, ask_price1, bid_volume1, ask_volume1, bid_price2, ask_price2, bid_volume2, ask_volume2
  FROM {BAR} WHERE instrument IN ('600519.SH','000001.SZ') AND date >= '2024-01-03 09:10:00' AND date <= '2024-01-03 09:33:00' ORDER BY instrument, date"""
d = dai.query(q, filters={'date': ['2024-01-03', '2024-01-04']}).df()
print(d.to_string(index=False))
q2 = f"""SELECT strftime(date,'%H%M') hm, count(*) n, avg(CASE WHEN volume>0 THEN 1.0 ELSE 0 END) frac_vol, avg(amount) avg_amt, avg(CASE WHEN close>0 THEN 1.0 ELSE 0 END) frac_close
  FROM {BAR} WHERE strftime(date,'%H%M') BETWEEN '0915' AND '0931' GROUP BY hm ORDER BY hm"""
print(dai.query(q2, filters={'date': ['2024-01-03', '2024-01-12']}).df().to_string(index=False))
