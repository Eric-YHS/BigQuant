"""Build the research panels in /tmp/panel (local container disk, outside the 1G work quota).

  slots.parquet : 15-min slot raw aggregates 2021-2025 (from bar1m)
  expo.parquet  : daily BARRA style + industry exposures (style columns only, never 'ret')
"""
import os
import sys
import time

import numpy as np
import pandas as pd
import dai

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from panel import load_slots

OUT = '/tmp/panel'
os.makedirs(OUT, exist_ok=True)
BAR = 'cpt_gifp_2026_stock_bar1m'

t0 = time.time()
parts = []
for y in range(2021, 2026):
    for m in range(1, 13):
        s = pd.Timestamp(y, m, 1)
        e = (s + pd.offsets.MonthEnd(0)).replace(hour=23, minute=59, second=59)
        d = load_slots(s.strftime('%Y-%m-%d'), e.strftime('%Y-%m-%d %H:%M:%S'), BAR)
        d = d[(d['td'] >= s.normalize()) & (d['td'] <= e.normalize())]
        parts.append(d)
    print(y, 'done', round(time.time() - t0, 1), flush=True)
S = pd.concat(parts, ignore_index=True)
for c in S.columns:
    if S[c].dtype == 'float64' and c not in ('a', 'c', 'c_slot', 'o', 'hi', 'lo', 'pc', 'adj_slot', 'c_m1', 'c_m3', 'c_m5', 'c_m10', 'a_l5', 'a_f5', 'buy_a', 'sell_a', 'mid_first', 'mid_last', 'max_size', 'buy_l5', 'sell_l5', 'a_l2', 'v_l2'):
        S[c] = S[c].astype('float32')
S = S.sort_values(['td', 'slot', 'instrument']).reset_index(drop=True)
S.to_parquet(f'{OUT}/slots.parquet')
print('slots', S.shape, 'days', S['td'].nunique(), 'instr', S['instrument'].nunique(), 'sec', round(time.time() - t0, 1), flush=True)
print(S.groupby(S['td'].dt.year).size().to_string())

styles = ['SIZE', 'BETA', 'MOMENTUM', 'RESVOL', 'SIZENL', 'BTOP', 'LIQUIDTY', 'EARNYILD', 'GROWTH', 'LEVERAGE']
cols = ['date', 'instrument'] + styles + ['industry_level1_code', 'float_market_cap']
ex = []
for y in range(2021, 2026):
    x = dai.query('SELECT ' + ', '.join(cols) + ' FROM cpt_gifp_2026_exposure', filters={'date': [f'{y}-01-01', f'{y}-12-31 23:59:59']}).df()
    ex.append(x)
E = pd.concat(ex, ignore_index=True)
E['instrument'] = E['instrument'].astype(str)
E['industry_level1_code'] = E['industry_level1_code'].astype(str)
E.to_parquet(f'{OUT}/expo.parquet')
print('expo', E.shape, E['date'].min(), E['date'].max(), 'sec', round(time.time() - t0, 1))
print(E.isna().mean().round(3).to_string())
