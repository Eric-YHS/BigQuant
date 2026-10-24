"""Build the STRICT research panel (/tmp/panel/slots4.parquet). Needs /tmp/panel/slots.parquet (loose panel) for label-start prices."""
import os, sys, time
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from panel3 import load_slots4

OUT = '/tmp/panel'
BAR = 'cpt_gifp_2026_stock_bar1m'
t0 = time.time()
parts = []
for y in range(2021, 2026):
    for m in range(1, 13):
        s = pd.Timestamp(y, m, 1)
        e = (s + pd.offsets.MonthEnd(0)).replace(hour=23, minute=59, second=59)
        d = load_slots4(s.strftime('%Y-%m-%d'), e.strftime('%Y-%m-%d %H:%M:%S'), BAR)
        d = d[(d['td'] >= s.normalize()) & (d['td'] <= e.normalize())]
        parts.append(d)
    print(y, 'done', round(time.time() - t0, 1), flush=True)
S = pd.concat(parts, ignore_index=True)
keep64 = {'auc_c', 'auc_p20', 'auc_hi', 'auc_lo', 'auc_pc', 'a', 'c', 'c_slot', 'o', 'hi', 'lo', 'pc', 'adj_slot', 'c_m1', 'c_m3', 'c_m5', 'c_m10', 'a_l5', 'a_f5', 'buy_a', 'sell_a', 'mid_first', 'mid_last',
          'max_size', 'buy_l5', 'sell_l5', 'a_l2', 'v_l2'} | {f'cl{k}' for k in range(11)} | {f'am{k}' for k in range(5)} | {f'bs{k}' for k in range(3)}
for c in S.columns:
    if S[c].dtype == 'float64' and c not in keep64:
        S[c] = S[c].astype('float32')
# label-start prices come from the exact slot bar (the strict slots' bar is excluded from features only)
L = pd.read_parquet(f'{OUT}/slots.parquet', columns=['instrument', 'slot', 'c_slot', 'adj_slot'])
S = S.drop(columns=['c_slot', 'adj_slot']).merge(L, on=['instrument', 'slot'], how='left')
S = S.sort_values(['td', 'slot', 'instrument']).reset_index(drop=True)
S.to_parquet(f'{OUT}/slots4.parquet')
print('slots4', S.shape, 'sec', round(time.time() - t0, 1), flush=True)
print('c_slot null frac', float(S['c_slot'].isna().mean()))
