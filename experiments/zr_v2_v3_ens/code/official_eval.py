"""Run a factor module's main() on a date window and score it with the official M.gifp_eval._latest.

usage: python official_eval.py MODULE START END [OUTTAG]
"""
import importlib
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, '/home/aiuser/work/agent')
from bigmodule import M

mod, start, end = sys.argv[1], sys.argv[2], sys.argv[3]
tag = sys.argv[4] if len(sys.argv) > 4 else mod
m = importlib.import_module(mod)

t0 = time.time()
df = m.main({'bar1m': 'cpt_gifp_2026_stock_bar1m'}, start, end)
t1 = time.time()
print(f'[{tag}] main() {t1 - t0:.1f}s rows={len(df)} cols={list(df.columns)} dates={df["date"].nunique()} '
      f'instr={df["instrument"].nunique()} dup={df.duplicated(["date", "instrument"]).sum()} '
      f'nonfinite={(~np.isfinite(df["factor"].astype(float))).sum()}', flush=True)
slots = sorted(df['date'].dt.strftime('%H:%M').unique())
print('slots', slots, flush=True)
df = df.copy()
df['instrument'] = df['instrument'].astype(str)
df['factor'] = df['factor'].astype('float64')
res = M.gifp_eval._latest(factor_data=df, show=False)
fa = res['factor_analyze']
print(f'[{tag}] OFFICIAL {start}~{end}: ' + ' '.join(f'{k}={v:.4f}' for k, v in fa.items()) + f' (eval {time.time() - t1:.0f}s)', flush=True)
