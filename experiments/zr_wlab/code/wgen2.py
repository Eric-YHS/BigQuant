"""Dump the leak-free W046 building blocks (base kernel factor + six sealed tree heads) for the offline lab.

usage: python wgen2.py NOTEBOOK OUT_PREFIX START END   ->  OUT_PREFIX_comp.parquet (date, instrument, base, c_*)
Runs only the notebook's own functions (bar1m + instruments + exposure); output stays in the container.
"""
import json
import sys
import time

import pandas as pd

nb_path, prefix, start, end = sys.argv[1:5]
nb = json.load(open(nb_path, encoding='utf-8'))
ns = {'__name__': 'wlab'}
for c in nb['cells']:
    if c['cell_type'] == 'code':
        exec(compile(''.join(c['source']), nb_path, 'exec'), ns)
DS = {'bar1m': 'cpt_gifp_2026_stock_bar1m'}
t = time.time()
s, e = ns['_bounds'](start, end)
base = ns['_base_main'](DS, s.normalize(), e)[['date', 'instrument', 'factor']].rename(columns={'factor': 'base'})
comp = ns['tree_components_main'](DS, s.normalize(), e)
frame = base.merge(comp, on=['date', 'instrument'], how='left')
frame['instrument'] = frame['instrument'].astype(str)
frame = frame[(frame['date'] >= s) & (frame['date'] <= e)]
frame.to_parquet(prefix + '_comp.parquet')
print('COMP', frame.shape, list(frame.columns), 'sec', round(time.time() - t), flush=True)
