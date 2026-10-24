"""Run team/own notebooks over 2024-2025 and store their outputs (each takes a few minutes)."""
import json, sys, time
import pandas as pd
DS = {'bar1m': 'cpt_gifp_2026_stock_bar1m'}
for nbp, out in zip(sys.argv[1::2], sys.argv[2::2]):
    nb = json.load(open(nbp, encoding='utf-8'))
    src = ''.join(''.join(c['source']) for c in nb['cells'] if c['cell_type'] == 'code')
    ns = {'__name__': 'submission_module'}
    exec(compile(src, nbp, 'exec'), ns)
    t = time.time()
    D = ns['main'](DS, '2024-01-01 00:00:00', '2025-12-30 23:59:59')
    D = D[['date', 'instrument', 'factor']].copy()
    D['instrument'] = D['instrument'].astype(str)
    D.to_parquet(out)
    print(nbp.split('/')[-1], 'rows', len(D), 'dates', D['date'].nunique(), 'sec', round(time.time() - t), flush=True)
