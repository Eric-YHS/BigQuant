import json, sys, time
import pandas as pd
nb = json.load(open(sys.argv[1], encoding='utf-8'))
ns = {'__name__': 'submission_module'}
exec(compile(''.join(nb['cells'][0]['source']), 'nb', 'exec'), ns)
t = time.time()
D = ns['main']({'bar1m': 'cpt_gifp_2026_stock_bar1m'}, '2024-01-01 00:00:00', '2025-12-31 23:59:59')
D.to_parquet(sys.argv[2])
print('components saved', D.shape, 'sec', round(time.time() - t), list(D.columns), flush=True)
