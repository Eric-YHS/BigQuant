import json, sys, time, resource
import numpy as np, pandas as pd
nb = json.load(open(sys.argv[1], encoding='utf-8'))
ns = {'__name__': 'submission_module'}
exec(compile(''.join(nb['cells'][0]['source']), 'nb', 'exec'), ns)
main = ns['main']
DS = {'bar1m': 'cpt_gifp_2026_stock_bar1m'}
A = main(DS, '2024-03-01 00:00:00', '2024-09-30 23:59:59')     # two chunks (03-01..08-31, 09-01..09-30)
B = main(DS, '2024-03-01 00:00:00', '2024-08-31 23:59:59')     # one chunk
C = main(DS, '2024-06-15 00:00:00', '2024-09-30 23:59:59')     # one chunk, later start
def cmp(x, y, name):
    m = x.merge(y, on=['date', 'instrument'], suffixes=('_x', '_y'))
    d = (m['factor_x'] - m['factor_y']).abs()
    print(f'{name}: overlap={len(m)}/{len(x)} max|diff|={d.max():.2e}', flush=True)
cmp(A[A['date'] <= pd.Timestamp('2024-08-31 23:59:59')], B, 'chunked vs single-chunk (<=08-31)')
cmp(A[A['date'] >= pd.Timestamp('2024-06-15')], C, 'chunked vs later-start (>=06-15)')
print('rows A', len(A), 'dups', int(A.duplicated(['date', 'instrument']).sum()))
t = time.time()
r = main(DS, '2024-01-01 00:00:00', '2025-12-31 23:59:59')
print(f'LONG 2024-01..2025-12 chunked: rows={len(r)} sec={time.time()-t:.0f} peakRSS={resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1048576:.1f}GB')
