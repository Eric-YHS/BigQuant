import json, sys
import pandas as pd
def run(p):
    nb = json.load(open(p, encoding='utf-8')); ns = {'__name__': 'x'}
    for c in nb['cells']:
        if c['cell_type'] == 'code':
            exec(compile(''.join(c['source']), p, 'exec'), ns)
    d = ns['main']({'bar1m': 'cpt_gifp_2026_stock_bar1m'}, sys.argv[3], sys.argv[4]); d['instrument'] = d['instrument'].astype(str); return d
a, b = run(sys.argv[1]), run(sys.argv[2])
m = a.merge(b, on=['date', 'instrument'], how='outer', indicator=True)
bo = m[m['_merge'] == 'both']
print('rows', len(a), len(b), m['_merge'].value_counts().to_dict(), 'max|diff|', float((bo['factor_x'] - bo['factor_y']).abs().max()))
