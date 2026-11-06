import json
import pandas as pd
def ns_of(p):
    nb = json.load(open(p, encoding='utf-8')); ns = {'__name__': 'x'}
    for c in nb['cells']:
        if c['cell_type'] == 'code':
            exec(compile(''.join(c['source']), p, 'exec'), ns)
    return ns
a = ns_of('/home/aiuser/work/submission/ZF05.ipynb')['_tilt_vol']('2024-02-03', '2024-03-17')
b = ns_of('/home/aiuser/work/submission/ZF05r.ipynb')['_tilt_vol']('2024-02-03', '2024-03-15', pd.Timestamp('2024-03-15'))
m = a.merge(b, on=['day', 'instrument'], how='outer', suffixes=('_a', '_b'))
m = m[(m['day'] >= '2024-03-04') & (m['day'] <= '2024-03-15')]
m['d'] = (m['tilt_vol_a'] - m['tilt_vol_b']).abs()
print(m.groupby('day').agg(n=('d', 'size'), na_a=('tilt_vol_a', lambda s: s.isna().sum()), na_b=('tilt_vol_b', lambda s: s.isna().sum()), maxd=('d', 'max')).to_string())
