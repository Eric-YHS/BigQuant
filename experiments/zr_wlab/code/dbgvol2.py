import json
import pandas as pd
def ns_of(p):
    nb = json.load(open(p, encoding='utf-8')); ns = {'__name__': 'x'}
    for c in nb['cells']:
        if c['cell_type'] == 'code':
            exec(compile(''.join(c['source']), p, 'exec'), ns)
    return ns
a = ns_of('/home/aiuser/work/submission/ZF05.ipynb')['_tilt_vol']('2024-02-03', '2024-03-17')
b = ns_of('/home/aiuser/work/submission/ZF05r.ipynb')['_tilt_vol']('2024-02-03', '2024-03-15')
days = pd.DatetimeIndex(sorted(a['day'][(a['day'] >= '2024-03-04') & (a['day'] <= '2024-03-15')].unique()))
left = pd.DataFrame([(d, i) for d in days for i in a['instrument'].unique()], columns=['day', 'instrument']).sort_values('day')
nb_ = pd.merge_asof(left, b.sort_values('known'), left_on='day', right_on='known', by='instrument', direction='backward', allow_exact_matches=False)
m = nb_.merge(a, on=['day', 'instrument'], how='left', suffixes=('_new', '_old'))
m['d'] = (m['tilt_vol_new'] - m['tilt_vol_old']).abs()
print(m.groupby('day').agg(na_new=('tilt_vol_new', lambda s: s.isna().sum()), na_old=('tilt_vol_old', lambda s: s.isna().sum()), maxd=('d', 'max'), meand=('d', 'mean')).to_string())
print(b.head(3).to_string()); print(a[a['day'] >= '2024-03-01'].head(3).to_string())
