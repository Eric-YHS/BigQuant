import pandas as pd
R = '/home/aiuser/work/agent/rows/'
comp = pd.concat([pd.read_parquet(R + f'w046fix{p}_comp.parquet', columns=['date', 'instrument', 'c_gb']) for p in 'abcd'])
comp['instrument'] = comp['instrument'].astype(str)
g = pd.read_parquet(R + 'gbvar_oos.parquet'); g['instrument'] = g['instrument'].astype(str)
m = comp.merge(g, on=['date', 'instrument'])
print('matched', len(m), 'of', len(comp))
print(m[['c_gb', 'gbA', 'gbB', 'gbC', 'gbD', 'gbE']].corr(method='spearman').round(4).to_string())
