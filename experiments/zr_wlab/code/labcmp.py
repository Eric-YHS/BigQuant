"""Compare a candidate notebook's 2024-03 output (smoke.py audit parquet) with the lab rebuild of the same config."""
import json, sys, os, contextlib, io
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pandas as pd
import wblend, wgrid2
spec = json.loads(sys.argv[2])
real = pd.read_parquet(sys.argv[1]); real['date'] = pd.to_datetime(real['date']); real['instrument'] = real['instrument'].astype(str)
wblend._G['ns'] = wblend.load_ns()
comp = pd.read_parquet(wblend.R + 'w046fixa_comp.parquet'); comp['date'] = pd.to_datetime(comp['date']); comp['instrument'] = comp['instrument'].astype(str)
comp = comp[(comp['date'] >= '2024-01-15') & (comp['date'] <= '2024-03-29 23:59:59')].copy(); comp['day'] = comp['date'].dt.normalize()
wblend._G['comp'] = comp
wblend._G['expo'] = wblend._G['ns']['_head_exposure'](pd.Timestamp('2023-11-01'), pd.Timestamp('2024-03-29'))
with contextlib.redirect_stdout(io.StringIO()):
    s1 = wblend.build_s1(spec['w'], 1.25)
    s1 = s1[s1['date'] >= '2024-03-01']
    lab = wgrid2.chain2(s1, wgrid2.bar_vol(), spec.get('chain', {}))
m = real.merge(lab, on=['date', 'instrument'], how='outer', suffixes=('_nb', '_lab'), indicator=True)
b = m[m['_merge'] == 'both']
print('rows nb', len(real), 'lab', len(lab), m['_merge'].value_counts().to_dict(), 'corr', round(b[['factor_nb', 'factor_lab']].corr().iloc[0, 1], 6), 'max|diff|', float((b['factor_nb'] - b['factor_lab']).abs().max()))
