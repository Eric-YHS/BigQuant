"""Generate stage outputs of a W-family notebook for the offline lab (runs in the studio container).

usage: python wgen.py NOTEBOOK OUT_PREFIX [START END]
  OUT_PREFIX_s1.parquet  : cell-3 output with TRIM_MIDDLE=0 (blend -> neutralise -> power), all names
  OUT_PREFIX_vol.parquet : the tilt cell's trailing-volatility table (day, instrument, tilt_vol)
Nothing leaves the container; only aggregate metrics are reported elsewhere.
"""
import json, sys, time
import pandas as pd

nb_path, prefix = sys.argv[1], sys.argv[2]
start = sys.argv[3] if len(sys.argv) > 3 else '2024-01-01 00:00:00'
end = sys.argv[4] if len(sys.argv) > 4 else '2025-12-31 23:59:59'
nb = json.load(open(nb_path, encoding='utf-8'))
ns = {'__name__': 'wlab'}
for c in nb['cells']:
    if c['cell_type'] == 'code':
        exec(compile(''.join(c['source']), nb_path, 'exec'), ns)
ns['TRIM_MIDDLE'] = 0.0
t = time.time()
s1 = ns['_tilt_inner_main']({'bar1m': 'cpt_gifp_2026_stock_bar1m'}, start, end)
s1 = s1[['date', 'instrument', 'factor']].copy()
s1['instrument'] = s1['instrument'].astype(str)
s1.to_parquet(prefix + '_s1.parquet')
print('S1', s1.shape, 'sections', s1['date'].nunique(), 'sec', round(time.time() - t), flush=True)
lo = (pd.Timestamp(start) - pd.Timedelta(days=ns['TILT_LOOKBACK_DAYS'])).strftime('%Y-%m-%d')
hi = (pd.Timestamp(end) + pd.Timedelta(days=2)).strftime('%Y-%m-%d')
vol = ns['_tilt_vol'](lo, hi)
vol.to_parquet(prefix + '_vol.parquet')
print('VOL', vol.shape, flush=True)
