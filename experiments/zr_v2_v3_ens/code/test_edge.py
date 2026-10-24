import json, sys, time
import numpy as np, pandas as pd
from bigmodule import M
nbp = sys.argv[1]
nb = json.load(open(nbp, encoding='utf-8'))
src = ''.join(nb['cells'][0]['source'])
def load(s):
    ns = {'__name__': 'submission_module'}
    exec(compile(s, 'nb', 'exec'), ns)
    return ns['main']
main = load(src)
DS = {'bar1m': 'cpt_gifp_2026_stock_bar1m'}
SL = 16
def check(name, a, b):
    t = time.time()
    r = main(DS, a, b)
    g = r.groupby(r['date'].dt.normalize()).size()
    ok = (r.columns.tolist() == ['date', 'instrument', 'factor']) and not r.duplicated(['date', 'instrument']).any() and np.isfinite(r['factor']).all()
    print(f'{name}: {a[:10]}~{b[:10]} rows={len(r)} days={len(g)} slots/day min/max={r.groupby("date").ngroups // max(len(g),1)} per-slot n min={r.groupby("date").size().min()} format_ok={ok} sec={time.time()-t:.0f}', flush=True)
    return r
check('single day', '2024-03-15 00:00:00', '2024-03-15 23:59:59')
check('three days', '2024-03-13 00:00:00', '2024-03-15 23:59:59')
check('holiday gap', '2024-02-02 00:00:00', '2024-02-21 23:59:59')   # spans Spring Festival
check('mid-day start', '2024-03-15 09:45:00', '2024-03-15 15:00:00')
# limited history: lookback 0 (minute history readable only from the window start)
assert 'LOOKBACK_DAYS = 14' in src
main0 = load(src.replace('LOOKBACK_DAYS = 14', 'LOOKBACK_DAYS = 0'))
A = main(DS, '2024-03-01 00:00:00', '2024-03-29 23:59:59')
B = main0(DS, '2024-03-01 00:00:00', '2024-03-29 23:59:59')
m = A.merge(B, on=['date', 'instrument'], suffixes=('_a', '_b'))
c = m.groupby('date').apply(lambda g: g['factor_a'].rank().corr(g['factor_b'].rank()))
d = c.groupby(c.index.normalize()).mean()
print('lookback 0 vs 14: per-day mean rank corr first 6 days:', d.head(6).round(3).tolist(), ' later days mean', round(float(d.iloc[6:].mean()), 4))
for tag, df in (('lookback14', A), ('lookback0', B)):
    f = df.copy(); f['instrument'] = f['instrument'].astype(str)
    fa = M.gifp_eval._latest(factor_data=f, show=False)['factor_analyze']
    print(f'  OFFICIAL 2024-03 {tag}: ic={fa["ic_mean"]:.4f} ir={fa["ic_ir"]:.3f} sr={fa["sharpe_ratio"]:.1f} mdd={fa["max_drawdown"]:.4f} to={fa["turnover"]:.4f}', flush=True)
