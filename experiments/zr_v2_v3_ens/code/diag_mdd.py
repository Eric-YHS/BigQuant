import json, sys, io, contextlib, re
import numpy as np, pandas as pd
sys.path.insert(0, '/home/aiuser/work/agent')
import feat
from bigmodule import M
nb = json.load(open(sys.argv[1], encoding='utf-8'))
ns = {'__name__': 'submission_module'}
exec(compile(''.join(nb['cells'][0]['source']), 'nb', 'exec'), ns)
A = ns['main']({'bar1m': 'cpt_gifp_2026_stock_bar1m'}, '2024-07-01 00:00:00', '2024-12-31 23:59:59')
A.to_parquet('/tmp/A_2024H2.parquet')
S = pd.read_parquet('/tmp/panel/slots3.parquet', columns=['slot', 'instrument'])
slots = np.sort(S['slot'].unique()); inst = np.sort(S['instrument'].unique())
gb = np.load('/tmp/panel/valcomp_gb.npy')
ti = np.searchsorted(slots, S['slot'].values); ci = np.searchsorted(inst, S['instrument'].values)
ok = np.isfinite(gb[ti, ci])
R = pd.DataFrame({'date': pd.DatetimeIndex(slots[ti[ok]]), 'instrument': inst[ci[ok]]})
R = R[(R['date'] >= '2024-07-01') & (R['date'] <= '2024-12-31 23:59:59')]
extra = A.merge(R, on=['date', 'instrument'], how='left', indicator=True)
extra = extra[extra['_merge'] == 'left_only']
print('rows main', len(A), ' research-valid rows', len(R), ' main-only rows', len(extra))
print('main-only rows by date (top 8):'); print(extra.groupby(extra['date'].dt.normalize()).size().sort_values(ascending=False).head(8).to_string())
def run(df, tag):
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(buf):
        fa = M.gifp_eval._latest(factor_data=df.copy(), show=False)['factor_analyze']
    log = buf.getvalue()
    exc = re.findall(r'sections=(\d+)', log)
    dts = re.findall(r"dates=\[([^\]]*)\]", log)
    days = sorted({d.strip().strip("'")[:10] for x in dts for d in x.split(',')}) if dts else []
    print(f'{tag}: ic={fa["ic_mean"]:.4f} ir={fa["ic_ir"]:.3f} sr={fa["sharpe_ratio"]:.1f} mdd={fa["max_drawdown"]:.4f} to={fa["turnover"]:.4f}  excluded sections={exc} days={days[:12]}', flush=True)
run(A, 'A (main output)')
Ai = A.merge(R, on=['date', 'instrument'], how='inner')
run(Ai, 'A restricted to research rows')
