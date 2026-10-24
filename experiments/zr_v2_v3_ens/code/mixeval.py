"""Official-evaluator comparison of component mixes on EXACTLY the rows the submitted code outputs.

usage: python mixeval.py COMPS_PARQUET NAME:w_lin,w_gb,w_c5,w_c12,w_c25,w_book ...
"""
import sys, re, io, contextlib
import numpy as np, pandas as pd
from bigmodule import M
D = pd.read_parquet(sys.argv[1])
WINS = [('2024-01-01', '2024-06-30'), ('2024-07-01', '2024-12-31'), ('2025-01-01', '2025-06-30'), ('2025-07-01', '2025-12-31')]
cols = ['c_lin', 'c_gb', 'c_clf5', 'c_clf12', 'c_clf25', 'c_book']
for spec in sys.argv[2:]:
    name, ws = spec.split(':'); w = [float(x) for x in ws.split(',')]
    f = sum(wi * D[c].values for wi, c in zip(w, cols))
    res = []
    for a, b in WINS:
        m = (D['date'] >= a) & (D['date'] <= b + ' 23:59:59')
        df = D.loc[m, ['date', 'instrument']].copy(); df['factor'] = f[m.values]
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(buf):
            fa = M.gifp_eval._latest(factor_data=df, show=False)['factor_analyze']
        exc = re.findall(r'sections=(\d+)', buf.getvalue())
        res.append((fa['ic_mean'], fa['ic_ir'], fa['sharpe_ratio'], fa['max_drawdown'], fa['turnover']))
        print(f'  {name} {a}~{b}: ic={fa["ic_mean"]:.4f} ir={fa["ic_ir"]:.3f} sr={fa["sharpe_ratio"]:.1f} mdd={fa["max_drawdown"]:.4f} to={fa["turnover"]:.4f} excl={exc}', flush=True)
    r = np.mean(res, axis=0)
    print(f'MIX {name} w={w}: AVG ic={r[0]:.4f} ir={r[1]:.3f} sr={r[2]:.1f} mdd={r[3]:.4f} to={r[4]:.4f}', flush=True)
