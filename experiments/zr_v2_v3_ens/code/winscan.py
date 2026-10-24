"""Run a submission notebook through the official evaluator on several windows to find which one reproduces the public-board metrics."""
import json, sys, time
import numpy as np, pandas as pd
from bigmodule import M
nb = json.load(open(sys.argv[1], encoding='utf-8'))
ns = {'__name__': 'submission_module'}
exec(compile(''.join(nb['cells'][0]['source']), 'nb', 'exec'), ns)
main = ns['main']
DS = {'bar1m': 'cpt_gifp_2026_stock_bar1m'}
print('TARGET public v1a: ic=0.0291 ir=0.5016 sr=14.0052 mdd=0.1686 to=0.8094', flush=True)
for w in sys.argv[2:]:
    s, e = w.split('~')
    t = time.time()
    f = main(DS, s + ' 00:00:00', e + ' 23:59:59')
    f['instrument'] = f['instrument'].astype(str)
    res = M.gifp_eval._latest(factor_data=f, show=False)
    fa = res['factor_analyze']
    print(f'{s}~{e}: ic={fa["ic_mean"]:.4f} ir={fa["ic_ir"]:.4f} sr={fa["sharpe_ratio"]:.2f} mdd={fa["max_drawdown"]:.4f} to={fa["turnover"]:.4f}  ({time.time()-t:.0f}s)', flush=True)
