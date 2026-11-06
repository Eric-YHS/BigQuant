"""Evaluate chosen chain configs on the four half-year windows (robustness of a grid winner)."""
import json, os, sys, time
os.environ.setdefault('OMP_NUM_THREADS', '1')
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import feval, wgrid
WINS = [('2024-01-01', '2024-06-30 23:59:59'), ('2024-07-01', '2024-12-31 23:59:59'), ('2025-01-01', '2025-06-30 23:59:59'), ('2025-07-01', '2025-12-30 23:59:59')]
grid = json.loads(open(sys.argv[2]).read())
s1, vol = wgrid.load(sys.argv[1])
ctx = feval.load_ctx('2024-01-01', '2025-12-31')
def work(item):
    name, p = item
    d = wgrid.chain(s1, vol, p)
    rs = [feval.evaluate(d, ctx, a, b) for a, b in WINS]
    return name, rs
import multiprocessing as mp
with mp.get_context('fork').Pool(6) as pool:
    for name, rs in pool.imap_unordered(work, list(grid.items())):
        for (a, _), r in zip(WINS, rs):
            print(f"{name:16s} {a[:7]} IC={r['ic_mean']:.4f} IR={r['ic_ir']:.3f} SR={r['sharpe_ratio']:.1f} TO={r['turnover']:.4f} MDD={r['max_drawdown']:.4f}", flush=True)
        m = {k: np.mean([r[k] for r in rs]) for k in ('ic_mean', 'ic_ir', 'sharpe_ratio', 'turnover', 'max_drawdown')}
        print(f"AVG {name:12s} IC={m['ic_mean']:.4f} IR={m['ic_ir']:.3f} SR={m['sharpe_ratio']:.1f} TO={m['turnover']:.4f} MDD={m['max_drawdown']:.4f}", flush=True)
