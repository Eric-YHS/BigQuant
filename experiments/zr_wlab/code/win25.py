"""Evaluate chain configs on 2025 only (closest proxy to the public window) for leaky and fixed stage outputs."""
import json, os, sys
os.environ.setdefault('OMP_NUM_THREADS', '1')
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import feval, wgrid
import multiprocessing as mp
grid = json.loads(open(sys.argv[2]).read())
s1, vol = wgrid.load(sys.argv[1], 'cd')
ctx = feval.load_ctx('2025-01-01', '2025-12-31')
def work(item):
    n, p = item
    return n, feval.evaluate(wgrid.chain(s1, vol, p), ctx, '2025-01-01', '2025-12-30 23:59:59')
with mp.get_context('fork').Pool(6) as pool:
    for n, r in pool.imap_unordered(work, list(grid.items())):
        # team's 37-point same-snapshot score model, with 2025->public scale factors measured on ZF02 / W046fix
        pred = 0.4032 + 8.427 * .846 * r['ic_mean'] + .201 * .909 * r['ic_ir'] + .00327 * .918 * r['sharpe_ratio'] - .1189 * .965 * r['turnover'] - .2930 * 1.05 * r['max_drawdown']
        print(f"{sys.argv[1][-7:]} {n:18s} IC={r['ic_mean']:.4f} IR={r['ic_ir']:.3f} SR={r['sharpe_ratio']:.1f} TO={r['turnover']:.4f} MDD={r['max_drawdown']:.4f} pred={pred:.4f}", flush=True)
