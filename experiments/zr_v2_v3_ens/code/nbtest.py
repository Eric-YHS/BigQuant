"""Test a submission notebook exactly as the platform would use it: exec the code cell, call main()."""
import json, resource, sys, time
import numpy as np, pandas as pd

path = sys.argv[1]
mode = sys.argv[2] if len(sys.argv) > 2 else 'full'
nb = json.load(open(path, encoding='utf-8'))
code_cells = [c for c in nb['cells'] if c['cell_type'] == 'code']
assert len(code_cells) == 1, 'must have exactly one code cell'
ns = {'__name__': 'submission_module'}
exec(compile(''.join(code_cells[0]['source']), path, 'exec'), ns)
main = ns['main']
DS = {'bar1m': 'cpt_gifp_2026_stock_bar1m'}
SLOTS = ['09:45', '10:00', '10:15', '10:30', '10:45', '11:00', '11:15', '11:30', '13:15', '13:30', '13:45', '14:00', '14:15', '14:30', '14:45', '15:00']


def peak_gb():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1048576


def cmp(x, y, name):
    m = x.merge(y, on=['date', 'instrument'], suffixes=('_x', '_y'))
    d = (m['factor_x'] - m['factor_y']).abs()
    print(f'  {name}: overlap={len(m)}/{len(x)} max|diff|={d.max():.2e}', flush=True)


if mode == 'long':
    t = time.time()
    r = main(DS, '2024-01-01 00:00:00', '2025-12-31 23:59:59')
    print(f'LONG window 2024-01..2025-12: rows={len(r)} dates={r["date"].nunique()} sec={time.time()-t:.0f} peakRSS={peak_gb():.1f}GB', flush=True)
    sys.exit(0)

t = time.time()
b = main(DS, '2024-03-01 00:00:00', '2024-03-29 23:59:59')
print(f'[{path.split("/")[-1]}] main 03-01..03-29: {time.time()-t:.1f}s rows={len(b)} cols={list(b.columns)} dtypes={dict(b.dtypes.astype(str))}')
print('  slots ok:', sorted(b['date'].dt.strftime('%H:%M').unique()) == SLOTS, ' dups:', int(b.duplicated(['date', 'instrument']).sum()),
      ' nonfinite:', int((~np.isfinite(b['factor'])).sum()), ' per-slot n min/max:', int(b.groupby('date').size().min()), int(b.groupby('date').size().max()))
a = main(DS, '2024-03-01 00:00:00', '2024-03-15 23:59:59')
c = main(DS, '2024-03-08 00:00:00', '2024-03-29 23:59:59')
cmp(a, b[b['date'] <= pd.Timestamp('2024-03-15 23:59:59')], 'end-date audit  ')
cmp(b[b['date'] >= pd.Timestamp('2024-03-08')], c, 'start-date audit')
from bigmodule import M
f = b.copy(); f['instrument'] = f['instrument'].astype(str); f['factor'] = f['factor'].astype('float64')
t = time.time()
res = M.gifp_eval._latest(factor_data=f, show=False)
fa = res['factor_analyze']
print('  OFFICIAL 2024-03: ' + ' '.join(f'{k}={v:.4f}' for k, v in fa.items()) + f'  ({time.time()-t:.0f}s)', flush=True)
