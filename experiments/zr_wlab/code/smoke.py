"""Smoke / audit a candidate notebook exactly as the platform calls it.
usage: python smoke.py NB MODE   MODE in {early, week, audit}"""
import json, sys, time
import numpy as np, pandas as pd
nb_path, mode = sys.argv[1], sys.argv[2]
SLOTS = ['0945','1000','1015','1030','1045','1100','1115','1130','1315','1330','1345','1400','1415','1430','1445','1500']
def load():
    nb = json.load(open(nb_path, encoding='utf-8'))
    ns = {'__name__': 'submission_module'}
    for c in nb['cells']:
        if c['cell_type'] == 'code':
            exec(compile(''.join(c['source']), nb_path, 'exec'), ns)
    return ns['main']
DS = {'bar1m': 'cpt_gifp_2026_stock_bar1m'}
def check(d, tag):
    d = d.copy(); d['date'] = pd.to_datetime(d['date'])
    per = d.groupby('date').size()
    print(f'[{tag}] rows={len(d)} sections={d["date"].nunique()} cols={list(d.columns)} dtype={d["factor"].dtype} dups={int(d.duplicated(["date","instrument"]).sum())} '
          f'nonfinite={int((~np.isfinite(d["factor"])).sum())} per-section min/max={per.min()}/{per.max()} slots_ok={sorted(d["date"].dt.strftime("%H%M").unique())==SLOTS}', flush=True)
def cmp(x, y, name):
    m = x.merge(y, on=['date', 'instrument'], how='outer', suffixes=('_x', '_y'), indicator=True)
    both = m[m['_merge'] == 'both']
    print(f'  {name}: x={len(x)} y={len(y)} both={len(both)} only_x={int((m["_merge"]=="left_only").sum())} only_y={int((m["_merge"]=="right_only").sum())} max|diff|={float((both["factor_x"]-both["factor_y"]).abs().max()):.2e}', flush=True)
t = time.time()
main = load()
if mode == 'early':
    check(main(DS, '2021-01-04 00:00:00', '2021-01-15 23:59:59'), 'early 2021-01-04..15')
elif mode == 'week':
    check(main(DS, '2024-03-04 00:00:00', '2024-03-08 23:59:59'), 'week 2024-03-04..08')
elif mode == 'audit':
    b = main(DS, '2024-03-01 00:00:00', '2024-03-29 23:59:59'); check(b, 'month 2024-03')
    a = main(DS, '2024-03-01 00:00:00', '2024-03-15 23:59:59')
    c = main(DS, '2024-03-08 00:00:00', '2024-03-29 23:59:59')
    cmp(a, b[b['date'] <= '2024-03-15 23:59:59'], 'end-date audit  ')
    cmp(b[b['date'] >= '2024-03-08'], c, 'start-date audit')
    b.to_parquet(nb_path + '.m2403.parquet')
print('secs', round(time.time() - t), flush=True)
