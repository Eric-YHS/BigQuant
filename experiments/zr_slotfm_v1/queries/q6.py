names = pd.read_csv('/tmp/panel/pool_v2.csv').iloc[:, 0].tolist() + ['slot']
imp = pd.Series(bst.feature_importance('gain'), index=names).sort_values(ascending=False)
print('GBDT gain share top 16:'); print((imp / imp.sum()).round(3).head(16).to_string())
Mg = cands['gbdt150']
vm = (P.year >= 2024)[:, None] & P.mask
def zz(x):
    return np.nan_to_num(P.zscore(np.where(vm, x, np.nan))).astype(np.float32)
lin = np.where(vm, F1, np.nan)
blend = zz(F1) + zz(Mg)
blend = np.where(vm, blend, np.nan)
d, ICn = evalset({'lin': lin, 'gbdt': Mg, 'blend50': blend, 'blend_lin2': np.where(vm, 2 * zz(F1) + zz(Mg), np.nan)}, sort=False)
show(d, 6)
tod = np.tile(np.arange(16), P.D)
for i, nm in enumerate(['lin', 'gbdt', 'blend50', 'blend_lin2']):
    print(f'{nm:11s}', [round(float(np.nanmean(ICn[(tod == s) & (P.year >= 2024), i])), 3) for s in range(16)])
# exchange split of the 15:00 slot
exch = np.array([1 if s.endswith('.SH') else 0 for s in P.inst])
R = P.label()
def ic_sub(F, cols, rows):
    f = F[rows][:, cols]; r = R[rows][:, cols]
    ok = np.isfinite(f) & np.isfinite(r)
    out = []
    for i in range(f.shape[0]):
        o = ok[i]
        if o.sum() > 30:
            out.append(np.corrcoef(f[i][o], r[i][o])[0, 1])
    return np.nanmean(out)
rows1500 = np.where((tod == 15) & (P.year >= 2024))[0]
Fn = P.neutralize(F1)
print('15:00 IC  SH:', round(ic_sub(Fn, np.where(exch == 1)[0], rows1500), 4), ' SZ:', round(ic_sub(Fn, np.where(exch == 0)[0], rows1500), 4))
rows1445 = np.where((tod == 14) & (P.year >= 2024))[0]
print('14:45 IC  SH:', round(ic_sub(Fn, np.where(exch == 1)[0], rows1445), 4), ' SZ:', round(ic_sub(Fn, np.where(exch == 0)[0], rows1445), 4))
