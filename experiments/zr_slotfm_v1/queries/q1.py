new = ['ret_l1','ret_l3','ret_l5','ret_l10','ret_f10','dev_l5','dev_f5','share_l5','ofi_n','d_obi','d_dep','mid_ret','abuy','buy_r','sell_r','lastpos','avgpos','max_size_rel']
d = {}
for k in new:
    x = B[k]
    d[k] = x
    d[k + '_m4'] = feat.roll(x, 4)
    d[k + '_ab'] = feat.clean(x - feat.roll(x, 80))
for k in ['vwap_dev', 'close_pos', 'ret_slot', 'obi5_last']:
    d[k] = B[k]
df, ICn = evalset(d)
show(df, 45)
tod = np.tile(np.arange(16), P.D)
names = list(d)
print('IC by slot-of-day (09:45 ... 15:00)')
for k in ['vwap_dev', 'close_pos', 'obi5_last', 'ret_l5', 'dev_l5', 'ofi_n']:
    i = names.index(k)
    print(f'{k:10s}', [round(float(np.nanmean(ICn[tod == s, i])), 3) for s in range(16)])
