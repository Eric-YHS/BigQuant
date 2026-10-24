F1 = np.load('/tmp/panel/F1_v2.npy')
G = P.neutralize(F1)
ic = P.ic(G, 'pearson')
tod = np.tile(np.arange(16), P.D)
mkt = np.nanmean(B['ret_day'], axis=1)          # equal-weight market return from today's open to the current slot
mkt_5 = np.nanmean(B['ret_l5'], axis=1)         # market return over the last 5 minutes
mkt_1d = np.nanmean(B['ret_1d'], axis=1)        # market return vs same slot yesterday
df = pd.DataFrame({'mkt': mkt, 'm5': mkt_5, 'm1d': mkt_1d, 'ic': ic, 'tod': tod, 'yr': P.year})
bins = [-1, -0.02, -0.01, -0.003, 0.003, 0.01, 0.02, 1]
print('IC by market return since open (all slots):')
print(df.groupby(pd.cut(df.mkt, bins))['ic'].agg(['mean', 'count']).round(4).to_string())
late = df[df.tod >= 12]
print('late slots only (13:... 15:00):')
print(late.groupby(pd.cut(late.mkt, bins))['ic'].agg(['mean', 'count']).round(4).to_string())
print('IC by last-5min market move:')
print(df.groupby(pd.cut(df.m5, [-1, -0.004, -0.0015, -0.0005, 0.0005, 0.0015, 0.004, 1]))['ic'].agg(['mean', 'count']).round(4).to_string())
print('IC by market 1d move:')
print(df.groupby(pd.cut(df.m1d, [-1, -0.03, -0.015, -0.005, 0.005, 0.015, 0.03, 1]))['ic'].agg(['mean', 'count']).round(4).to_string())
print('Sept-Oct 2024 daily mean mkt at 15:00 and IC:')
d2 = df[(df.tod == 15)]
d2 = d2.assign(date=P.days.values[:len(d2)])
sel = d2[(d2.date >= '2024-09-16') & (d2.date <= '2024-10-15')][['date', 'mkt', 'ic']]
print(sel.round(4).to_string(index=False))
