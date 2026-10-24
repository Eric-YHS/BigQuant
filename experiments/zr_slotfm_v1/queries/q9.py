F1 = np.load('/tmp/panel/F1_v2.npy')
def monthly(F, label):
    G = P.neutralize(F)
    ic = P.ic(G, 'pearson')
    ls, to = P.long_short(G, 0.2)
    df = pd.DataFrame({'m': P.sdates.to_period('M').astype(str), 'ic': ic, 'ls': ls})
    g = df.groupby('m').agg(ic=('ic', 'mean'), ls=('ls', 'sum'))
    g['cum'] = g['ls'].cumsum()
    return g
g0 = monthly(F1, 'raw')
g7 = monthly(fmlib.ema_rows(F1, 0.7), 'ema0.7')
out = pd.DataFrame({'ic_raw': g0['ic'], 'ls_raw': g0['ls'], 'ic_e7': g7['ic'], 'ls_e7': g7['ls']}).round(4)
with pd.option_context('display.width', 200, 'display.max_rows', 100):
    print(out.to_string())
print('worst 6 months raw ls:'); print(g0['ls'].sort_values().head(6).round(3).to_string())
