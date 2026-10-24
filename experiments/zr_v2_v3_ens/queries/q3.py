import time
from scipy.special import ndtri
t0 = time.time()

def rg(x):
    xf = x.astype(np.float64)
    r = pd.DataFrame(xf).rank(axis=1).values
    n = np.isfinite(xf).sum(1, keepdims=True)
    return np.where(np.isfinite(xf), ndtri((r - 0.5) / np.maximum(n, 1)), np.nan).astype(np.float32)

new = ['im20', 'im50', 'im100', 'im20_last', 'im50_last', 'im100_last', 'lim50_last', 'dep50_last', 'dep50_rel', 'obi5_l5', 'obi1_l5',
       'onoi_l5', 'micro_l5', 'im50_l5', 'spr_l5', 'ofi_l5n', 'abuy_l5', 'dev_l2']
d = {k: B[k] for k in new if k in B}
print('new bases present', len(d), 'of', len(new))
vol80 = np.sqrt(feat.roll(np.square(B['rv'].astype(np.float64)), 80)).astype(np.float32)
for k in ['dev_l5', 'ret_l1', 'ret_l3', 'ret_slot', 'lastpos', 'dev_l2']:
    if k in B:
        d[k + '_n'] = feat.clean(B[k] / vol80)
for k in ['dev_l5', 'ret_l1', 'abuy', 'obi5_last', 'micro', 'onoi1', 'depth_asym', 'sell_r', 'lastpos']:
    d[k + '_rg'] = rg(B[k])
    d[k] = B[k]
df, ICn = evalset(d)
show(df, 60)
print('sec', round(time.time() - t0, 1))
