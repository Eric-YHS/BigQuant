# sanity: resid_many must equal neutralize() feature by feature
import time, sys, importlib
sys.path.insert(0, '/home/aiuser/work/agent')
import rlib, fmlib
importlib.reload(rlib)
P.__class__ = rlib.Panel          # pick up the new methods on the live object
importlib.reload(fmlib)
names = ['dev_l5', 'obi5_last', 'abuy']
t = time.time()
a = P.resid_many(np.stack([B[k] for k in names]))
t1 = time.time() - t
t = time.time()
b = np.stack([P.neutralize(B[k]).astype(np.float32) for k in names])
t2 = time.time() - t
ok = np.isfinite(a) & np.isfinite(b)
print('batched', round(t1, 1), 's (incl. hat cache)  vs  per-feature', round(t2, 1), 's')
print('max abs diff', float(np.abs(a[ok] - b[ok]).max()), ' same-nan', bool((np.isfinite(a) == np.isfinite(b)).mean() > 0.9999))
t = time.time(); c = P.resid_many(np.stack([B[k] for k in names])); print('2nd call (cached H)', round(time.time() - t, 1), 's')
