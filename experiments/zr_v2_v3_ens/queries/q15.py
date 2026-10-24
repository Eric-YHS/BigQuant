import time, json, sys
sys.path.insert(0, '/home/aiuser/work/agent')
import importlib, fmlib; importlib.reload(fmlib)
t0 = time.time()
FEATS = json.load(open('/home/aiuser/work/agent/final_feats_v1.json'))
K = len(FEATS)
Zs = fmlib.resid_stack(P, B, FEATS)
Y = fmlib.target(P)
log(f'q15 stack {time.time()-t0:.0f}s')
BETA = fmlib.fm_beta(P, Zs, Y, ridge=50.0, log=log)
np.save('/tmp/panel/BETA_v4.npy', BETA)
log(f'q15 beta {time.time()-t0:.0f}s')

FAM = {
 'rev':  ['dev_l5','dev_l2','dev_f5','ret_l1','ret_l3','ret_l10','close_pos','vwap_dev','mid_ret','ret_prev','ret_day','ret_1d','lastpos','rv_asym','rskew'],
 'flow': ['sell_r','buy_r','abuy','abuy_l5','ofi_n','ofi_l5n','tdir_avg','tick_a','max_size_rel','share_l5','dn_surge','a_surge'],
 'book': ['obi5_last','obi1_last','onoi1','onoi_l5','obi10','obi5','obi5_vw','obi5_l5','micro','d_obi','d_dep','depth_asym','lnsz','im20_last','im50_last','lim50_last','spr'],
 'vol':  ['rv','jump','amihud','hl_range'],
}
fam_idx = {f: [FEATS.index(k) for k in ks if k in FEATS] for f, ks in FAM.items()}
assigned = {i for v in fam_idx.values() for i in v}
print('unassigned features:', [FEATS[i] for i in range(K) if i not in assigned])

def fam_comp(W, idxs):
    """composite using only features idxs"""
    Wm = np.zeros_like(W); Wm[:, idxs] = W[:, idxs]
    return fmlib.composite(P, Zs, Wm)

def z(F):
    return np.nan_to_num(P.zscore(F)).astype(np.float32)

def fwd_ic(F, d0, d1):
    ic = P.ic(P.zscore(np.where(P.mask, F, np.nan)))
    m = (P.sdates >= d0) & (P.sdates < d1)
    return float(np.nanmean(ic[m])), float(np.nanmean(ic[m]) / np.nanstd(ic[m]))

days = P.days
origins = ['2023-01-01', '2023-07-01', '2024-01-01', '2024-07-01', '2025-01-01', '2025-07-01']
ends = ['2023-07-01', '2024-01-01', '2024-07-01', '2025-01-01', '2025-07-01', '2026-01-01']
def hist_idx(o):
    return int(np.searchsorted(days.values, np.datetime64(o)))
def wavg(o, scheme):
    h = BETA[:hist_idx(o)]
    if scheme == 'expanding': return np.nanmean(h, axis=0)
    if scheme == 'last250':   return np.nanmean(h[-250:], axis=0)
    if scheme == 'last120':   return np.nanmean(h[-120:], axis=0)
    if scheme == 'ewma120':
        w = 0.5 ** (np.arange(len(h))[::-1] / 120.0)
        return np.nansum(h * w[:, None, None], axis=0) / w.sum()
    if scheme == 'constslot':
        return np.tile(np.nanmean(h, axis=(0, 1)), (16, 1))
    raise ValueError(scheme)

res = {}
for scheme in ('expanding', 'last250', 'last120', 'ewma120', 'constslot', 'famBalanced', 'rev_only', 'flow_only', 'book_only'):
    row = []
    for o, e in zip(origins, ends):
        if scheme in ('famBalanced', 'rev_only', 'flow_only', 'book_only'):
            W = wavg(o, 'expanding')
            parts = {f: fam_comp(W, ix) for f, ix in fam_idx.items()}
            if scheme == 'famBalanced':
                F = sum(z(parts[f]) for f in ('rev', 'flow', 'book'))
            else:
                F = parts[scheme.split('_')[0]]
        else:
            F = fmlib.composite(P, Zs, wavg(o, scheme))
        row.append(fwd_ic(F, np.datetime64(o), np.datetime64(e)))
    res[scheme] = row
    log(f'q15 {scheme} done {time.time()-t0:.0f}s')
tab = pd.DataFrame({s: [r[0] for r in rows] for s, rows in res.items()}, index=[f'{o}+6m' for o in origins]).T
tab['mean'] = tab.mean(axis=1)
tab['mean_ir'] = [np.mean([r[1] for r in res[s]]) for s in tab.index]
with pd.option_context('display.width', 220):
    print('forward-6-month IC (weights fitted only on data before the origin):')
    print(tab.round(4).to_string())
print('sec', round(time.time() - t0, 1))
