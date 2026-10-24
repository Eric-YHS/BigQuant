"""Generate the single-file submission factor (all helpers nested inside main) from the research code.

usage: python make_final.py FEATURES_JSON WEIGHTS_JSON OUT_PY
  FEATURES_JSON : list of base-series names used by the composite
  WEIGHTS_JSON  : {feature: [16 slot weights]}
"""
import inspect
import json
import re
import sys
import textwrap

sys.path.insert(0, __file__.rsplit('\\', 1)[0].rsplit('/', 1)[0] if '/' in __file__ else '.')
import feat
import panel

feats = json.load(open(sys.argv[1]))
weights = json.load(open(sys.argv[2]))
out_path = sys.argv[3]
alpha = float(sys.argv[4]) if len(sys.argv) > 4 else 1.0

sql = panel.slot_sql('__BAR__')
helper_src = ''
for fn in (feat.clean, feat.roll, feat.shift, feat.tod_hist_mean, feat.day_cummean, feat.base_series):
    helper_src += inspect.getsource(fn) + '\n\n'
helper_src = helper_src.replace('NAN', 'np.nan')
helper_src = textwrap.indent(helper_src, '    ')

W_lines = ',\n'.join(f"        {k!r}: {[round(float(x), 6) for x in weights[k]]}" for k in feats)

code = f'''def main(datasources, start_date, end_date):
    """15-minute microstructure reversal / order-flow composite factor (CSI300).

    Raw 15-minute slot aggregates are computed from the 1-minute bars + 10-level order book with DAI SQL, then
    turned into ~{len(feats)} price-pressure / order-flow features, cross-sectionally standardised per slot and
    combined with fixed slot-specific weights (fitted offline on 2021-2023 only).  Every value at slot t uses
    bars with end time <= t.  Higher factor value = higher expected next-day (same slot) return.
    """
    import numpy as np
    import pandas as pd
    import dai

    bar1m = datasources["bar1m"]
    LOOKBACK_DAYS = 14
    SLOTS = {panel.SLOTS!r}
    FEATURES = {feats!r}
    ALPHA = {alpha}  # causal EMA weight on the current slot (1.0 = no smoothing)
    WEIGHTS = {{
{W_lines}
    }}
    SLOT_SQL = """{sql}"""

{helper_src}
    class _Panel:
        """Minimal wide-matrix panel (time x instrument) with the interface used by base_series."""
        def __init__(self, S):
            self.S = S
            self.slots = np.sort(S['slot'].unique())
            self.inst = np.sort(S['instrument'].unique())
            self.T, self.N = len(self.slots), len(self.inst)
            self.ti = np.searchsorted(self.slots, S['slot'].values)
            self.ci = np.searchsorted(self.inst, S['instrument'].values)
            self._cache = {{}}

        def mat(self, col, dtype=np.float32):
            key = (col, dtype)
            if key not in self._cache:
                a = np.full((self.T, self.N), np.nan, dtype)
                a[self.ti, self.ci] = self.S[col].values.astype(dtype)
                self._cache[key] = a
            return self._cache[key]

    def zscore(F, clip=3.0):
        F = F.astype(np.float64)
        with np.errstate(all='ignore'):
            m = np.nanmean(F, axis=1, keepdims=True)
            s = np.nanstd(F, axis=1, keepdims=True)
            Z = (F - m) / np.where(s > 0, s, np.nan)
            Z = np.clip(Z, -clip, clip)
            m = np.nanmean(Z, axis=1, keepdims=True)
            s = np.nanstd(Z, axis=1, keepdims=True)
            Z = (Z - m) / np.where(s > 0, s, np.nan)
        return Z

    # ---------- 1. raw 15-minute slot aggregates (month by month to bound memory) ----------
    t0 = pd.to_datetime(start_date).normalize() - pd.Timedelta(days=LOOKBACK_DAYS)
    t1 = pd.to_datetime(end_date).normalize()
    parts = []
    cs = t0
    while cs <= t1:
        ce = min((cs + pd.offsets.MonthEnd(0)).normalize(), t1)
        q0 = cs.strftime("%Y-%m-%d 00:00:00")
        q1 = ce.strftime("%Y-%m-%d 23:59:59")
        sql = f"SELECT s.*, i.instrument FROM ({{SLOT_SQL.replace('__BAR__', bar1m)}}) s LEFT JOIN all_instruments i USING (instrument_id)"
        part = dai.query(sql, filters={{'date': [q0, q1]}}).df()
        parts.append(part)
        cs = ce + pd.Timedelta(days=1)
    S = pd.concat(parts, ignore_index=True)
    S['instrument'] = S['instrument'].astype(str)
    S['td'] = pd.to_datetime(S['td'])
    S['slot'] = pd.to_datetime(S['slot'])
    S = S[S['slot'].dt.strftime('%H%M').isin(SLOTS)].drop_duplicates(['slot', 'instrument']).reset_index(drop=True)

    # complete (day x 16 slot) grid so that "same slot yesterday" is exactly 16 rows back
    days = np.sort(S['td'].unique())
    grid = pd.DatetimeIndex([d + pd.Timedelta(hours=int(s[:2]), minutes=int(s[2:])) for d in days for s in SLOTS])
    P = _Panel.__new__(_Panel)
    P.S = S
    P.slots = np.asarray(grid.values)
    P.inst = np.sort(S['instrument'].unique())
    P.T, P.N = len(P.slots), len(P.inst)
    P.ti = np.searchsorted(P.slots, S['slot'].values)
    P.ci = np.searchsorted(P.inst, S['instrument'].values)
    P._cache = {{}}
    assert (P.slots[P.ti] == S['slot'].values).all(), 'slot grid mismatch'

    # ---------- 2. features -> standardise per slot -> slot-specific weighted sum ----------
    B = base_series(P)
    slot_idx = np.tile(np.arange(16), P.T // 16)
    F = np.zeros((P.T, P.N))
    for name in FEATURES:
        Z = np.nan_to_num(zscore(B[name]))
        w = np.asarray(WEIGHTS[name])[slot_idx][:, None]
        F += w * Z
    present = np.zeros((P.T, P.N), bool)
    present[P.ti, P.ci] = True
    F[~present] = np.nan
    if ALPHA < 1.0:
        # causal exponential smoothing across consecutive slots within each stock (lowers turnover)
        prev = np.full(P.N, np.nan)
        for t in range(P.T):
            cur = F[t]
            ok = np.isfinite(cur)
            has = np.isfinite(prev)
            new = np.where(has, ALPHA * cur + (1 - ALPHA) * prev, cur)
            new = np.where(ok, new, np.where(has, prev, np.nan))
            F[t] = new
            prev = new

    # ---------- 3. long format, evaluation window, historical CSI300 pool ----------
    tt, nn = np.nonzero(present)
    result = pd.DataFrame({{'date': pd.DatetimeIndex(P.slots[tt]), 'instrument': P.inst[nn], 'factor': F[tt, nn]}})
    result = result[(result['date'] >= pd.to_datetime(start_date)) & (result['date'] <= pd.to_datetime(end_date))]
    stk_pool = dai.query(
        "SELECT date, instrument FROM cpt_gifp_2026_instruments",
        filters={{'date': [start_date, end_date]}},
    ).df()
    stk_pool['instrument'] = stk_pool['instrument'].astype(str)
    result = pd.merge(result, stk_pool, how='inner', on=['date', 'instrument'])
    result = result.replace([np.inf, -np.inf], np.nan).dropna(subset=['factor'])
    result = result.drop_duplicates(['date', 'instrument'])
    return result[['date', 'instrument', 'factor']].reset_index(drop=True)
'''
marker = "    # ---------- 1. raw 15-minute slot aggregates"
mi = code.index(marker)
head, core = code[:mi], code[mi:]
pre = (
    "        start_date = pd.Timestamp(start_date).strftime('%Y-%m-%d %H:%M:%S')" + chr(10)
    + "        end_date = pd.Timestamp(end_date).strftime('%Y-%m-%d %H:%M:%S')" + chr(10) + chr(10)
)
loop = """
    # evaluate in half-year chunks: identical values (each chunk re-reads its own look-back), bounded memory
    outs = []
    cs = pd.Timestamp(start_date)
    last = pd.Timestamp(end_date)
    while cs <= last:
        ce = min(cs + pd.DateOffset(months=6) - pd.Timedelta(seconds=1), last)
        outs.append(compute(cs, ce))
        cs = ce + pd.Timedelta(seconds=1)
    return pd.concat(outs, ignore_index=True)
"""
code = head + "    def compute(start_date, end_date):" + chr(10) + pre + textwrap.indent(core, "    ") + loop
open(out_path, 'w', encoding='utf-8').write(code)
print('written', out_path, len(code))
