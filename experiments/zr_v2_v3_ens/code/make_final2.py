"""Generate the single-file submission factor for the linear + GBDT blend (all helpers nested inside main).

usage: python make_final2.py FEATS_JSON LINEAR_W_JSON TREES_JSON OUT_PY [VERSION_TAG]
  FEATS_JSON    : list of K base-series names (model inputs, in order); the slot index is appended as column K
  LINEAR_W_JSON : {feature: [16 slot weights]} (pooled ridge on standardised raw inputs)
  TREES_JSON    : list of trees, each {"feat": [...], "thr": [...], "left": [...], "right": [...], "leaf": [...]}
                  internal nodes are 0..m-1; a negative child c means leaf index ~c; split goes left when x <= thr
"""
import inspect
import json
import sys
import textwrap

sys.path.insert(0, '/home/aiuser/work/agent')
import feat
import panel

feats = json.load(open(sys.argv[1]))
lin_w = json.load(open(sys.argv[2]))
trees = json.load(open(sys.argv[3]))
out_path = sys.argv[4]
tag = sys.argv[5] if len(sys.argv) > 5 else 'v2'

sql = panel.slot_sql('__BAR__')
helper_src = ''
for fn in (feat.clean, feat.roll, feat.shift, feat.tod_hist_mean, feat.day_cummean, feat.base_series):
    helper_src += inspect.getsource(fn) + '\n\n'
helper_src = textwrap.indent(helper_src.replace('NAN', 'np.nan'), '    ')

W_lines = ',\n'.join(f"        {k!r}: {[round(float(x), 6) for x in lin_w[k]]}" for k in feats)


def fmt(v):
    return float(f'{float(v):.9g}')


tree_lines = []
for t in trees:
    tree_lines.append('        (' + ', '.join([
        repr([int(x) for x in t['feat']]), repr([fmt(x) for x in t['thr']]),
        repr([int(x) for x in t['left']]), repr([int(x) for x in t['right']]),
        repr([fmt(x) for x in t['leaf']])]) + ')')
TREES = ',\n'.join(tree_lines)

code = f'''def main(datasources, start_date, end_date):
    """15-minute microstructure factor for CSI300 ({tag}): linear + gradient-boosted-tree blend.

    1. DAI SQL turns the 1-minute bars + 10-level order book into 15-minute slot statistics.
    2. {len(feats)} price-pressure / order-flow / book features are standardised across stocks at every slot.
    3. A slot-specific linear model and a small fixed tree ensemble (both fitted offline on the authorised
       2021-2025 data; the trees are stored below as plain arrays and evaluated with numpy) are standardised and added.
    Every value at slot t uses bars with end time <= t.  Higher factor value = higher expected next-day return.
    """
    import numpy as np
    import pandas as pd
    import dai

    bar1m = datasources["bar1m"]
    LOOKBACK_DAYS = 14
    SLOTS = {panel.SLOTS!r}
    FEATURES = {feats!r}
    LINEAR_W = {{
{W_lines}
    }}
    # each tree: (split_feature, threshold, left_child, right_child, leaf_value); child < 0 means leaf index ~child
    TREES = [
{TREES}
    ]
    SLOT_SQL = """{sql}"""

{helper_src}
    class _Panel:
        """Minimal wide-matrix panel (time x instrument) with the interface used by base_series."""
        def __init__(self):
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

    def predict_trees(X):
        """Sum of tree outputs for every row of X (numpy only)."""
        out = np.zeros(len(X))
        for feat_i, thr, left, right, leaf in TREES:
            feat_i = np.asarray(feat_i, np.int64)
            thr = np.asarray(thr)
            left = np.asarray(left, np.int64)
            right = np.asarray(right, np.int64)
            leaf = np.asarray(leaf)
            if len(feat_i) == 0:
                out += leaf[0]
                continue
            node = np.zeros(len(X), np.int64)
            while True:
                act = np.nonzero(node >= 0)[0]
                if len(act) == 0:
                    break
                n = node[act]
                go_left = X[act, feat_i[n]] <= thr[n]
                node[act] = np.where(go_left, left[n], right[n])
            out += leaf[~node]
        return out

    def compute(start_date, end_date):
        start_date = pd.Timestamp(start_date).strftime('%Y-%m-%d %H:%M:%S')
        end_date = pd.Timestamp(end_date).strftime('%Y-%m-%d %H:%M:%S')

        # ---------- 1. raw 15-minute slot aggregates ----------
        t0 = pd.to_datetime(start_date).normalize() - pd.Timedelta(days=LOOKBACK_DAYS)
        t1 = pd.to_datetime(end_date).normalize()
        parts = []
        cs = t0
        while cs <= t1:
            ce = min((cs + pd.offsets.MonthEnd(0)).normalize(), t1)
            q0 = cs.strftime("%Y-%m-%d 00:00:00")
            q1 = ce.strftime("%Y-%m-%d 23:59:59")
            sql = f"SELECT s.*, i.instrument FROM ({{SLOT_SQL.replace('__BAR__', bar1m)}}) s LEFT JOIN all_instruments i USING (instrument_id)"
            parts.append(dai.query(sql, filters={{'date': [q0, q1]}}).df())
            cs = ce + pd.Timedelta(days=1)
        S = pd.concat(parts, ignore_index=True)
        S['instrument'] = S['instrument'].astype(str)
        S['td'] = pd.to_datetime(S['td'])
        S['slot'] = pd.to_datetime(S['slot'])
        S = S[S['slot'].dt.strftime('%H%M').isin(SLOTS)].drop_duplicates(['slot', 'instrument']).reset_index(drop=True)

        # complete (day x 16 slot) grid so that "same slot yesterday" is exactly 16 rows back
        days = np.sort(S['td'].unique())
        grid = pd.DatetimeIndex([d + pd.Timedelta(hours=int(s[:2]), minutes=int(s[2:])) for d in days for s in SLOTS])
        P = _Panel()
        P.S = S
        P.slots = np.asarray(grid.values)
        P.inst = np.sort(S['instrument'].unique())
        P.T, P.N = len(P.slots), len(P.inst)
        P.ti = np.searchsorted(P.slots, S['slot'].values)
        P.ci = np.searchsorted(P.inst, S['instrument'].values)
        assert (P.slots[P.ti] == S['slot'].values).all(), 'slot grid mismatch'

        # ---------- 2. features, standardised per slot ----------
        B = base_series(P)
        slot_idx = np.tile(np.arange(16), P.T // 16)
        Z = {{k: np.nan_to_num(zscore(B[k])) for k in FEATURES}}
        present = np.zeros((P.T, P.N), bool)
        present[P.ti, P.ci] = True

        # ---------- 3. linear part (slot-specific weights) ----------
        lin = np.zeros((P.T, P.N))
        for k in FEATURES:
            lin += np.asarray(LINEAR_W[k])[slot_idx][:, None] * Z[k]

        # ---------- 4. tree part (inputs: the same standardised features + slot index) ----------
        rt, rn = np.nonzero(present)
        X = np.empty((len(rt), len(FEATURES) + 1))
        for j, k in enumerate(FEATURES):
            X[:, j] = Z[k][rt, rn]
        X[:, len(FEATURES)] = slot_idx[rt]
        gb = np.full((P.T, P.N), np.nan)
        gb[rt, rn] = predict_trees(X)

        # ---------- 5. blend: standardise each part per slot and add ----------
        lin[~present] = np.nan
        F = np.nan_to_num(zscore(lin)) + np.nan_to_num(zscore(gb))
        F[~present] = np.nan

        # ---------- 6. long format, evaluation window, historical CSI300 pool ----------
        result = pd.DataFrame({{'date': pd.DatetimeIndex(P.slots[rt]), 'instrument': P.inst[rn], 'factor': F[rt, rn]}})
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

    # evaluate in half-year chunks: identical values (each chunk re-reads its own look-back), bounded memory
    outs = []
    cs = pd.Timestamp(start_date)
    last = pd.Timestamp(end_date)
    while cs <= last:
        ce = min(cs + pd.DateOffset(months=6) - pd.Timedelta(seconds=1), last)
        outs.append(compute(cs, ce))
        cs = ce + pd.Timedelta(seconds=1)
    return pd.concat(outs, ignore_index=True)
'''
open(out_path, 'w', encoding='utf-8').write(code)
print('written', out_path, len(code), 'chars;', len(trees), 'trees')
