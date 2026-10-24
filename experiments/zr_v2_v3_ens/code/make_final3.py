"""Generate the single-file STRICT submission factor (v3): sealed-by-year linear + GBDT regression + GBDT classifiers + slow book.

usage: python make_final3.py CONFIG_JSON MODELS_JSON OUT_PY
  CONFIG_JSON : {"tag", "inputs": [K base-series names], "seals": [2024, 2025, 2026],
                 "components": [{"name", "kind": "linear"|"gbdt", "weight"}], "book_weight": float}
  MODELS_JSON : {"<seal>": {"<component>": linear -> {feature: [16 weights]}  |  gbdt -> [ {feat,thr,left,right,leaf}, ... ] }}
Rows whose date has year Y use the model sealed with data strictly before Y (year clamped to the available seals).
"""
import base64
import inspect
import json
import sys
import textwrap
import zlib

sys.path.insert(0, '/home/aiuser/work/agent')
import feat
import panel
import panel3

cfg = json.load(open(sys.argv[1]))
models = json.load(open(sys.argv[2]))
out_path = sys.argv[3]
return_components = len(sys.argv) > 4 and sys.argv[4] == 'components'
seals = [int(s) for s in cfg['seals']]
feats = cfg['inputs']


def fmt(v):
    return float(v)  # full float64 precision: thresholds must reproduce lightgbm routing exactly


def pack_trees(trees):
    slim = [[[int(x) for x in t['feat']], [fmt(x) for x in t['thr']], [int(x) for x in t['left']], [int(x) for x in t['right']],
             [fmt(x) for x in t['leaf']]] for t in trees]
    return base64.b64encode(zlib.compress(json.dumps(slim, separators=(',', ':')).encode(), 9)).decode()


linear_lines, gbdt_lines = [], []
for s in seals:
    for comp in cfg['components']:
        payload = models[str(s)][comp['name']]
        if comp['kind'] == 'linear':
            w = {k: [round(float(x), 6) for x in payload[k]] for k in feats}
            linear_lines.append(f"        ({s}, {comp['name']!r}): {w!r}")
        else:
            gbdt_lines.append(f"        ({s}, {comp['name']!r}): \"{pack_trees(payload)}\"")
LINEAR = ',\n'.join(linear_lines)
GBDT = ',\n'.join(gbdt_lines)
COMPONENTS = [(c['name'], c['kind'], float(c['weight'])) for c in cfg['components']]

sql = panel3.slot_sql4('__BAR__') if cfg.get('sql') == 'v4' else panel3.slot_sql3('__BAR__')
helper_src = ''
for fn in (feat.clean, feat.roll, feat.shift, feat.tod_hist_mean, feat.day_cummean, feat.base_series):
    helper_src += inspect.getsource(fn) + '\n\n'
helper_src = textwrap.indent(helper_src.replace('NAN', 'np.nan'), '    ')

code = f'''def main(datasources, start_date, end_date):
    """15-minute microstructure factor for CSI300 ({cfg['tag']}, strict causal).

    * DAI SQL turns the 1-minute bars + 10-level order book into 15-minute slot statistics.  The 11:30 and 15:00 slots
      are built from bars ending at 11:29 / 14:59 (the 11:30 / 15:00 source bars also hold snapshots after the stamp).
    * {len(feats)} price-pressure / order-flow / book / state features are standardised across stocks at every slot.
    * A slot-specific linear model, a tree-ensemble regressor and three tree-ensemble classifiers (top/bottom 5%, 12%,
      25% of next-day return) are standardised and added to a slow book-pressure term.
    * All parameters are fixed.  A row dated in year Y uses the parameter set fitted only on data before year Y
      (seals {seals}; earlier dates use the first seal, later dates the last), so no parameter sees its own future.
    Every value at slot t uses bars with end time <= t.  Higher factor value = higher expected next-day return.
    """
    import base64
    import json
    import zlib

    import numpy as np
    import pandas as pd
    import dai

    bar1m = datasources["bar1m"]
    LOOKBACK_DAYS = 14
    SLOTS = {panel.SLOTS!r}
    FEATURES = {feats!r}
    SEALS = {seals!r}
    COMPONENTS = {COMPONENTS!r}   # (name, kind, weight)
    BOOK_WEIGHT = {float(cfg['book_weight'])!r}
    LINEAR = {{
{LINEAR}
    }}
    # gradient-boosted trees: base64(zlib(json)) of [[split_feature, threshold, left, right, leaf_value], ...] per tree;
    # child < 0 means leaf index ~child; a split goes left when x <= threshold; the last input column is the slot index
    GBDT = {{
{GBDT}
    }}
    SLOT_SQL = """{sql}"""
    RETURN_COMPONENTS = {return_components!r}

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

    _tree_cache = {{}}

    def load_trees(key):
        """Decode one tree ensemble into absorbing-leaf arrays (internal nodes first, then leaves)."""
        if key not in _tree_cache:
            out = []
            for feat_i, thr, left, right, leaf in json.loads(zlib.decompress(base64.b64decode(GBDT[key]))):
                m = len(feat_i)
                nl = len(leaf)
                f = np.array(list(feat_i) + [0] * nl, dtype=np.int64)
                t = np.array(list(thr) + [np.inf] * nl, dtype=np.float64)
                conv = lambda c: c if c >= 0 else m + ~c
                lf = np.array([conv(c) for c in left] + [m + i for i in range(nl)], dtype=np.int64)
                rt = np.array([conv(c) for c in right] + [m + i for i in range(nl)], dtype=np.int64)
                # tree depth bounds the number of routing steps
                depth = 0
                cur = {{0}} if m > 0 else set()
                while cur:
                    depth += 1
                    cur = {{x for c in cur for x in (lf[c], rt[c]) if x < m}}
                out.append((f, t, lf, rt, np.array(leaf, dtype=np.float64), m, depth + 1))
            _tree_cache[key] = out
        return _tree_cache[key]

    def predict_trees(X, key):
        """Sum of tree outputs for every row of X (numpy only)."""
        out = np.zeros(len(X))
        rows = np.arange(len(X))
        for f, t, lf, rt, leaf, m, depth in load_trees(key):
            if m == 0:
                out += leaf[0]
                continue
            node = np.zeros(len(X), dtype=np.int64)
            for _ in range(depth):
                go_left = X[rows, f[node]] <= t[node]
                node = np.where(go_left, lf[node], rt[node])
            out += leaf[node - m]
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
        slow_book = -roll(B['obi5'], 3)
        present = np.zeros((P.T, P.N), bool)
        present[P.ti, P.ci] = True

        # ---------- 3. components, per parameter seal ----------
        row_year = pd.DatetimeIndex(P.slots).year.values
        row_seal = np.clip(row_year, SEALS[0], SEALS[-1])
        F = np.full((P.T, P.N), np.nan)
        CZ = {{}}
        for sy in np.unique(row_seal):
            R = np.nonzero(row_seal == sy)[0]
            pr = present[R]
            rr, nn = np.nonzero(pr)
            acc = np.zeros((len(R), P.N))
            X = None
            cz = {{}}
            for name, kind, weight in COMPONENTS:
                if kind == 'linear':
                    comp = np.zeros((len(R), P.N))
                    for k in FEATURES:
                        comp += np.asarray(LINEAR[(int(sy), name)][k])[slot_idx[R]][:, None] * Z[k][R]
                else:
                    if X is None:
                        X = np.empty((len(rr), len(FEATURES) + 1))
                        for j, k in enumerate(FEATURES):
                            X[:, j] = Z[k][R][rr, nn]
                        X[:, len(FEATURES)] = slot_idx[R][rr]
                    comp = np.full((len(R), P.N), np.nan)
                    comp[rr, nn] = predict_trees(X, (int(sy), name))
                comp[~pr] = np.nan
                zc = np.nan_to_num(zscore(comp))
                cz[name] = zc
                acc += weight * zc
            if BOOK_WEIGHT:
                bk = slow_book[R].astype(np.float64)
                bk[~pr] = np.nan
                zb = np.nan_to_num(zscore(bk))
                cz['book'] = zb
                acc += BOOK_WEIGHT * zb
            acc[~pr] = np.nan
            F[R] = acc
            for kk, vv in cz.items():
                CZ.setdefault(kk, np.full((P.T, P.N), np.nan))[R] = vv

        # ---------- 4. long format, evaluation window, historical CSI300 pool ----------
        tt, nn = np.nonzero(present)
        result = pd.DataFrame({{'date': pd.DatetimeIndex(P.slots[tt]), 'instrument': P.inst[nn], 'factor': F[tt, nn]}})
        if RETURN_COMPONENTS:
            for kk, vv in CZ.items():
                result['c_' + kk] = vv[tt, nn]
        result = result[(result['date'] >= pd.to_datetime(start_date)) & (result['date'] <= pd.to_datetime(end_date))]
        stk_pool = dai.query(
            "SELECT date, instrument FROM cpt_gifp_2026_instruments",
            filters={{'date': [start_date, end_date]}},
        ).df()
        stk_pool['instrument'] = stk_pool['instrument'].astype(str)
        result = pd.merge(result, stk_pool, how='inner', on=['date', 'instrument'])
        result = result.replace([np.inf, -np.inf], np.nan).dropna(subset=['factor'])
        result = result.drop_duplicates(['date', 'instrument'])
        return (result if RETURN_COMPONENTS else result[['date', 'instrument', 'factor']]).reset_index(drop=True)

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
print('written', out_path, len(code), 'chars; seals', seals, 'components', [c[0] for c in COMPONENTS])
