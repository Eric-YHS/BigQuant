"""Append a cell that grows a second, independent model inside the submission run.

The frozen ensemble is trained on data that ends before 2024, so its newest information is
years old. This cell captures the standardised feature panel that the pipeline already
computes, fits one gradient-boosted model on everything up to the cut-off, predicts the part
of the window after it, and blends the fresh ranking into the frozen one with a modest weight.

Every step is wrapped: if anything fails (missing module, empty panel, merge mismatch) the
cell returns the frozen factor unchanged, so a broken run can never score worse than W046.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

CELL = '''# --- expanding-window fresh head, fail-safe (appended cell) ---
import numpy as _fh_np
import pandas as _fh_pd

FRESH_CUTOFF = __CUTOFF__
FRESH_WEIGHT = __WEIGHT__
FRESH_ROUNDS = __ROUNDS__
FRESH_LEAVES = __LEAVES__
_fh_frames = []
_fh_original_prepare = prepare_slot_features


def _fh_prepare(raw, days):
    out = _fh_original_prepare(raw, days)
    try:
        block = out[['date', 'instrument'] + list(FEATURES)].copy()
        for name in FEATURES:
            block[name] = block[name].astype(_fh_np.float32)
        _fh_frames.append(block)
    except Exception as exc:
        print('FRESH_CAPTURE_SKIP %r' % (exc,))
    return out


prepare_slot_features = _fh_prepare
_fh_inner_main = main


def _fh_section_z(values, dates):
    frame = _fh_pd.DataFrame({'v': _fh_np.asarray(values, dtype=float),
                              'd': _fh_np.asarray(dates)})
    grouped = frame.groupby('d')['v']
    mean = grouped.transform('mean')
    std = grouped.transform('std').replace(0, _fh_np.nan)
    return ((frame['v'] - mean) / std).to_numpy()


def _fh_build():
    import dai as _fh_dai
    feats = _fh_pd.concat(_fh_frames, ignore_index=True)
    feats = feats.drop_duplicates(['date', 'instrument'])
    feats['date'] = _fh_pd.to_datetime(feats['date'])
    feats['instrument'] = feats['instrument'].astype(str)
    lo, hi = feats['date'].min(), feats['date'].max()
    slots = ",".join("'%s'" % s for s in SLOT_TIMES)
    query = ("SELECT date, instrument, return_rate FROM cpt_gifp_2026_return "
             "WHERE strftime(date,'%H%M') IN (" + slots + ")")
    label = _fh_dai.query(query, filters={'date': [str(lo)[:10], str(hi)[:10]]}).df()
    label['date'] = _fh_pd.to_datetime(label['date'])
    label['instrument'] = label['instrument'].astype(str)
    frame = feats.merge(label[['date', 'instrument', 'return_rate']],
                        on=['date', 'instrument'], how='inner')
    del feats
    frame = frame.loc[_fh_np.isfinite(frame['return_rate'].to_numpy(float))]
    if len(frame) < 50000:
        raise ValueError('Fresh panel too small: %d' % len(frame))
    frame['y'] = _fh_section_z(frame['return_rate'].to_numpy(float), frame['date'])
    frame['y'] = frame['y'].clip(-3.0, 3.0)
    return frame, lo, hi


def _fh_fit(frame, cutoff):
    from sklearn.ensemble import HistGradientBoostingRegressor
    columns = list(FEATURES)
    train = frame.loc[frame['date'].le(cutoff)]
    if len(train) < 30000:
        raise ValueError('Fresh training block too small: %d' % len(train))
    model = HistGradientBoostingRegressor(
        max_iter=int(FRESH_ROUNDS), learning_rate=0.08, max_leaf_nodes=int(FRESH_LEAVES),
        l2_regularization=1.0, min_samples_leaf=200, early_stopping=False,
        random_state=7)
    model.fit(train[columns].to_numpy(dtype=_fh_np.float32), train['y'].to_numpy(float))
    print('FRESH_FIT rows=%d cutoff=%s' % (len(train), str(cutoff)[:10]))
    return model, columns


def main(datasources, start_date, end_date):
    result = _fh_inner_main(datasources, start_date, end_date)
    try:
        if not _fh_frames:
            raise ValueError('No feature block captured')
        frame, lo, hi = _fh_build()
        cutoff = _fh_pd.Timestamp(FRESH_CUTOFF)
        model, columns = _fh_fit(frame, cutoff)
        test = frame.loc[frame['date'].gt(cutoff)]
        if test.empty:
            raise ValueError('Fresh test block empty')
        score = model.predict(test[columns].to_numpy(dtype=_fh_np.float32))
        fresh = test[['date', 'instrument']].copy()
        fresh['fresh'] = _fh_section_z(score, test['date'])
        out = result[['date', 'instrument', 'factor']].copy()
        out['date'] = _fh_pd.to_datetime(out['date'])
        out['instrument'] = out['instrument'].astype(str)
        out = out.merge(fresh, on=['date', 'instrument'], how='left')
        covered = out['fresh'].notna()
        if int(covered.sum()) < 10000:
            raise ValueError('Fresh coverage too thin: %d' % int(covered.sum()))
        base = _fh_section_z(out['factor'].to_numpy(float), out['date'])
        mix = _fh_np.where(covered.to_numpy(),
                           (1.0 - float(FRESH_WEIGHT)) * base
                           + float(FRESH_WEIGHT) * _fh_np.nan_to_num(out['fresh'].to_numpy(float)),
                           base)
        out['factor'] = _fh_section_z(mix, out['date'])
        out = out.sort_values(['date', 'instrument'], kind='mergesort').reset_index(drop=True)
        print('FRESH_BLEND weight=%.2f covered=%d rows=%d max=%.4f'
              % (float(FRESH_WEIGHT), int(covered.sum()), len(out),
                 float(out['factor'].abs().max())))
        return out[['date', 'instrument', 'factor']]
    except Exception as exc:
        print('FRESH_SKIP %r' % (exc,))
        return result
'''

MARK = "expanding-window fresh head"


def main(src: str, dst: str, cutoff: str = "2024-12-31", weight: float = 0.35,
         rounds: int = 60, leaves: int = 31) -> None:
    nb = json.loads(Path(src).read_text(encoding="utf-8"))
    for c in nb["cells"]:
        if MARK in "".join(c["source"]):
            raise SystemExit("cell already present")
    body = (CELL.replace("__CUTOFF__", repr(str(cutoff)))
                .replace("__WEIGHT__", repr(float(weight)))
                .replace("__ROUNDS__", str(int(rounds)))
                .replace("__LEAVES__", str(int(leaves))))
    nb["cells"].append({"cell_type": "code", "execution_count": None,
                        "id": "freshhead", "metadata": {}, "outputs": [],
                        "source": body.splitlines(keepends=True)})
    Path(dst).parent.mkdir(parents=True, exist_ok=True)
    Path(dst).write_text(json.dumps(nb, ensure_ascii=False), encoding="utf-8")
    print("wrote", dst, "cells", len(nb["cells"]),
          "code cells", sum(1 for c in nb["cells"] if c["cell_type"] == "code"))


if __name__ == "__main__":
    argv = sys.argv
    main(argv[1], argv[2],
         cutoff=argv[3] if len(argv) > 3 else "2024-12-31",
         weight=float(argv[4]) if len(argv) > 4 else 0.35,
         rounds=int(argv[5]) if len(argv) > 5 else 60,
         leaves=int(argv[6]) if len(argv) > 6 else 31)
