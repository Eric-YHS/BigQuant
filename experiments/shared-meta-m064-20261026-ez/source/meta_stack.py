"""Causal annual tree stacking of contemporaneous parent model opinions."""

import numpy as np
import pandas as pd


def meta_stack_inputs(base, components):
    keys = ['date', 'instrument']
    heads = ['c_lin', 'c_gb', 'c_clf5', 'c_clf12', 'c_clf25', 'c_book']
    if base.empty or base.duplicated(keys).any() or components.duplicated(keys).any():
        raise ValueError('Meta inputs require nonempty unique base keys and unique component keys')
    if not np.isfinite(base.factor.to_numpy(dtype=float)).all():
        raise ValueError('Meta reference factors must be finite')
    result = base[keys + ['factor']].merge(components[keys + heads], on=keys, how='left', validate='one_to_one')
    values = pd.Series(result.factor.to_numpy(dtype=float))
    for _ in range(2):
        sections = values.groupby(result.date)
        values = ((values - sections.transform('mean')) / sections.transform('std').replace(0, np.nan)).clip(-3, 3)
    result['base_z'] = values.to_numpy()
    result[heads + ['base_z']] = result[heads + ['base_z']].astype(np.float32)
    return result[keys + heads + ['base_z']].sort_values(keys).reset_index(drop=True)


def meta_stack_blend(base, components, fallback, model):
    keys = ['date', 'instrument']
    features = ['c_lin', 'c_gb', 'c_clf5', 'c_clf12', 'c_clf25', 'c_book', 'base_z']
    if model['features'] != features or [r['seal'] for r in model['seals']] != [2024, 2025, 2026]:
        raise ValueError('Use the fixed seven-input three-seal meta model')
    inputs = meta_stack_inputs(base, components)
    result = fallback[keys + ['factor']].merge(inputs, on=keys, how='left', validate='one_to_one')
    if len(result) != len(base) or result.duplicated(keys).any():
        raise ValueError('Meta fallback must retain the complete parent key grid')
    x = result[features].to_numpy(dtype=np.float32)
    eligible = np.isfinite(x).all(axis=1)
    chosen = np.full(len(result), -1, dtype=np.int32)
    for entry in model['seals']:
        chosen[result.date.ge(pd.Timestamp(entry['available_from'])).to_numpy()] = entry['seal']
    raw = np.full(len(result), np.nan)
    for entry in model['seals']:
        rows = np.flatnonzero(eligible & (chosen == entry['seal']))
        if not len(rows): continue
        values = x[rows]; prediction = np.zeros(len(rows), dtype=float)
        for tree in entry['trees']:
            if not tree['feat']:
                prediction += tree['leaf'][0]; continue
            feat = np.asarray(tree['feat'], dtype=np.int32); threshold = np.asarray(tree['thr'], dtype=float)
            left = np.asarray(tree['left'], dtype=np.int32); right = np.asarray(tree['right'], dtype=np.int32)
            leaves = np.asarray(tree['leaf'], dtype=float); nodes = np.zeros(len(rows), dtype=np.int32)
            while True:
                active = np.flatnonzero(nodes >= 0)
                if not len(active): break
                at = nodes[active]
                nodes[active] = np.where(values[active, feat[at]] <= threshold[at], left[at], right[at])
            prediction += leaves[~nodes]
        raw[rows] = prediction
    normalized = pd.Series(raw)
    for _ in range(2):
        sections = normalized.groupby(result.date)
        normalized = ((normalized - sections.transform('mean')) / sections.transform('std').replace(0, np.nan)).clip(-3, 3)
    replace = np.isfinite(normalized.to_numpy()) & eligible & (chosen >= 0)
    result.loc[replace, 'factor'] = normalized.to_numpy()[replace]
    if not np.isfinite(result.factor.to_numpy(dtype=float)).all():
        raise ValueError('Meta final factors must be finite')
    return result[keys + ['factor']].sort_values(keys).reset_index(drop=True)
