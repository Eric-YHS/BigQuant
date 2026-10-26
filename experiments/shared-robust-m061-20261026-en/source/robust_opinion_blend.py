"""Pool contemporaneous model opinions around each stock's robust consensus."""

import numpy as np
import pandas as pd


def robust_opinion_blend(base, components):
    keys = ['date', 'instrument']
    columns = ['c_lin', 'c_gb', 'c_clf5', 'c_clf12', 'c_clf25', 'c_book']
    if base.empty or base.duplicated(keys).any() or components.duplicated(keys).any():
        raise ValueError('Robust opinion inputs require a nonempty unique reference and unique components')
    result = base[keys + ['factor']].merge(components[keys + columns], on=keys, how='left', validate='one_to_one')
    available = np.isfinite(result[columns]).all(axis=1)
    opinions = result[columns].to_numpy(dtype=float)
    # Missing model rows retain the original baseline; avoid reductions over all-NaN rows.
    safe = np.where(available.to_numpy()[:, None], opinions, 0.)
    center = np.median(safe, axis=1)
    scale = 1.4826 * np.median(np.abs(safe - center[:, None]), axis=1)
    radius = np.maximum(.5, 1.5 * scale)
    clipped = np.clip(safe, (center - radius)[:, None], (center + radius)[:, None])
    raw = clipped @ np.asarray([.5, 1., 1., 1., 1., .5])
    raw[~available] = np.nan
    def standardize(values):
        values = pd.Series(np.asarray(values, dtype=float))
        for _ in range(2):
            grouped = values.groupby(result.date)
            values = ((values - grouped.transform('mean')) / grouped.transform('std').replace(0, np.nan)).clip(-3, 3)
        return values.to_numpy()
    tree_z = standardize(raw)
    base_z = standardize(result.factor)
    section_available = available.groupby(result.date).transform('any').to_numpy()
    result['factor'] = np.where(section_available, base_z + np.nan_to_num(tree_z), base_z)
    if not np.isfinite(result.factor).all():
        raise ValueError('Robust combined predictions must be finite')
    return result[keys + ['factor']].sort_values(keys).reset_index(drop=True)
