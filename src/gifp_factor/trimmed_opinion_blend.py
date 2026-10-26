"""Pool current cross-sectional head percentiles using the central four opinions."""

import numpy as np
import pandas as pd


def trimmed_opinion_blend(base, components):
    keys = ['date', 'instrument']
    columns = ['c_lin', 'c_gb', 'c_clf5', 'c_clf12', 'c_clf25', 'c_book']
    if base.empty or base.duplicated(keys).any() or components.duplicated(keys).any():
        raise ValueError('Trimmed opinion inputs require a nonempty unique reference and unique components')
    result = base[keys + ['factor']].merge(components[keys + columns], on=keys, how='left', validate='one_to_one')
    values = result[columns].astype(float).where(np.isfinite(result[columns]))
    available = values.notna().all(axis=1)
    grouped = values.groupby(result.date)
    percentiles = (grouped.rank(method='average') - .5) / grouped.transform('count').replace(0, np.nan)
    ordered = np.sort(percentiles.to_numpy(dtype=float), axis=1)
    pooled = ordered[:, 1:5].mean(axis=1)
    pooled[~available.to_numpy()] = np.nan

    def standardize(raw):
        series = pd.Series(np.asarray(raw, dtype=float))
        for _ in range(2):
            sections = series.groupby(result.date)
            series = ((series - sections.transform('mean')) / sections.transform('std').replace(0, np.nan)).clip(-3, 3)
        return series.to_numpy()

    base_z = standardize(result.factor)
    pooled_z = standardize(pooled)
    combined = base_z + np.nan_to_num(pooled_z, nan=0.)
    section_available = available.groupby(result.date).transform('any').to_numpy()
    final_z = standardize(combined)
    result['factor'] = np.where(section_available, final_z, base_z)
    if not np.isfinite(result.factor).all():
        raise ValueError('Trimmed combined predictions must be finite')
    return result[keys + ['factor']].sort_values(keys).reset_index(drop=True)
