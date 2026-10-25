"""Blend mature shared model components with a causal reference factor."""

import numpy as np
import pandas as pd
from .baseline import _bounds


def cross_section_zscore(values, dates):
    series = pd.Series(np.asarray(values, dtype=float))
    dates = pd.Series(pd.to_datetime(dates).to_numpy())
    for _ in range(2):
        groups = series.groupby(dates)
        series = ((series - groups.transform('mean')) / groups.transform('std').replace(0, np.nan)).clip(-3., 3.)
    return series.to_numpy()


def blend_components(base, trees, spec):
    keys = ['date', 'instrument']
    if base.duplicated(keys).any() or trees.duplicated(keys).any():
        raise ValueError('Duplicate component factor keys')
    result = base[keys + ['factor']].merge(trees[keys + ['c_lin', 'c_gb']], on=keys, how='left', validate='one_to_one')
    result[['c_lin', 'c_gb']] = result[['c_lin', 'c_gb']].astype(float)
    base_z = cross_section_zscore(result.factor, result.date)
    eligible = np.isfinite(result.c_lin) & np.isfinite(result.c_gb)
    combined = spec['base'] * base_z + spec['lin'] * result.c_lin + spec['gb'] * result.c_gb
    if 'delta_limit' in spec:
        limit = float(spec['delta_limit']) * (1. - float(spec['base']))
        if not np.isfinite(limit) or limit <= 0:
            raise ValueError('Component influence limit must be finite and positive')
        combined = base_z + np.clip(combined - base_z, -limit, limit)
    result['factor'] = np.where(eligible, combined, base_z)
    weight = spec.get('memory', 0.)
    if not 0 <= weight < 1:
        raise ValueError('Memory weight must be in [0, 1)')
    if weight:
        result = result.sort_values(['instrument', 'date'])
        groups = result.groupby('instrument', sort=False)
        previous = groups.factor.shift(1)
        gap = result.date - groups.date.shift(1)
        mask = gap.eq(pd.Timedelta(minutes=15)) & np.isfinite(previous)
        result.loc[mask, 'factor'] = (1 - weight) * result.loc[mask, 'factor'] + weight * previous[mask]
    return result[keys + ['factor']].sort_values(keys).reset_index(drop=True)


def blend_main(base_main, tree_main, datasources, start_date, end_date, spec):
    start, end = _bounds(start_date, end_date)
    base = base_main(datasources, start.normalize(), end)
    trees = tree_main(datasources, start.normalize(), end)
    result = blend_components(base, trees, spec)
    return result.loc[result.date.ge(start) & result.date.le(end)].reset_index(drop=True)
