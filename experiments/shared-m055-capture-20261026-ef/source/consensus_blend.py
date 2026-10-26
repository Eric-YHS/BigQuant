"""Combine contemporaneous model opinions with cross-sectional consensus gates."""

import numpy as np
import pandas as pd


def consensus_blend(base, components, spec):
    keys = ['date', 'instrument']
    if base.duplicated(keys).any() or components.duplicated(keys).any():
        raise ValueError('Model inputs require unique date and instrument keys')
    columns = ['c_lin', 'c_gb', 'c_clf5', 'c_clf12', 'c_clf25', 'c_book']
    result = base[keys + ['factor']].merge(components[keys + columns], on=keys, how='left', validate='one_to_one')
    available = np.isfinite(result[columns]).all(axis=1)
    weights = spec.get('weights', [.5, 1., 1., 1., 1., .5])
    if len(weights) != 6 or not np.isfinite(weights).all():
        raise ValueError('Register six finite component weights')
    raw = np.zeros(len(result))
    for column, weight in zip(columns, weights):
        raw += weight * result[column].to_numpy()
    mode = spec['mode']
    if mode == 'consensus':
        opinions = result[['c_gb', 'c_clf5', 'c_clf12', 'c_clf25']].to_numpy()
        agreement = np.abs(np.sign(opinions).mean(axis=1))
        raw *= 1. - spec['strength'] + spec['strength'] * agreement
    elif mode == 'bounded_heads':
        raw = np.zeros(len(result))
        for column, weight in zip(columns, weights):
            raw += weight * np.tanh(result[column].to_numpy() / spec['scale'])
    elif mode != 'linear':
        raise ValueError('Unknown model combination algorithm')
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
    result['factor'] = np.where(section_available, spec.get('base_weight', 1.) * base_z + np.nan_to_num(tree_z), base_z)
    result['_model_available'] = section_available
    memory = float(spec.get('memory', 0.))
    if not 0 <= memory < 1:
        raise ValueError('Memory must lie in [0, 1)')
    if memory:
        result = result.sort_values(['instrument', 'date'])
        previous = result.groupby('instrument', sort=False).factor.shift()
        gap = result.date - result.groupby('instrument', sort=False).date.shift()
        previous_available = result.groupby('instrument', sort=False)._model_available.shift()
        use = gap.eq(pd.Timedelta(minutes=15)) & previous.notna() & result._model_available & previous_available.eq(True)
        result.loc[use, 'factor'] = (1 - memory) * result.loc[use, 'factor'] + memory * previous[use]
    if not np.isfinite(result.factor).all():
        raise ValueError('Combined predictions must be finite')
    return result[keys + ['factor']].sort_values(keys).reset_index(drop=True)
