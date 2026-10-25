"""Use agreement between two model corrections to bound changes to the baseline."""

import numpy as np
import pandas as pd

from .baseline import _bounds
from .team_tree import cross_section_zscore


def consensus_components(base, trees, spec):
    """Retain the smaller correction only when linear and tree models agree."""
    weight = float(spec['tree_weight'])
    limit = float(spec['delta_limit'])
    if not np.isfinite(weight) or not 0 < weight <= 1:
        raise ValueError('Tree weight must be finite and in (0, 1]')
    if not np.isfinite(limit) or limit <= 0:
        raise ValueError('Consensus influence limit must be finite and positive')
    keys = ['date', 'instrument']
    if base.duplicated(keys).any() or trees.duplicated(keys).any():
        raise ValueError('Duplicate component factor keys')
    result = base[keys + ['factor']].merge(
        trees[keys + ['c_lin', 'c_gb']], on=keys, how='left', validate='one_to_one')
    result[['c_lin', 'c_gb']] = result[['c_lin', 'c_gb']].astype(float)
    reference = cross_section_zscore(result.factor, result.date)
    linear_delta = weight * (result.c_lin.to_numpy() - reference)
    tree_delta = weight * (result.c_gb.to_numpy() - reference)
    available = np.isfinite(linear_delta) & np.isfinite(tree_delta)
    agreement = available & (np.sign(linear_delta) == np.sign(tree_delta))
    correction = np.where(
        agreement,
        np.sign(tree_delta) * np.minimum(np.abs(linear_delta), np.abs(tree_delta)),
        0.)
    result['factor'] = reference + np.clip(correction, -limit, limit)
    return result[keys + ['factor']].sort_values(keys).reset_index(drop=True)


def consensus_main(base_main, tree_main, datasources, start_date, end_date, spec):
    start, end = _bounds(start_date, end_date)
    base = base_main(datasources, start.normalize(), end)
    trees = tree_main(datasources, start.normalize(), end)
    result = consensus_components(base, trees, spec)
    return result.loc[result.date.ge(start) & result.date.le(end)].reset_index(drop=True)
