"""Assemble mature full-model components on the official reference grid."""

import numpy as np
import pandas as pd

from .baseline import _bounds


def zscore_by_date(values,dates):
    """Match the original zr ensemble's two-pass Pandas standardization."""
    values = pd.Series(np.asarray(values,dtype=float))
    dates = pd.Series(pd.to_datetime(dates).to_numpy())
    for _ in range(2):
        grouped = values.groupby(dates)
        values = ((values-grouped.transform('mean'))/
                  grouped.transform('std').replace(0,np.nan)).clip(-3.,3.)
    return values.to_numpy()


def blend_components(base,trees,spec):
    keys = ['date','instrument']
    if base.empty or base.duplicated(keys).any() or trees.duplicated(keys).any():
        raise ValueError('Expected a nonempty unique reference grid and unique components')
    if not np.isfinite(pd.to_numeric(base.factor,errors='coerce')).all():
        raise ValueError('Reference factor must be finite')
    component_weights = spec['component_weights']
    columns = ['c_'+key for key in component_weights]
    if any(not np.isfinite(value) for value in component_weights.values()):
        raise ValueError('Component weights must be finite')
    result = base[keys+['factor']].merge(trees[keys+columns],how='left',on=keys,validate='one_to_one')
    result[columns] = result[columns].astype(float)
    active = [key for key,value in component_weights.items() if value != 0]
    if not active:
        raise ValueError('At least one tree component is required')
    eligible = np.isfinite(result[['c_'+key for key in active]]).all(axis=1)
    raw = np.zeros(len(result),dtype=float)
    for key in active:
        raw += component_weights[key]*result['c_'+key].to_numpy()
    raw[~eligible] = np.nan
    tree_z = zscore_by_date(raw,result.date)
    base_z = zscore_by_date(result.factor,result.date)
    base_weight,tree_weight = float(spec['base_weight']),float(spec['tree_weight'])
    if not np.isfinite([base_weight,tree_weight]).all():
        raise ValueError('Blend weights must be finite')
    # Missing child values contribute neutral zero, as in the original ensemble.
    # Before a model is available, retain the complete reference factor.
    combined = base_weight*base_z+tree_weight*np.nan_to_num(tree_z,nan=0.)
    available_section = pd.Series(eligible.to_numpy()).groupby(result.date.reset_index(drop=True)).transform('any').to_numpy()
    result['factor'] = np.where(available_section,combined,base_z)
    result['_model_available'] = available_section
    memory = float(spec.get('memory',0.))
    if not 0 <= memory < 1:
        raise ValueError('Memory must be in [0,1)')
    if memory:
        result = result.sort_values(['instrument','date'])
        grouped = result.groupby('instrument',sort=False)
        previous = grouped.factor.shift(1)
        gap = result.date-grouped.date.shift(1)
        use = (gap.eq(pd.Timedelta(minutes=15)) & np.isfinite(previous)
               & result['_model_available'] & grouped['_model_available'].shift(1).eq(True))
        result.loc[use,'factor'] = (1-memory)*result.loc[use,'factor']+memory*previous[use]
    if not np.isfinite(result.factor).all():
        raise ValueError('Assembled factor contains invalid values')
    return result[keys+['factor']].sort_values(keys).reset_index(drop=True)


def blend_main(base_main,tree_main,datasources,start_date,end_date,spec):
    start,end = _bounds(start_date,end_date)
    base = base_main(datasources,start.normalize(),end)
    trees = tree_main(datasources,start.normalize(),end)
    result = blend_components(base,trees,spec)
    return result.loc[result.date.ge(start) & result.date.le(end)].reset_index(drop=True)
