"""Evaluate sealed refits within the mature full-v3 feature computation."""

import numpy as np
import pandas as pd

from .baseline import _bounds


def load_refit_payload(payload):
    import base64
    import json
    import zlib
    return json.loads(zlib.decompress(base64.b64decode(payload)))


def normalize_refit_storage(frame):
    keep64 = {'a','c','c_slot','o','hi','lo','pc','adj_slot','c_m1','c_m3','c_m5','c_m10',
              'a_l5','a_f5','buy_a','sell_a','mid_first','mid_last','max_size','buy_l5',
              'sell_l5','a_l2','v_l2'} | {f'cl{k}' for k in range(11)} | {
                  f'am{k}' for k in range(5)} | {f'bs{k}' for k in range(3)}
    result = frame.copy()
    for name in result:
        if result[name].dtype == np.dtype('float64') and name not in keep64:
            result[name] = result[name].astype('float32')
    return result


def fragmentation_feature(dn_l5, a_l5, dn, a):
    values = np.broadcast_arrays(*[np.asarray(value, dtype=np.float64) for value in (dn_l5, a_l5, dn, a)])
    valid = np.logical_and.reduce([np.isfinite(value) & (value > 0) for value in values])
    result = np.full(values[0].shape, np.nan, dtype=np.float64)
    with np.errstate(all='ignore'):
        result[valid] = (np.log(values[0][valid])-np.log(values[1][valid])
                         -np.log(values[2][valid])+np.log(values[3][valid]))
    result[~np.isfinite(result)] = np.nan
    return result.astype(np.float32)


def predict_refit_components(full_x, full_features, features, model, extra_features=None):
    extra_features = extra_features or {}
    if len(set(features)) != len(features) or any(name not in full_features and name not in extra_features for name in features):
        raise ValueError('Refit feature schema is absent from the full feature matrix')
    # Training caches store standardized inputs in float32 before either model.
    values = np.column_stack([extra_features[name] if name in extra_features else full_x[:, full_features.index(name)]
                              for name in features]).astype(np.float32).astype(np.float64)
    slots = np.asarray(full_x[:, len(full_features)], dtype=np.int64)
    if ((slots < 0) | (slots >= 16)).any() or not np.isfinite(values).all():
        raise ValueError('Invalid refit features or sampling slot')
    weights = np.array([model['linear'][name] for name in features], dtype=np.float64).T
    linear = np.einsum('nk,nk->n', values, weights[slots])
    tree_x = np.column_stack((values, slots))
    trees = np.zeros(len(values))
    rows = np.arange(len(values))
    for tree in model['trees']:
        internal = len(tree['feat'])
        if internal == 0:
            trees += tree['leaf'][0]
            continue
        count = internal+len(tree['leaf'])
        feature = np.r_[tree['feat'], np.zeros(len(tree['leaf']), dtype=int)].astype(int)
        threshold = np.r_[tree['thr'], np.full(len(tree['leaf']), np.inf)].astype(float)
        convert = lambda child: child if child >= 0 else internal+~child
        left = np.array([convert(child) for child in tree['left']]+list(range(internal, count)))
        right = np.array([convert(child) for child in tree['right']]+list(range(internal, count)))
        node = np.zeros(len(values), dtype=int)
        for _ in range(internal+1):
            if (node >= internal).all():
                break
            node = np.where(tree_x[rows, feature[node]] <= threshold[node], left[node], right[node])
        if (node < internal).any():
            raise ValueError('Refit tree contains a routing cycle')
        trees += np.asarray(tree['leaf'])[node-internal]
    if not np.isfinite(linear).all() or not np.isfinite(trees).all():
        raise ValueError('Refit prediction contains nonfinite values')
    return linear, trees


def refit_zscore_by_date(values, dates):
    values = pd.Series(np.asarray(values, dtype=float))
    dates = pd.Series(pd.to_datetime(dates).to_numpy())
    for _ in range(2):
        grouped = values.groupby(dates)
        values = ((values-grouped.transform('mean'))/
                  grouped.transform('std').replace(0., np.nan)).clip(-3., 3.)
    return values.to_numpy()


def blend_refit_components(base, components):
    keys = ['date', 'instrument']
    weights = {'lin': .5, 'gb': 1., 'clf5': 1., 'clf12': 1., 'clf25': 1., 'book': .5}
    columns = ['c_'+name for name in weights]+['c_v2lin', 'c_v2gb']
    if base.empty or base.duplicated(keys).any() or components.duplicated(keys).any():
        raise ValueError('Expected a nonempty unique official reference grid')
    result = base[keys+['factor']].merge(components[keys+columns], on=keys, how='left', validate='one_to_one')
    result[columns] = result[columns].astype(float)
    eligible = np.isfinite(result[columns]).all(axis=1)
    full = sum(weight*result['c_'+name].to_numpy() for name, weight in weights.items())
    refit = result.c_v2lin.to_numpy()+result.c_v2gb.to_numpy()
    full[~eligible] = refit[~eligible] = np.nan
    base_z = refit_zscore_by_date(result.factor, result.date)
    value = base_z+np.nan_to_num(refit_zscore_by_date(full, result.date), nan=0.)
    value += 1.5*np.nan_to_num(refit_zscore_by_date(refit, result.date), nan=0.)
    available = pd.Series(eligible.to_numpy()).groupby(result.date.reset_index(drop=True)).transform('any').to_numpy()
    result['factor'] = np.where(available, value, base_z)
    if not np.isfinite(result.factor).all():
        raise ValueError('Refit ensemble contains invalid factor values')
    return result[keys+['factor']].sort_values(keys).reset_index(drop=True)


def refit_main(base_main, component_main, datasources, start_date, end_date):
    start, end = _bounds(start_date, end_date)
    base = base_main(datasources, start.normalize(), end)
    components = component_main(datasources, start.normalize(), end)
    result = blend_refit_components(base, components)
    return result.loc[result.date.ge(start) & result.date.le(end)].reset_index(drop=True)
