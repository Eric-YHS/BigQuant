"""Refit the fixed 73-feature model with original clipped residual targets.

Run with a registered JSON plan. Required files: strict M031 Notebook, original
v2 Notebook (feature names only), feat.py and audit_tree_feature_availability.py.
Each source entry is {"path": ..., "sha256": ...}. Required plan fields:
plan_id, script_sha256, start="2021-01-01", end="2025-12-31", datasources
{"bar1m": ..., "exposure": "cpt_gifp_2026_exposure"}, sources keys strict,
v2, features, audit_helper, cache_directory, output. Only the output model JSON
and aggregate state may be synchronized; training arrays stay in GIFP storage.
The authorized risk mapping and two-market-day lag follow the earlier residual
prefix study (docs/ELEVENTH_ROUND.md; residual_prefix_fit_plan.json).
"""

import argparse
import ast
import gc
import hashlib
import importlib.util
import json
from pathlib import Path
import re

import numpy as np
import pandas as pd


STYLES = ['SIZE', 'BETA', 'MOMENTUM', 'RESVOL', 'SIZENL', 'BTOP',
          'LIQUIDTY', 'EARNYILD', 'GROWTH', 'LEVERAGE']
SEALS = [2024, 2025, 2026]
PARAMS = dict(objective='regression', learning_rate=.1, num_leaves=15,
              min_data_in_leaf=5000, feature_fraction=.7, bagging_fraction=.5,
              bagging_freq=1, lambda_l2=20., verbose=-1, seed=7,
              deterministic=True, force_row_wise=True)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
    temporary.replace(path)


def load_module(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def fixed_feature_names(path):
    notebook = json.loads(Path(path).read_text(encoding='utf-8'))
    code = '\n'.join(''.join(cell['source']) for cell in notebook['cells'] if cell['cell_type'] == 'code')
    main = next(node for node in ast.parse(code).body if isinstance(node, ast.FunctionDef) and node.name == 'main')
    candidates = [node for node in main.body if isinstance(node, ast.Assign)
                  and any(isinstance(target, ast.Name) and target.id == 'FEATURES' for target in node.targets)]
    if len(candidates) != 1:
        raise ValueError('Expected one frozen v2 feature list')
    names = ast.literal_eval(candidates[0].value)
    if len(names) != 73 or len(set(names)) != 73 or not all(isinstance(name, str) for name in names):
        raise ValueError('Expected 73 distinct frozen v2 feature names')
    return names


def adjusted_next_slot_labels(prices, slots, instruments):
    """Use the next market day's same slot, requiring both exact observations."""
    slots = pd.DatetimeIndex(slots).as_unit('ns')
    instruments = np.asarray(instruments)
    if len(slots) % 16 or slots.has_duplicates or not slots.is_monotonic_increasing:
        raise ValueError('Expected a complete ordered 16-slot market grid')
    if prices.duplicated(['slot', 'instrument']).any():
        raise ValueError('Duplicate adjusted market price key')
    frame = prices.copy()
    frame['slot'] = pd.to_datetime(frame.slot).dt.as_unit('ns')
    frame['instrument'] = frame.instrument.astype(str)
    ti = slots.get_indexer(frame.slot)
    ci = pd.Index(instruments).get_indexer(frame.instrument)
    keep = (ti >= 0) & (ci >= 0)
    values = np.full((len(slots), len(instruments)), np.nan, dtype=np.float64)
    price = frame.close.to_numpy(dtype=float) * frame.adjust_factor.to_numpy(dtype=float)
    price[~np.isfinite(price) | (price <= 0)] = np.nan
    values[ti[keep], ci[keep]] = price[keep]
    target = np.full_like(values, np.nan)
    with np.errstate(all='ignore'):
        target[:-16] = values[16:] / values[:-16] - 1.
    target[~np.isfinite(target)] = np.nan
    endpoints = np.full(len(slots), np.datetime64('NaT'), dtype='datetime64[ns]')
    endpoints[:-16] = slots.to_numpy()[16:]
    return target, endpoints


def prefix_mask(origins, endpoints, cutoff):
    origins, endpoints = pd.DatetimeIndex(origins), pd.DatetimeIndex(endpoints)
    cutoff = pd.Timestamp(cutoff)
    return ((origins < cutoff) & (endpoints < cutoff) & (endpoints > origins)
            & origins.notna() & endpoints.notna())


def lag_exposures(exposures, days, lag=2):
    if lag != 2:
        raise ValueError('This registered research path uses two market-day risk lag')
    days = pd.DatetimeIndex(days).normalize().unique().sort_values()
    frame = exposures.copy()
    frame['risk_source_date'] = pd.to_datetime(frame.date).dt.normalize()
    frame['instrument'] = frame.instrument.astype(str)
    if frame.duplicated(['risk_source_date', 'instrument']).any():
        raise ValueError('Duplicate risk source key')
    mapping = pd.Series(days[lag:], index=days[:-lag])
    frame['origin_day'] = frame.risk_source_date.map(mapping)
    return frame.dropna(subset=['origin_day']).drop(columns=['date'])


def zscore(matrix):
    matrix = np.asarray(matrix, dtype=np.float64)
    with np.errstate(all='ignore'):
        for iteration in range(2):
            mean = np.nanmean(matrix, axis=-1, keepdims=True)
            std = np.nanstd(matrix, axis=-1, keepdims=True)
            matrix = (matrix-mean) / np.where(std > 0, std, np.nan)
            if iteration == 0:
                matrix = np.clip(matrix, -3., 3.)
    return matrix


def standardized_target(returns):
    """Match fmlib.target followed by resid_many's clipped target passes.

    Retain the original float32 boundary before the two projection-target
    normalization passes. Missing labels remain missing for dated risk fitting.
    """
    values = np.clip(zscore(returns), -3., 3.).astype(np.float32).astype(np.float64)
    valid = np.isfinite(values)
    for _ in range(2):
        zero = np.where(valid, values, 0.)
        count = valid.sum(axis=-1, keepdims=True)
        with np.errstate(all='ignore'):
            mean = zero.sum(axis=-1, keepdims=True)/count
            std = np.sqrt((((zero-mean)*valid)**2).sum(axis=-1, keepdims=True)/count)
            values = (values-mean)/np.where(std > 0, std, np.nan)
        values = np.clip(values, -3., 3.)
        valid = np.isfinite(values)
    return values.astype(np.float32)


def residual_targets(returns, instruments, risk, origin):
    """Original standardized-target projection, using dated authorized controls."""
    origin = pd.Timestamp(origin)
    if not risk.empty and (risk.origin_day.ne(origin.normalize()).any()
                           or not risk.risk_source_date.lt(origin.normalize()).all()):
        raise ValueError('Risk exposures are not dated before the feature origin')
    risk = risk.set_index('instrument').reindex(instruments)
    available = risk.risk_source_date.notna().to_numpy() & risk.industry_level1_code.notna().to_numpy()
    available &= np.isfinite(risk[STYLES].to_numpy(dtype=float)).all(axis=1)
    target = standardized_target(returns)
    valid = available & np.isfinite(target)
    result = np.full(len(instruments), np.nan, dtype=np.float32)
    if valid.sum() < 30:
        return result
    controls = np.column_stack((risk[STYLES].to_numpy(dtype=float)[valid],
        pd.get_dummies(risk.industry_level1_code.astype(str), dtype=float).to_numpy()[valid]))
    y = target[valid]
    weights = np.linalg.solve(controls.T @ controls + 1e-6*np.eye(controls.shape[1]), controls.T @ y)
    result[valid] = (y - controls @ weights).astype(np.float32)
    return result


def pooled_linear(x, y, slots, mask, feature_count):
    weights = np.empty((16, feature_count))
    counts = []
    for slot in range(16):
        selected = mask & (slots == slot)
        if selected.sum() < 30:
            raise ValueError('Insufficient mature rows for a slot-specific model')
        a = np.asarray(x[selected, :feature_count], dtype=np.float64)
        b = np.asarray(y[selected], dtype=np.float64)
        weights[slot] = np.linalg.solve(a.T @ a + 50.*len(a)/300*np.eye(feature_count), a.T @ b)
        counts.append(int(len(a)))
    return weights, counts


def flatten(tree):
    fields = dict(feat=[], thr=[], left=[], right=[], leaf=[])
    def visit(node):
        if 'leaf_value' in node:
            fields['leaf'].append(float(node['leaf_value']))
            return ~ (len(fields['leaf'])-1)
        if node['decision_type'] != '<=':
            raise ValueError('Unsupported categorical or missing-value tree split')
        index = len(fields['feat'])
        fields['feat'].append(int(node['split_feature']))
        fields['thr'].append(float(node['threshold']))
        fields['left'].append(None)
        fields['right'].append(None)
        fields['left'][index] = visit(node['left_child'])
        fields['right'][index] = visit(node['right_child'])
        return index
    visit(tree)
    return fields


def predict_trees(x, trees):
    x = np.asarray(x, dtype=np.float64)
    values = np.zeros(len(x))
    for tree in trees:
        for row, data in enumerate(x):
            node = 0
            if not tree['feat']:
                values[row] += tree['leaf'][0]
                continue
            while node >= 0:
                node = tree['left'][node] if data[tree['feat'][node]] <= tree['thr'][node] else tree['right'][node]
            values[row] += tree['leaf'][~node]
    return values


def reconstruct_panel(frame, spec, audit):
    frame = audit.normalize_training_storage(frame)
    frame['slot'] = pd.to_datetime(frame.slot).dt.as_unit('ns')
    frame['td'] = pd.to_datetime(frame.td).dt.normalize()
    frame['instrument'] = frame.instrument.astype(str)
    if frame.duplicated(['slot', 'instrument']).any():
        raise ValueError('Duplicate strict feature slot')
    days = pd.DatetimeIndex(frame.td.unique()).sort_values()
    grid = pd.DatetimeIndex([day+pd.Timedelta(hours=int(slot[:2]), minutes=int(slot[2:]))
                             for day in days for slot in audit.SLOTS]).as_unit('ns')
    if not pd.DatetimeIndex(frame.slot.unique()).sort_values().equals(grid):
        raise ValueError('Strict feature source has an incomplete market slot grid')
    panel = spec['panel_class']()
    panel.S, panel.slots = frame, grid.to_numpy()
    panel.inst = np.sort(frame.instrument.unique())
    panel.T, panel.N = len(grid), len(panel.inst)
    panel.ti = grid.get_indexer(frame.slot)
    panel.ci = pd.Index(panel.inst).get_indexer(frame.instrument)
    present = np.zeros((panel.T, panel.N), dtype=bool)
    present[panel.ti, panel.ci] = True
    return panel, grid, present


def run(plan_path, query=None):
    import lightgbm as lgb
    from threadpoolctl import threadpool_limits
    plan_file = Path(plan_path)
    plan = json.loads(plan_file.read_text(encoding='utf-8'))
    if plan['start'] != '2021-01-01' or plan['end'] != '2025-12-31' or sha(__file__) != plan['script_sha256']:
        raise ValueError('Register the original construction range and current trainer source')
    for item in plan['sources'].values():
        if sha(item['path']) != item['sha256']:
            raise ValueError('Registered v2 training dependency changed')
    if plan['datasources']['exposure'] != 'cpt_gifp_2026_exposure':
        raise ValueError('Use the previously documented authorized risk mapping')
    bar = plan['datasources']['bar1m']
    if not re.fullmatch(r'[A-Za-z_][A-Za-z0-9_.]*', bar):
        raise ValueError('Invalid authorized market table identifier')
    if query is None:
        import dai
        query = dai.query
    audit = load_module(plan['sources']['audit_helper']['path'], 'v2_audit_helpers')
    factory = load_module(plan['sources']['features']['path'], 'v2_feature_factory')
    spec = audit.embedded_spec(plan['sources']['strict']['path'])
    names = fixed_feature_names(plan['sources']['v2']['path'])
    cache = Path(plan['cache_directory'])
    cache.mkdir(parents=True, exist_ok=True)
    provenance = dict(plan_sha256=sha(plan_file), script_sha256=sha(__file__), sources=plan['sources'],
        features=names, target='next market day same exact slot close*adjust_factor',
        label_endpoint_condition='origin < seal_Jan1 and endpoint < seal_Jan1',
        activation='seal_year_February_1', exposure_table=plan['datasources']['exposure'],
        exposure_lag_market_days=2, original_v2_exposure_lag_market_days=1,
        missing_risk_policy='drop rows lacking dated complete risk controls',
        feature_list_selection='frozen original73 a priori; no data-availability selection',
        target_standardization='original target float32 boundary; both residual normalization passes clipped at 3',
        early_dates='no model before first 2024-02-01; caller supplies frozen causal fallback')
    manifest = cache/'training_cache_manifest.json'
    if manifest.exists() and json.loads(manifest.read_text(encoding='utf-8')) != provenance:
        raise ValueError('Training cache belongs to another registered plan')
    save(manifest, provenance)
    state_path = Path(plan['output']).with_suffix('.state.json')
    state = dict(plan_id=plan['plan_id'], status='building', provenance=provenance, completed_months=[], seals=[])
    save(state_path, state)
    def read(sql, first, last):
        return audit.query_with_retry(query, sql, [str(first), str(last)])
    calendar = read(f'SELECT DISTINCT CAST(date AS DATE) AS day FROM {bar} ORDER BY day',
                    '2021-01-01', '2025-12-31 23:59:59')
    days = pd.DatetimeIndex(pd.to_datetime(calendar.day)).normalize().unique().sort_values()
    exposure = read('SELECT date,instrument,industry_level1_code,'+','.join(STYLES)+' FROM '+plan['datasources']['exposure'],
                    '2021-01-01', '2025-12-31 23:59:59')
    risk = lag_exposures(exposure, days)
    risk_by_day = {day: part for day, part in risk.groupby('origin_day')}
    del exposure, risk
    sql = f"SELECT s.*, i.instrument FROM ({spec['sql'].replace('__BAR__', bar)}) s LEFT JOIN all_instruments i USING (instrument_id)"
    price_sql = f"SELECT b.date AS slot, i.instrument, b.close, b.adjust_factor FROM {bar} b LEFT JOIN all_instruments i USING(instrument_id) WHERE strftime(b.date,'%H%M') IN (" + ','.join(repr(s) for s in audit.SLOTS) + ')'
    ram_cache, chunks = {}, []
    with threadpool_limits(limits=1):
        for first, last in audit.monthly_windows(plan['start'], plan['end']):
            key = first.strftime('%Y%m')
            chunk = cache / (key+'.npz')
            if not chunk.exists():
                frame, _ = audit.window_frame(ram_cache, query, sql, first, last, plan['start'])
                panel, grid, present = reconstruct_panel(frame, spec, audit)
                first_target = int(np.searchsorted(grid.normalize(), first))
                if first > pd.Timestamp(plan['start']) and first_target < 80:
                    raise ValueError('Insufficient trading-slot warmup for frozen v2 features')
                features = factory.base_series(panel)
                if any(name not in features for name in names):
                    raise ValueError('Original 73-feature factory schema changed')
                future_days = days[days > last]
                price_end = future_days[0] if len(future_days) else last
                label_days = days[(days >= first) & (days <= price_end)]
                label_grid = pd.DatetimeIndex([day+pd.Timedelta(hours=int(slot[:2]), minutes=int(slot[2:]))
                    for day in label_days for slot in audit.SLOTS]).as_unit('ns')
                prices = read(price_sql, first.strftime('%Y-%m-%d 00:00:00'), price_end.strftime('%Y-%m-%d 23:59:59'))
                labels, endpoints = adjusted_next_slot_labels(prices, label_grid, panel.inst)
                target_rows = np.flatnonzero((grid.normalize() >= first) & (grid.normalize() <= last))
                ywide = np.full((len(target_rows), panel.N), np.nan, dtype=np.float32)
                for j, row in enumerate(target_rows):
                    date = grid[row]
                    if date.normalize() not in risk_by_day:
                        continue
                    label_row = label_grid.get_indexer([date])[0]
                    ywide[j] = residual_targets(np.where(present[row], labels[label_row], np.nan), panel.inst,
                                               risk_by_day[date.normalize()], date)
                tt, nn = np.nonzero(present[target_rows] & np.isfinite(ywide))
                rr = target_rows[tt]
                x = np.empty((len(tt), 74), dtype=np.float32)
                for k, name in enumerate(names):
                    x[:, k] = np.nan_to_num(zscore(features[name]))[rr, nn]
                x[:, 73] = rr % 16
                origins = grid.to_numpy()[rr]
                endpoint_index = label_grid.get_indexer(pd.DatetimeIndex(origins))
                target = ywide[tt, nn]
                risk_dates_by_slot = np.array([risk_by_day[date.normalize()].risk_source_date.max().to_datetime64()
                    if date.normalize() in risk_by_day else np.datetime64('NaT') for date in grid], dtype='datetime64[ns]')
                risk_dates = risk_dates_by_slot[rr]
                temporary = chunk.with_suffix('.tmp.npz')
                np.savez(temporary, x=x, y=target, origins=origins, endpoints=endpoints[endpoint_index], risk_dates=risk_dates)
                temporary.replace(chunk)
                del frame, panel, features, x, target, labels, prices, ywide
                gc.collect()
            chunks.append(chunk)
            state['completed_months'].append(key)
            save(state_path, state)
            print(json.dumps(dict(event='training_month_complete', month=key)), flush=True)
        total = 0
        for chunk in chunks:
            with np.load(chunk) as values:
                total += len(values['y'])
        x = np.lib.format.open_memmap(cache/'x.npy', mode='w+', dtype='float32', shape=(total, 74))
        arrays = {name: np.lib.format.open_memmap(cache/(name+'.npy'), mode='w+',
                    dtype='float32' if name == 'y' else 'datetime64[ns]', shape=(total,))
                  for name in ['y', 'origins', 'endpoints', 'risk_dates']}
        offset = 0
        for chunk in chunks:
            with np.load(chunk) as values:
                end = offset+len(values['y'])
                x[offset:end] = values['x']
                for name, output in arrays.items():
                    output[offset:end] = values[name]
                offset = end
        output = dict(plan_id=plan['plan_id'], status='training', provenance=provenance, features=names, seals=[],
                      params=dict(PARAMS, num_threads=int(plan.get('num_threads', 4))), num_boost_round=120,
                      linear_ridge=50., component_weights={'lin': 1., 'gb': 1.})
        for year in SEALS:
            cutoff = pd.Timestamp(year=year, month=1, day=1)
            mask = prefix_mask(arrays['origins'], arrays['endpoints'], cutoff)
            if not mask.any() or not (arrays['risk_dates'][mask] < arrays['origins'][mask].astype('datetime64[D]')).all():
                raise ValueError('Empty training prefix or noncausal risk source')
            weights, counts = pooled_linear(x, arrays['y'], x[:, 73], mask, 73)
            training = lgb.Dataset(np.asarray(x[mask]), np.asarray(arrays['y'][mask]), free_raw_data=True)
            model = lgb.train(output['params'], training, num_boost_round=120)
            trees = [flatten(item['tree_structure']) for item in model.dump_model()['tree_info']]
            indices = np.flatnonzero(mask)
            sample = np.random.default_rng(7).choice(indices, min(512, len(indices)), replace=False)
            exported_input = np.asarray(x[sample], dtype=np.float64)
            error = float(np.max(np.abs(model.predict(exported_input, raw_score=True)-predict_trees(exported_input, trees))))
            if not np.isfinite(error) or error > 1e-8:
                raise ValueError('Exported trees do not reproduce LightGBM predictions')
            record = dict(seal=year, cutoff=str(cutoff), available_from=f'{year}-02-01 00:00:00',
                training_rows=int(mask.sum()), slot_training_rows=counts,
                latest_origin=str(pd.Timestamp(arrays['origins'][mask].max())),
                latest_endpoint=str(pd.Timestamp(arrays['endpoints'][mask].max())),
                latest_risk_source=str(pd.Timestamp(arrays['risk_dates'][mask].max())),
                linear={name: weights[:, k].tolist() for k, name in enumerate(names)}, trees=trees,
                tree_export_max_absolute_difference=error)
            output['seals'].append(record)
            save(plan['output'], output)
            state['seals'].append({key: value for key, value in record.items() if key not in ['linear', 'trees']})
            state['status'] = 'training'
            save(state_path, state)
            del model, training
            gc.collect()
    output['status'] = 'complete'
    save(plan['output'], output)
    state['status'] = 'complete'
    save(state_path, state)
    return output


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('plan')
    run(parser.parse_args().plan)
