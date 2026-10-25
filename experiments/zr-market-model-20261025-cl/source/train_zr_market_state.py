"""Train M045's two raw market-state inputs from fixed causal-v2 arrays in GIFP.

Plan fields: plan_id, script_sha256, market_helper {path,sha256}, baseline_model
{path,sha256}, baseline_trainer {path,sha256}, cache_directory, cache_sha256
(x/y/origins/endpoints/risk_dates), cache_manifest_sha256, state_cache_directory,
datasources {bar1m,instruments}, start='2021-01-01',end='2025-12-31', sql_check
{start,end}, output, optional num_threads. Run --check-sql first, then full run.
All state rows and training arrays remain in GIFP. Output is model parameters
and aggregate provenance only. Existing training arrays are read through mmap.
"""

import argparse
import copy
import gc
import hashlib
import importlib.util
import json
from pathlib import Path
import time

import numpy as np
import pandas as pd


CACHE_ARRAYS = ['x','y','origins','endpoints','risk_dates']


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for block in iter(lambda:handle.read(1024*1024),b''):
            digest.update(block)
    return digest.hexdigest()


def save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True,exist_ok=True)
    temporary = path.with_suffix(path.suffix+'.tmp')
    temporary.write_text(json.dumps(value,indent=2,ensure_ascii=False)+'\n',encoding='utf-8')
    temporary.replace(path)


def module(path, name):
    loader = importlib.util.spec_from_file_location(name,path)
    result = importlib.util.module_from_spec(loader)
    loader.loader.exec_module(result)
    return result


def registered_plan(plan_path):
    plan = json.loads(Path(plan_path).read_text(encoding='utf-8'))
    if sha(__file__) != plan['script_sha256'] or (plan['start'],plan['end']) != ('2021-01-01','2025-12-31'):
        raise ValueError('Register the fixed market-state trainer and original five-year scope')
    for key in ['market_helper','baseline_model','baseline_trainer']:
        if sha(plan[key]['path']) != plan[key]['sha256']:
            raise ValueError('Registered market-state dependency fingerprint mismatch: '+key)
    helper = module(plan['market_helper']['path'],'registered_raw_market_state')
    helper.market_state_sql(plan['datasources']['bar1m'],plan['datasources']['instruments'])
    if plan['datasources']['instruments'] != 'cpt_gifp_2026_instruments':
        raise ValueError('Use the official point-in-time competition pool')
    cache = Path(plan['state_cache_directory'])
    cache.mkdir(parents=True,exist_ok=True)
    context = dict(plan_sha256=sha(plan_path), script_sha256=plan['script_sha256'],
        helper_sha256=plan['market_helper']['sha256'], datasources=plan['datasources'],
        state_sql_sha256=hashlib.sha256(helper.market_state_sql(plan['datasources']['bar1m'],
            plan['datasources']['instruments']).encode()).hexdigest(), start=plan['start'],end=plan['end'])
    manifest = cache/'context.json'
    if manifest.exists() and json.loads(manifest.read_text(encoding='utf-8')) != context:
        raise ValueError('State cache belongs to another registered calculation')
    save(manifest,context)
    return plan,helper,cache,context


def retry(fn):
    from run_platform_validation import recoverable
    attempt = 0
    while True:
        try:
            return fn()
        except Exception as error:
            if not recoverable(error):
                raise
            attempt += 1
            time.sleep(min(30,2**min(attempt,5)))


def check_sql(plan_path, query=None):
    plan,helper,cache,context = registered_plan(plan_path)
    scope = plan['sql_check']
    first,last = pd.Timestamp(scope['start']),pd.Timestamp(scope['end'])
    if not pd.Timestamp(plan['start']) <= first <= last <= pd.Timestamp(plan['end']) or (last-first).days > 7:
        raise ValueError('Register a short SQL check of at most eight calendar days inside scope')
    states = retry(lambda:helper.fetch_market_states(plan['datasources'],first,last,query=query))
    quality = helper.market_state_quality(states)
    target = cache/'short-sql-states.parquet'
    states.to_parquet(target,index=False)
    summary = dict(status='complete',context=context,range=scope,quality=quality,states_sha256=sha(target))
    save(cache/'sql-check.json',summary)
    print(json.dumps(dict(event='market_state_sql_check_complete',quality=quality,states_sha256=summary['states_sha256'])),flush=True)
    return summary


def append_state_inputs(base_x, states, origins):
    if base_x.ndim != 2 or base_x.shape[1] != 74 or len(base_x) != len(origins):
        raise ValueError('Expected the unchanged 73-feature baseline and appended slot index')
    values = np.asarray(states,dtype=np.float32)
    if values.shape != (len(base_x),2) or not np.isfinite(values).all():
        raise ValueError('Expected two finite raw state columns per training origin')
    return np.column_stack((base_x[:,:73],values,base_x[:,73])).astype(np.float32)


def run(plan_path, query=None):
    import lightgbm as lgb
    from threadpoolctl import threadpool_limits
    plan,helper,state_cache,context = registered_plan(plan_path)
    sql_check_path = state_cache/'sql-check.json'
    if not sql_check_path.exists():
        raise ValueError('Complete the registered short --check-sql stage before five-year extraction')
    check = json.loads(sql_check_path.read_text(encoding='utf-8'))
    if (check['status'] != 'complete' or check['context'] != context or check['range'] != plan['sql_check']
            or check['states_sha256'] != sha(state_cache/'short-sql-states.parquet')):
        raise ValueError('Registered SQL-check evidence differs from this training plan')
    baseline = json.loads(Path(plan['baseline_model']['path']).read_text(encoding='utf-8'))
    if (baseline['status'] != 'complete' or len(baseline['features']) != 73
            or [item['seal'] for item in baseline['seals']] != [2024,2025,2026]
            or baseline['params']['objective'] != 'regression' or baseline['num_boost_round'] != 120):
        raise ValueError('Complete the fixed causal 73-feature L2 baseline first')
    trainer = module(plan['baseline_trainer']['path'],'registered_market_state_baseline')
    cache = Path(plan['cache_directory'])
    baseline_manifest = cache/'training_cache_manifest.json'
    if (sha(baseline_manifest) != plan['cache_manifest_sha256']
            or json.loads(baseline_manifest.read_text(encoding='utf-8')) != baseline['provenance']
            or baseline['provenance']['script_sha256'] != plan['baseline_trainer']['sha256']):
        raise ValueError('Baseline training-array provenance differs')
    if set(plan['cache_sha256']) != set(CACHE_ARRAYS) or any(
            sha(cache/(name+'.npy')) != plan['cache_sha256'][name] for name in CACHE_ARRAYS):
        raise ValueError('Baseline training-array fingerprints differ')
    arrays = {name:np.load(cache/(name+'.npy'),mmap_mode='r') for name in CACHE_ARRAYS}
    rows = len(arrays['y'])
    if arrays['x'].shape != (rows,74) or any(arrays[name].shape != (rows,) for name in CACHE_ARRAYS if name != 'x'):
        raise ValueError('Invalid fixed causal training-array shapes')
    state_file = Path(plan['output']).with_suffix('.state.json')
    state = dict(plan_id=plan['plan_id'],status='state_extraction',context=context,months=[],completed_seals=[])
    save(state_file,state)
    manifest_path = state_cache/'states-manifest.json'
    manifest = json.loads(manifest_path.read_text(encoding='utf-8')) if manifest_path.exists() else dict(context=context,months={})
    if manifest['context'] != context:
        raise ValueError('Market-state monthly manifest differs')
    parts = []
    for first in pd.date_range(plan['start'],plan['end'],freq='MS'):
        last = min(first+pd.offsets.MonthEnd(0),pd.Timestamp(plan['end']))
        key = first.strftime('%Y%m')
        target = state_cache/(key+'.parquet')
        if target.exists():
            if key not in manifest['months'] or sha(target) != manifest['months'][key]['sha256']:
                raise ValueError('Unregistered or modified monthly market-state cache')
            frame = helper.validate_market_states(pd.read_parquet(target))
        else:
            frame = retry(lambda:helper.fetch_market_states(plan['datasources'],first,last,query=query))
            quality = helper.market_state_quality(frame)
            temporary = target.with_suffix('.tmp.parquet')
            frame.to_parquet(temporary,index=False)
            temporary.replace(target)
            manifest['months'][key] = dict(sha256=sha(target),quality=quality)
            save(manifest_path,manifest)
        parts.append(frame)
        state['months'].append(dict(month=key,**manifest['months'][key]))
        save(state_file,state)
        print(json.dumps(dict(event='market_state_month_complete',month=key,sections=len(frame))),flush=True)
    states = helper.validate_market_states(pd.concat(parts,ignore_index=True))
    state_values = helper.align_market_states(states,arrays['origins'])
    extended_path = state_cache/'x_market.npy'
    extended = np.lib.format.open_memmap(extended_path,mode='w+',dtype='float32',shape=(rows,76))
    for start in range(0,rows,250000):
        end = min(start+250000,rows)
        extended[start:end] = append_state_inputs(arrays['x'][start:end],state_values[start:end],arrays['origins'][start:end])
    extended.flush()
    provenance = dict(plan_sha256=sha(plan_path),script_sha256=plan['script_sha256'],
        market_helper_sha256=plan['market_helper']['sha256'],baseline_model_sha256=plan['baseline_model']['sha256'],
        baseline_trainer_sha256=plan['baseline_trainer']['sha256'],causal_training=baseline['provenance'],
        cache_sha256=plan['cache_sha256'],cache_manifest_sha256=plan['cache_manifest_sha256'],
        state_context=context,state_manifest_sha256=sha(manifest_path),state_month_quality=state['months'],
        extended_x_sha256=sha(extended_path),raw_state_features=list(helper.STATE_FIELDS),
        state_normalization='raw float32; bypass stock cross-sectional zscore',
        linear_component='original73 copied exactly; both raw state coefficients fixed zero',
        state_lookup='origin timestamp; no label or endpoint used to construct states')
    output = dict(plan_id=plan['plan_id'],status='training',provenance=provenance,
        features=baseline['features']+helper.STATE_FIELDS,params=dict(baseline['params'],num_threads=int(plan.get('num_threads',4))),
        num_boost_round=120,linear_ridge=50.,component_weights=baseline['component_weights'],seals=[])
    with threadpool_limits(limits=1):
        for parent in baseline['seals']:
            cutoff = pd.Timestamp(year=parent['seal'],month=1,day=1)
            mask = trainer.prefix_mask(arrays['origins'],arrays['endpoints'],cutoff)
            if int(mask.sum()) != parent['training_rows'] or not mask.any():
                raise ValueError('Market-state training sample differs from its mature baseline prefix')
            if not (arrays['risk_dates'][mask] < arrays['origins'][mask].astype('datetime64[D]')).all():
                raise ValueError('Market-state training includes noncausal risk controls')
            training = lgb.Dataset(np.asarray(extended[mask]),np.asarray(arrays['y'][mask]),free_raw_data=True)
            fitted = lgb.train(output['params'],training,num_boost_round=120)
            trees = [trainer.flatten(item['tree_structure']) for item in fitted.dump_model()['tree_info']]
            indices = np.flatnonzero(mask)
            selected = np.random.default_rng(7).choice(indices,min(512,len(indices)),replace=False)
            values = np.asarray(extended[selected],dtype=np.float64)
            error = float(np.max(np.abs(fitted.predict(values,raw_score=True)-trainer.predict_trees(values,trees))))
            if not np.isfinite(error) or error > 1e-8 or len(trees) != 120:
                raise ValueError('Market-state tree export must reproduce all 120 LightGBM trees')
            record = copy.deepcopy({key:value for key,value in parent.items() if key not in ['trees','tree_export_max_absolute_difference']})
            record['linear'].update({name:[0.]*16 for name in helper.STATE_FIELDS})
            record.update(trees=trees,tree_export_max_absolute_difference=error)
            output['seals'].append(record)
            save(plan['output'],output)
            state['status'] = 'training'
            state['completed_seals'].append({key:value for key,value in record.items() if key not in ['linear','trees']})
            save(state_file,state)
            print(json.dumps(dict(event='market_state_seal_complete',seal=parent['seal'],training_rows=int(mask.sum()))),flush=True)
            del training,fitted
            gc.collect()
    output['status'] = state['status'] = 'complete'
    save(plan['output'],output)
    save(state_file,state)
    return output


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('plan')
    parser.add_argument('--check-sql',action='store_true')
    arguments = parser.parse_args()
    (check_sql if arguments.check_sql else run)(arguments.plan)
