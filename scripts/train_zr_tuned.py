"""Capacity probe: the registered 135-feature heads refit with a wider tree (leaves 31, rounds 200)."""

import argparse
import gc
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import time

import numpy as np
import pandas as pd


PARAMS=dict(objective='regression',learning_rate=.06,num_leaves=31,min_data_in_leaf=2000,
    feature_fraction=.7,bagging_fraction=.5,bagging_freq=1,lambda_l2=10.,verbose=-1,
    seed=7,deterministic=True,force_row_wise=True)
ROUNDS=200
THREADS=4
HEADS=('gb','clf5','clf12','clf25')
WEIGHTS=dict(lin=.5,gb=1.,clf5=1.,clf12=1.,clf25=1.,book=.5)


def sha(path):
    result=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda:stream.read(1024*1024),b''):result.update(chunk)
    return result.hexdigest()


def save(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temporary=path.with_suffix(path.suffix+'.tmp')
    temporary.write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    temporary.replace(path)


def load_module(path,name):
    spec=importlib.util.spec_from_file_location(name,path)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    return module


def mature_window(origins,endpoints,risk_dates,year,history_window):
    if history_window not in {'all_history','24months'}:
        raise ValueError('Register the fixed training-window comparison')
    cutoff=pd.Timestamp(year=year,month=1,day=1)
    start=pd.Timestamp('2021-01-01') if history_window=='all_history' else cutoff-pd.DateOffset(months=24)
    origins=np.asarray(origins,dtype='datetime64[ns]')
    endpoints=np.asarray(endpoints,dtype='datetime64[ns]')
    risk_dates=np.asarray(risk_dates,dtype='datetime64[ns]')
    if origins.ndim!=1 or endpoints.shape!=origins.shape or risk_dates.shape!=origins.shape:
        raise ValueError('Dated training arrays do not align')
    if np.isnat(origins).any() or np.isnat(endpoints).any() or np.isnat(risk_dates).any():
        raise ValueError('Dated training arrays contain unavailable timestamps')
    if not (endpoints>origins).all() or not (risk_dates<origins.astype('datetime64[D]')).all():
        raise ValueError('Training label endpoint or risk source is noncausal')
    mask=(origins>=start.to_datetime64())&(origins<cutoff.to_datetime64())&(endpoints<cutoff.to_datetime64())
    if not mask.any():raise ValueError('The mature training window is empty')
    return mask,start,cutoff


def verify_cache(plan):
    cache=Path(plan['cache_directory']);manifest_path=cache/'manifest.json'
    if sha(manifest_path)!=plan['cache_manifest_sha256']:
        raise ValueError('Registered keyed training cache manifest differs')
    manifest=json.loads(manifest_path.read_text(encoding='utf-8'))
    if manifest['status']!='complete' or len(manifest['months'])!=60 or manifest['rows']<=0:
        raise ValueError('Complete all sixty original training-cache months')
    context=manifest['context'];features=context['features']
    if len(features)!=135 or len(set(features))!=135 or context['exposure_lag_market_days']!=2:
        raise ValueError('Require the fixed135 features and two-market-day risk lag')
    if context['target_pool']!='official PIT pool at origin' or context['feature_pool']!='raw observed source universe':
        raise ValueError('Feature normalization or dated training universe differs')
    if context['plan_sha256']!=sha(plan['cache_plan']['path']) or context['script_sha256']!=sha(plan['cache_builder']['path']):
        raise ValueError('Keyed cache source registration differs')
    for item in [plan['cache_plan'],plan['cache_builder'],plan['causal_trainer']]:
        if sha(item['path'])!=item['sha256']:raise ValueError('Registered causal training dependency differs')
    arrays={}
    for name,item in manifest['files'].items():
        path=cache/item['path']
        if Path(item['path']).name!=item['path'] or sha(path)!=item['sha256']:
            raise ValueError('Registered cache array differs: '+name)
        array=np.load(path,mmap_mode='r')
        if list(array.shape)!=item['shape'] or str(array.dtype)!=item['dtype'] or len(array)!=manifest['rows']:
            raise ValueError('Training array shape or dtype differs: '+name)
        arrays[name]=array
    if set(arrays)!={'x','y','origins','endpoints','risk_dates','instrument','instrument_id','cls5','cls12','cls25'}:
        raise ValueError('Require all explicitly keyed feature and label arrays')
    if arrays['x'].shape!=(manifest['rows'],136) or arrays['x'].dtype!=np.dtype('float32'):
        raise ValueError('Expected135 float32 inputs and the sampling slot')
    helper=load_module(plan['cache_builder']['path'],'full135_keyed_cache_validation')
    if helper.keyed_hash(arrays['origins'],arrays['instrument_id'])!=manifest['row_key_sha256']:
        raise ValueError('Explicit training-row identity differs')
    return manifest,arrays


def fit_head(x,y,indices,params,causal,num_boost_round=None):
    num_boost_round=ROUNDS if num_boost_round is None else num_boost_round
    import lightgbm as lgb
    indices=np.asarray(indices)
    values=np.asarray(x[indices],dtype=np.float32)
    target=np.asarray(y[indices],dtype=np.float32)
    if not len(indices) or not np.isfinite(values).all() or not np.isfinite(target).all():
        raise ValueError('Model fit needs finite registered feature and target rows')
    if params['objective']=='binary' and set(np.unique(target))!={0.,1.}:
        raise ValueError('Tail classifiers require both explicit binary classes')
    dataset=lgb.Dataset(values,target,free_raw_data=True)
    model=lgb.train(params,dataset,num_boost_round=num_boost_round)
    trees=[causal.flatten(item['tree_structure']) for item in model.dump_model()['tree_info']]
    if len(trees)!=num_boost_round:
        raise ValueError('The model did not fit the registered number of trees')
    sample=np.random.default_rng(7).choice(len(indices),min(512,len(indices)),replace=False)
    inputs=np.asarray(values[sample],dtype=np.float64)
    difference=float(np.max(np.abs(model.predict(inputs,raw_score=True)-causal.predict_trees(inputs,trees))))
    if not np.isfinite(difference) or difference>=1e-8:
        raise ValueError('Exported raw model predictions differ from LightGBM')
    del model,dataset,values,target
    gc.collect()
    return trees,difference


def run(plan_path):
    import psutil
    from threadpoolctl import threadpool_limits
    plan_path=Path(plan_path);plan=json.loads(plan_path.read_text(encoding='utf-8'))
    global PARAMS,ROUNDS
    overrides=dict(plan.get('params') or {})
    unknown=set(overrides)-set(PARAMS)
    if unknown:raise ValueError('Unregistered hyperparameter keys: '+repr(sorted(unknown)))
    PARAMS=dict(PARAMS,**overrides)
    per_seal={int(k):dict(v) for k,v in (plan.get('seal_params') or {}).items()}
    ROUNDS=int(plan.get('num_boost_round',ROUNDS))
    for year, values in per_seal.items():
        unknown=set(values)-set(PARAMS)
        if unknown:raise ValueError('Unregistered per-seal hyperparameter keys: '+repr(sorted(unknown)))
    if sha(__file__)!=plan['script_sha256'] or plan.get('num_threads')!=THREADS:
        raise ValueError('Register the capacity trainer and its four-thread resource plan')
    if plan['history_window'] not in {'all_history','24months'}:
        raise ValueError('Unregistered history-window experiment')
    state_path=Path(plan['output']).with_suffix('.state.json')
    if state_path.exists():
        previous=json.loads(state_path.read_text(encoding='utf-8'))
        if previous['plan_sha256']!=sha(plan_path):raise ValueError('Existing model training belongs to another plan')
        if previous['status']=='complete':return
        if psutil.pid_exists(previous['pid']) and abs(psutil.Process(previous['pid']).create_time()-previous['process_created'])<.01:
            raise ValueError('This fixed model training is already alive')
        raise ValueError('Review incomplete model training before replacing its evidence')
    manifest,arrays=verify_cache(plan)
    causal=load_module(plan['causal_trainer']['path'],'full135_registered_tree_math')
    provenance=dict(plan_sha256=sha(plan_path),script_sha256=sha(__file__),
        cache_manifest_sha256=plan['cache_manifest_sha256'],cache_context=manifest['context'],
        cache_files=manifest['files'],row_key_sha256=manifest['row_key_sha256'],
        cache_plan=plan['cache_plan'],cache_builder=plan['cache_builder'],causal_trainer=plan['causal_trainer'],
        history_window=plan['history_window'],activation='seal_year_February_1',
        inference_inputs='135 ordered float32 zscores plus slot; classifier outputs are raw logits')
    output=dict(plan_id=plan['plan_id'],status='training',provenance=provenance,
        features=manifest['context']['features'],params=dict(PARAMS,num_threads=THREADS),
        num_boost_round=ROUNDS,linear_ridge=50.,component_weights=WEIGHTS,
        history_window=plan['history_window'],seals=[])
    state=dict(plan_id=plan['plan_id'],plan_sha256=sha(plan_path),status='training',pid=os.getpid(),
        process_created=psutil.Process().create_time(),provenance=provenance,seals=[])
    save(state_path,state)
    try:
        with threadpool_limits(limits=THREADS):
            years=[int(y) for y in plan.get('seals',[2024,2025,2026])]
            if not years or min(years)<2022 or max(years)>2026:raise ValueError('Unregistered seal year range')
            print(json.dumps(dict(event='seal_plan',years=years)),flush=True)
            for year in years:
                selected,start,cutoff=mature_window(arrays['origins'],arrays['endpoints'],arrays['risk_dates'],year,plan['history_window'])
                state.update(seal=year,phase='linear');save(state_path,state)
                weights,counts=causal.pooled_linear(arrays['x'],arrays['y'],arrays['x'][:,135],selected,135)
                record=dict(seal=year,cutoff=str(cutoff),available_from=f'{year}-02-01 00:00:00',
                    window_start=str(start),earliest_origin=str(pd.Timestamp(arrays['origins'][selected].min())),
                    latest_origin=str(pd.Timestamp(arrays['origins'][selected].max())),
                    latest_endpoint=str(pd.Timestamp(arrays['endpoints'][selected].max())),
                    latest_risk_source=str(pd.Timestamp(arrays['risk_dates'][selected].max())),
                    training_rows=int(selected.sum()),slot_training_rows=counts,
                    linear={name:weights[:,k].tolist() for k,name in enumerate(output['features'])},
                    trees={},tree_export_max_absolute_difference={},classifier_audits={})
                seal_params=dict(output['params'],**per_seal.get(year,{}))
                if seal_params!=output['params']:
                    record['seal_param_overrides']=sorted(per_seal[year])
                for head in HEADS:
                    state.update(phase=head);save(state_path,state)
                    target=arrays['y'] if head=='gb' else arrays['cls'+head[3:]]
                    mask=selected if head=='gb' else selected&np.isfinite(target)
                    indices=np.flatnonzero(mask)
                    parameters=dict(seal_params,objective='regression' if head=='gb' else 'binary')
                    began=time.perf_counter()
                    trees,difference=fit_head(arrays['x'],target,indices,parameters,causal,num_boost_round=ROUNDS)
                    record['trees'][head]=trees;record['tree_export_max_absolute_difference'][head]=difference
                    if head!='gb':
                        record['classifier_audits'][head]=dict(training_rows=len(indices),
                            positive_rows=int((target[indices]==1).sum()),negative_rows=int((target[indices]==0).sum()),
                            latest_origin=str(pd.Timestamp(arrays['origins'][indices].max())),
                            latest_endpoint=str(pd.Timestamp(arrays['endpoints'][indices].max())))
                    print(json.dumps(dict(event='full135_head_complete',seal=year,head=head,rows=len(indices),
                        export_max_absolute_difference=difference,seconds=time.perf_counter()-began)),flush=True)
                output['seals'].append(record);save(plan['output'],output)
                state['seals'].append({k:v for k,v in record.items() if k not in {'linear','trees'}})
                save(state_path,state)
        output['status']=state['status']='complete'
        save(plan['output'],output);save(state_path,state)
    except Exception as error:
        state.update(status='failed',error_type=type(error).__name__,error=str(error));save(state_path,state)
        raise
    return output


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('plan')
    run(parser.parse_args().plan)
