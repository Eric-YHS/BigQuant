"""Fit annual seven-input meta trees on mature out-of-sample parent opinions."""

import argparse
import gc
import hashlib
import importlib.util
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd


FEATURES = ['c_lin','c_gb','c_clf5','c_clf12','c_clf25','c_book','base_z']
PARAMS = dict(objective='regression',learning_rate=.1,num_leaves=15,min_data_in_leaf=5000,
    feature_fraction=1.,bagging_fraction=1.,bagging_freq=0,lambda_l2=20.,verbose=-1,
    seed=7,deterministic=True,force_row_wise=True,num_threads=2)
DESIGN = dict(training_start='2022-02-01 00:00:00',seals=[2024,2025,2026],activation='seal_year_February_1',
    feature_precision='all seven inputs float32',base_z='current full PIT section; two Pandas ddof1 zscore/clip3 passes',
    target='registered full135 mature risk-residual y',origin_endpoint_rule='both strictly before seal January 1',
    prediction='two-pass ddof1 cross-sectional zscore clipped at3 of raw meta output',fallback='exact M055 parent factor')
FULL135_SHA='4942027b2b06e55ee2cbca2de8532634db5fc9f85cdc918f46b9d9fcc87ce054'


def sha(path):
    result=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda:stream.read(1024*1024),b''):result.update(block)
    return result.hexdigest()


def load(path,name):
    spec=importlib.util.spec_from_file_location(name,path);module=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module);return module


def save(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True);temporary=path.with_suffix(path.suffix+'.tmp')
    temporary.write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8');temporary.replace(path)


def aligned_inputs(arrays, inputs):
    """Join explicit cache row keys after full-section feature normalization."""
    mask=np.asarray(arrays['origins'])>=np.datetime64('2022-02-01')
    rows=np.flatnonzero(mask)
    keys=pd.DataFrame(dict(date=pd.to_datetime(arrays['origins'][rows]),instrument=np.asarray(arrays['instrument'][rows]).astype(str),cache_row=rows))
    if keys.duplicated(['date','instrument']).any() or inputs.duplicated(['date','instrument']).any():
        raise ValueError('Meta labels/opinions require unique exact origin/instrument keys')
    joined=keys.merge(inputs,on=['date','instrument'],how='left',validate='one_to_one',sort=False)
    if not np.array_equal(joined.cache_row.to_numpy(),rows):raise ValueError('The explicit cache row identity changed during joining')
    x=joined[FEATURES].to_numpy(dtype=np.float32)
    valid=np.isfinite(x).all(axis=1)
    if not valid.any():raise ValueError('No finite out-of-sample parent opinions match target keys')
    return rows,x,valid


def mature_meta_mask(arrays, rows, valid, year, helper):
    selected,_,cutoff=helper.mature_window(arrays['origins'],arrays['endpoints'],arrays['risk_dates'],year,'all_history')
    mask=selected[rows]&valid
    if not mask.any():raise ValueError('Empty mature out-of-sample meta training prefix')
    return mask,cutoff


def fit_head(x,y,causal,params=None,rounds=120):
    import lightgbm as lgb
    x=np.asarray(x,dtype=np.float32);y=np.asarray(y,dtype=np.float32)
    if x.ndim!=2 or x.shape[1]!=7 or len(x)!=len(y) or not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError('Meta training requires aligned finite seven-input float32 rows')
    dataset=lgb.Dataset(x,y,free_raw_data=True);model=lgb.train(PARAMS if params is None else params,dataset,num_boost_round=rounds)
    trees=[causal.flatten(t['tree_structure']) for t in model.dump_model()['tree_info']]
    if not 1<=len(trees)<=rounds:raise ValueError('Unexpected fitted meta tree count')
    sample=np.random.default_rng(7).choice(len(x),min(512,len(x)),replace=False)
    difference=float(np.max(np.abs(model.predict(x[sample],raw_score=True)-causal.predict_trees(x[sample],trees))))
    if not np.isfinite(difference) or difference>1e-8:raise ValueError('Actual portable meta tree export differs')
    return trees,difference


def verify_capture(plan):
    for key in ['capture_plan','capture_state','feature_helper']:
        item=plan[key]
        if sha(item['path'])!=item['sha256']:raise ValueError('Registered causal opinion source differs: '+key)
    registration=json.loads(Path(plan['capture_plan']['path']).read_bytes());state=json.loads(Path(plan['capture_state']['path']).read_bytes())
    if (registration['plan_id']!='shared-m055-capture-20261026-ef' or state['status']!='complete'
            or state['plan_sha256']!=plan['capture_plan']['sha256'] or state['native_parent']['sections']!=19376
            or state['native_parent']['notebook_sha256']!='aa13698198b11fddd754b4bc793984b016e1b553380ea375321348a060fa6644'
            or state['coverage']['sections']!=19376 or not state['coverage']['coverage_validated']
            or [r['label'] for r in state['comparisons']]!=['early_scored','late_scored']
            or any(not r['keys_equal'] or not 0<=r['max_absolute_difference']<=1e-7 for r in state['comparisons'])):
        raise ValueError('Complete source-equal parent native/shared capture proof is required')
    for name in ['base','components']:
        if state['files'][name]!=plan['opinion_files'][name] or sha(plan['opinion_files'][name]['file'])!=plan['opinion_files'][name]['sha256']:
            raise ValueError('Actual out-of-sample opinion cache differs: '+name)
    return state


def run(plan_path):
    import psutil
    from threadpoolctl import threadpool_limits
    plan_path=Path(plan_path);plan=json.loads(plan_path.read_bytes())
    if sha(__file__)!=plan['script_sha256'] or plan['num_threads']!=2 or plan['history_window']!='all_history':
        raise ValueError('Register the fixed meta training implementation')
    if plan['full135_trainer']['sha256']!=FULL135_SHA or sha(plan['full135_trainer']['path'])!=FULL135_SHA:
        raise ValueError('Pinned keyed-cache/maturity implementation differs')
    helper=load(plan['full135_trainer']['path'],'meta_full135_cache_helper');manifest,arrays=helper.verify_cache(plan)
    capture=verify_capture(plan);feature_helper=load(plan['feature_helper']['path'],'meta_registered_feature_helper')
    causal=load(plan['causal_trainer']['path'],'meta_registered_tree_export')
    state_path=Path(plan['output']).with_suffix('.state.json')
    if state_path.exists():raise ValueError('Retain existing meta training evidence; allocate a new identifier for another fit')
    provenance=dict(plan_sha256=sha(plan_path),script_sha256=sha(__file__),cache_manifest_sha256=plan['cache_manifest_sha256'],
        row_key_sha256=manifest['row_key_sha256'],cache_files=manifest['files'],cache_context=manifest['context'],
        **{k:plan[k] for k in ['cache_plan','cache_builder','causal_trainer','full135_trainer','capture_plan','capture_state','feature_helper','opinion_files']})
    output=dict(plan_id=plan['plan_id'],status='training',features=FEATURES,params=PARAMS,design=DESIGN,provenance=provenance,seals=[])
    state=dict(plan_id=plan['plan_id'],plan_sha256=sha(plan_path),status='training',pid=os.getpid(),process_created=psutil.Process().create_time(),seals=[]);save(state_path,state)
    try:
        with threadpool_limits(limits=2):
            base=pd.read_parquet(plan['opinion_files']['base']['file']);components=pd.read_parquet(plan['opinion_files']['components']['file'])
            inputs=feature_helper.meta_stack_inputs(base,components);del base,components;gc.collect()
            rows,x,valid=aligned_inputs(arrays,inputs);del inputs;gc.collect()
            output['input_audit']=dict(joined_rows=len(rows),finite_rows=int(valid.sum()),missing_rows=int((~valid).sum()),
                selected_row_key_sha256=helper.load_module(plan['cache_builder']['path'],'meta_keyed_hash').keyed_hash(arrays['origins'][rows],arrays['instrument_id'][rows]))
            for year in [2024,2025,2026]:
                selected,cutoff=mature_meta_mask(arrays,rows,valid,year,helper);chosen=rows[selected]
                trees,error=fit_head(x[selected],arrays['y'][chosen],causal)
                record=dict(seal=year,cutoff=str(cutoff),available_from=f'{year}-02-01 00:00:00',window_start=DESIGN['training_start'],
                    training_rows=len(chosen),earliest_origin=str(pd.Timestamp(arrays['origins'][chosen].min())),latest_origin=str(pd.Timestamp(arrays['origins'][chosen].max())),
                    latest_endpoint=str(pd.Timestamp(arrays['endpoints'][chosen].max())),latest_risk_source=str(pd.Timestamp(arrays['risk_dates'][chosen].max())),
                    training_row_key_sha256=helper.load_module(plan['cache_builder']['path'],'meta_seal_keyed_hash').keyed_hash(arrays['origins'][chosen],arrays['instrument_id'][chosen]),
                    trees=trees,tree_count=len(trees),tree_export_max_absolute_difference=error)
                output['seals'].append(record);save(plan['output'],output);state['seals'].append({k:v for k,v in record.items() if k!='trees'});save(state_path,state)
                print(json.dumps(dict(event='meta_seal_complete',seal=year,rows=len(chosen),trees=len(trees),export_error=error)),flush=True);gc.collect()
        output['status']=state['status']='complete';save(plan['output'],output);save(state_path,state)
    except Exception as error:
        state.update(status='failed',error_type=type(error).__name__,error=str(error));save(state_path,state);raise
    return output


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('plan');run(parser.parse_args().plan)
