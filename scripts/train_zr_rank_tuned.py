"""Fit symmetric LambdaRank heads on mature annual full135 prefixes with plan-supplied hyperparameters."""

import argparse
import gc
import hashlib
import importlib.util
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd


FULL135_SHA='4942027b2b06e55ee2cbca2de8532634db5fc9f85cdc918f46b9d9fcc87ce054'
PARAMS=dict(objective='lambdarank',learning_rate=.1,num_leaves=15,min_data_in_leaf=5000,
    feature_fraction=.7,bagging_fraction=.5,bagging_freq=1,lambda_l2=20.,verbose=-1,
    seed=7,deterministic=True,force_row_wise=True,num_threads=2,
    lambdarank_truncation_level=30,label_gain=[0,1,2,3,4])
DESIGN=dict(levels=5,minimum_group_size=30,group_key='exact origin timestamp',
    row_order='origin ascending then integer instrument_id ascending',
    label='floor(5*(average_rank(y)-0.5)/group_size), clipped to 0..4',
    reverse_label='4 - top_label',prediction='top raw score minus reverse raw score',
    num_boost_round=120)


def sha(path):
    digest=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda:stream.read(1024*1024),b''):digest.update(chunk)
    return digest.hexdigest()


def load(path,name):
    spec=importlib.util.spec_from_file_location(name,path)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module);return module


def save(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temporary=path.with_suffix(path.suffix+'.tmp')
    temporary.write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    temporary.replace(path)


def grouped_relevance(origins,instrument_ids,y,mask):
    """Select mature rows before computing any group labels; retain stable row keys."""
    origins=np.asarray(origins,dtype='datetime64[ns]');ids=np.asarray(instrument_ids)
    y=np.asarray(y);mask=np.asarray(mask,dtype=bool)
    if origins.ndim!=1 or any(a.shape!=origins.shape for a in [ids,y,mask]) or ids.dtype.kind not in 'iu':
        raise ValueError('Ranking row keys, labels and maturity mask must align')
    indices=np.flatnonzero(mask)
    if not len(indices) or np.isnat(origins[indices]).any() or not np.isfinite(y[indices]).all():
        raise ValueError('Ranking needs finite mature rows')
    indices=indices[np.lexsort((ids[indices],origins[indices].astype(np.int64)))]
    same=origins[indices[1:]]==origins[indices[:-1]]
    if (same&(ids[indices[1:]]==ids[indices[:-1]])).any():
        raise ValueError('Duplicate exact origin/instrument row keys')
    bounds=np.r_[0,np.flatnonzero(~same)+1,len(indices)]
    kept=[];labels=[];sizes=[];dropped_rows=0;dropped_groups=0;tied_groups=0
    for begin,end in zip(bounds[:-1],bounds[1:]):
        rows=indices[begin:end];size=len(rows)
        if size<30:
            dropped_rows+=size;dropped_groups+=1;continue
        ranks=pd.Series(y[rows]).rank(method='average').to_numpy()
        labels.append(np.floor(5*(ranks-.5)/size).clip(0,4).astype(np.int32))
        kept.append(rows);sizes.append(size);tied_groups+=int(len(np.unique(y[rows]))<size)
    if not kept:raise ValueError('No mature ranking groups meet the fixed minimum')
    indices=np.concatenate(kept);labels=np.concatenate(labels);sizes=np.asarray(sizes,dtype=np.int32)
    keys=np.empty(len(indices),dtype=[('origin','<i8'),('instrument_id','<i8')])
    keys['origin']=origins[indices].astype(np.int64);keys['instrument_id']=ids[indices]
    audit=dict(mature_rows=int(mask.sum()),training_rows=len(indices),group_count=len(sizes),
        min_group_size=int(sizes.min()),max_group_size=int(sizes.max()),dropped_rows=dropped_rows,
        dropped_groups=dropped_groups,tied_groups=tied_groups,
        top_relevance_counts=np.bincount(labels,minlength=5).tolist(),
        reverse_relevance_counts=np.bincount(4-labels,minlength=5).tolist(),
        selected_row_key_sha256=hashlib.sha256(keys.tobytes()).hexdigest(),
        group_sizes_sha256=hashlib.sha256(sizes.astype('<i4').tobytes()).hexdigest(),
        top_labels_sha256=hashlib.sha256(labels.astype('<i4').tobytes()).hexdigest())
    return indices,labels,sizes,audit


def fit_pair(x,indices,labels,sizes,causal,params=None,rounds=120):
    import lightgbm as lgb
    params=PARAMS if params is None else params
    values=np.asarray(x[indices],dtype=np.float32)
    if not np.isfinite(values).all() or sum(sizes)!=len(indices):
        raise ValueError('Finite ranking features and exhaustive groups required')
    sample=np.random.default_rng(7).choice(len(indices),min(512,len(indices)),replace=False)
    sample_x=np.asarray(values[sample],dtype=np.float64)
    trees=[];errors={};counts={};prediction=np.zeros(len(sample))
    for name,target,sign in [('top',labels,1),('reverse',4-labels,-1)]:
        data=lgb.Dataset(values,target,group=sizes,free_raw_data=False)
        model=lgb.train(params,data,num_boost_round=rounds)
        exported=[causal.flatten(item['tree_structure']) for item in model.dump_model()['tree_info']]
        if not 1<=len(exported)<=rounds:raise ValueError('Invalid actual ranking tree count')
        raw=model.predict(sample_x,raw_score=True)
        difference=float(np.max(np.abs(raw-causal.predict_trees(sample_x,exported))))
        if not np.isfinite(difference) or difference>=1e-8:raise ValueError('Ranking tree export differs')
        errors[name]=difference;counts[name]=len(exported);prediction+=sign*raw
        if sign<0:
            exported=[dict(tree,leaf=[-v for v in tree['leaf']]) for tree in exported]
        trees.extend(exported);del model,data;gc.collect()
    errors['combined']=float(np.max(np.abs(prediction-causal.predict_trees(sample_x,trees))))
    if not np.isfinite(errors['combined']) or errors['combined']>=1e-8:
        raise ValueError('Combined symmetric ranking export differs')
    return trees,errors,counts


def verify_eligibility(plan,features):
    item=plan['feature_eligibility_audit']
    if sha(item['path'])!=item['sha256']:raise ValueError('Early eligibility audit differs')
    audit=json.loads(Path(item['path']).read_text(encoding='utf-8'))
    if audit['status']!='complete' or set(audit['scopes'])!={'2022','2023','2024','2025','2026'}:
        raise ValueError('Complete all five annual feature eligibility prefixes')
    for year in [2022,2023,2024,2025,2026]:
        scope=audit['scopes'][str(year)]
        if (scope['months']!=12*(year-2021) or scope['latest_source_month']>=f'{year}-01-01'
                or scope['selected_feature_names']!=features or not scope['selected_order_matches_actual']):
            raise ValueError('Feature eligibility must precede the annual seal')


def run(plan_path):
    import psutil
    from threadpoolctl import threadpool_limits
    plan_path=Path(plan_path);plan=json.loads(plan_path.read_text(encoding='utf-8'))
    global PARAMS,DESIGN
    overrides=dict(plan.get('params') or {})
    unknown=set(overrides)-set(PARAMS)
    if unknown:raise ValueError('Unregistered hyperparameter keys: '+repr(sorted(unknown)))
    PARAMS=dict(PARAMS,**overrides)
    per_seal={int(k):dict(v) for k,v in (plan.get('seal_params') or {}).items()}
    for values in per_seal.values():
        unknown=set(values)-set(PARAMS)
        if unknown:raise ValueError('Unregistered per-seal hyperparameter keys: '+repr(sorted(unknown)))
    DESIGN=dict(DESIGN,num_boost_round=int(plan.get('num_boost_round',DESIGN['num_boost_round'])))
    if sha(__file__)!=plan['script_sha256'] or plan['num_threads']!=2 or plan['history_window']!='all_history':
        raise ValueError('Register the fixed symmetric annual LambdaRank plan')
    dependency=plan['full135_trainer']
    if dependency['sha256']!=FULL135_SHA or sha(dependency['path'])!=FULL135_SHA:
        raise ValueError('Pinned keyed-cache verifier differs')
    helper=load(dependency['path'],'all_rank_full135')
    manifest,arrays=helper.verify_cache(plan)
    features=manifest['context']['features'];verify_eligibility(plan,features)
    causal=load(plan['causal_trainer']['path'],'all_rank_tree_math')
    provenance=dict(plan_sha256=sha(plan_path),script_sha256=sha(__file__),
        cache_manifest_sha256=plan['cache_manifest_sha256'],row_key_sha256=manifest['row_key_sha256'],
        cache_files=manifest['files'],cache_context=manifest['context'],
        **{key:plan[key] for key in ['cache_plan','cache_builder','causal_trainer','full135_trainer','feature_eligibility_audit']})
    output=dict(plan_id=plan['plan_id'],status='training',features=features,params=PARAMS,
        design=DESIGN,provenance=provenance,seals=[])
    state_path=Path(plan['output']).with_suffix('.state.json')
    if state_path.exists():
        old=json.loads(state_path.read_text(encoding='utf-8'))
        if old.get('plan_sha256')!=sha(plan_path):raise ValueError('Training state belongs to another plan')
        if old.get('status')=='complete':return
        raise ValueError('Review existing incomplete training state before replacement')
    state=dict(plan_sha256=sha(plan_path),status='training',pid=os.getpid(),seals=[]);save(state_path,state)
    try:
        with threadpool_limits(limits=2):
            years=[int(y) for y in plan.get('seals',[2022,2023,2024,2025,2026])]
            if not years or min(years)<2022 or max(years)>2026:raise ValueError('Unregistered seal year range')
            print(json.dumps(dict(event='seal_plan',years=years)),flush=True)
            for year in years:
                mask,start,cutoff=helper.mature_window(arrays['origins'],arrays['endpoints'],arrays['risk_dates'],year,'all_history')
                indices,labels,sizes,audit=grouped_relevance(arrays['origins'],arrays['instrument_id'],arrays['y'],mask)
                seal_params=dict(PARAMS,**per_seal.get(year,{}))
                trees,errors,counts=fit_pair(arrays['x'],indices,labels,sizes,causal,
                    params=seal_params,rounds=DESIGN['num_boost_round'])
                record=dict(seal=year,cutoff=str(cutoff),available_from=f'{year}-02-01 00:00:00',window_start=str(start),
                    earliest_origin=str(pd.Timestamp(arrays['origins'][indices].min())),
                    latest_origin=str(pd.Timestamp(arrays['origins'][indices].max())),
                    latest_endpoint=str(pd.Timestamp(arrays['endpoints'][indices].max())),
                    latest_risk_source=str(pd.Timestamp(arrays['risk_dates'][indices].max())),
                    ranking_audit=audit,trees=trees,tree_export_max_absolute_difference=errors,head_tree_counts=counts)
                output['seals'].append(record);save(plan['output'],output)
                state['seals'].append({k:v for k,v in record.items() if k!='trees'});save(state_path,state)
                print(json.dumps(dict(event='all_rank_seal_complete',seal=year,rows=len(indices),trees=counts)),flush=True)
        output['status']=state['status']='complete';save(plan['output'],output);save(state_path,state)
    except Exception as error:
        state.update(status='failed',error_type=type(error).__name__,error=str(error));save(state_path,state);raise
    return output


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('plan');run(parser.parse_args().plan)
