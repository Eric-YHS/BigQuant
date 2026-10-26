"""Join three causal queue inputs to the explicitly keyed full135 cloud cache."""

import argparse
import gc
import hashlib
import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd


def sha(path):
    result=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda:stream.read(1024*1024),b''):result.update(block)
    return result.hexdigest()


def load(path,name):
    spec=importlib.util.spec_from_file_location(name,path)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module);return module


def save(path,value):
    path=Path(path);temporary=path.with_suffix(path.suffix+'.tmp')
    temporary.write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    temporary.replace(path)


def build(plan_path):
    plan_path=Path(plan_path);plan=json.loads(plan_path.read_text(encoding='utf-8'))
    if sha(__file__)!=plan['script_sha256']:raise ValueError('Registered augmentation builder differs')
    for key in ['full_trainer','base_training_plan','queue_plan','queue_state','queue_helper','model_features']:
        item=plan[key]
        if sha(item['path'])!=item['sha256']:raise ValueError('Registered augmentation input differs: '+key)
    trainer=load(plan['full_trainer']['path'],'queue138_base_cache_verifier')
    helper=load(plan['queue_helper']['path'],'queue138_explicit_row_join')
    transform=load(plan['model_features']['path'],'queue138_input_standardization')
    base_plan=json.loads(Path(plan['base_training_plan']['path']).read_text(encoding='utf-8'))
    manifest,arrays=trainer.verify_cache(base_plan)
    queue_plan=json.loads(Path(plan['queue_plan']['path']).read_text(encoding='utf-8'))
    queue_state=json.loads(Path(plan['queue_state']['path']).read_text(encoding='utf-8'))
    queue_context=queue_state['context']
    if (queue_state['status']!='complete' or len(queue_state['months'])!=60
            or queue_context['plan_sha256']!=plan['queue_plan']['sha256']
            or queue_context['features']!=helper.FEATURES or queue_context['minimum_valid_triples']!=8
            or queue_context['datasources']!={'bar1m':manifest['context']['datasources']['bar1m']}
            or queue_plan['start']!='2021-01-01' or queue_plan['end']!='2025-12-31'):
        raise ValueError('Complete the full registered causal queue cache')
    cache=Path(plan['cache_directory']);cache.mkdir(parents=True,exist_ok=True)
    destination=cache/'manifest.json'
    context=dict(plan_sha256=sha(plan_path),script_sha256=sha(__file__),base_training_plan=plan['base_training_plan'],
        base_manifest_sha256=base_plan['cache_manifest_sha256'],queue_plan=plan['queue_plan'],queue_state=plan['queue_state'],
        queue_helper=plan['queue_helper'],model_features=plan['model_features'],full_trainer=plan['full_trainer'],
        row_key_sha256=manifest['row_key_sha256'],features=manifest['context']['features']+helper.FEATURES,
        normalization='raw observed queue universe; two population zscores, clip first pass to 3; float32; missing zero')
    if destination.exists():
        previous=json.loads(destination.read_text(encoding='utf-8'))
        if previous['context']!=context:raise ValueError('Augmented cache source changed')
        if previous['status']=='complete':
            if sha(cache/previous['x']['path'])!=previous['x']['sha256']:raise ValueError('Completed augmented array changed')
            return previous
        raise ValueError('Review incomplete augmented cache before replacing it')
    state=dict(status='building',context=context,rows=manifest['rows'],months=[])
    save(destination,state)
    x=np.lib.format.open_memmap(cache/'x.npy',mode='w+',dtype=np.float32,shape=(manifest['rows'],139))
    queue_months={r['month']:r for r in queue_state['months']}
    offset=0
    try:
        for month in manifest['months']:
            key=month['month'];end=offset+month['rows']
            path=Path(queue_plan['cache_directory'])/(key+'.parquet')
            if sha(path)!=queue_months[key]['sha256']:raise ValueError('Monthly raw queue feature cache changed')
            frame=helper.validate_features(pd.read_parquet(path))
            if not frame.loc[frame.valid_triples.lt(8),helper.FEATURES].isna().all().all():
                raise ValueError('Queue minimum observation threshold differs')
            normalized=transform.standardize_queue_inputs(frame[helper.KEYS+helper.FEATURES])
            extra=helper.join_feature_rows(arrays['origins'][offset:end],arrays['instrument_id'][offset:end],normalized)
            if not np.isfinite(extra).all():raise ValueError('Nonfinite augmented model features')
            x[offset:end,:135]=arrays['x'][offset:end,:135]
            x[offset:end,135:138]=extra
            x[offset:end,138]=arrays['x'][offset:end,135]
            state['months'].append(dict(month=key,rows=month['rows'],queue_file_sha256=sha(path),
                nonzero_input_rows=int(np.any(extra!=0,axis=1).sum())))
            save(destination,state);offset=end
            print(json.dumps(dict(event='queue138_month_complete',**state['months'][-1])),flush=True)
            del frame,normalized,extra;gc.collect()
        if offset!=manifest['rows']:raise ValueError('Augmented row counts differ from the keyed base')
        x.flush()
        state.update(status='complete',x=dict(path='x.npy',shape=list(x.shape),dtype=str(x.dtype),sha256=sha(cache/'x.npy')))
        save(destination,state)
    except Exception as error:
        state.update(status='failed',error_type=type(error).__name__,error=str(error));save(destination,state);raise
    return state


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('plan')
    build(parser.parse_args().plan)
