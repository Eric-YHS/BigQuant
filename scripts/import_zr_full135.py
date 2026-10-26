"""Accept full-135 model heads with registered causal training evidence."""

import argparse
import ast
from datetime import datetime
import hashlib
import json
import math
from pathlib import Path
import re

import pandas as pd

from import_zr_refit_parameters import verify_tree


ROOT=Path(__file__).resolve().parents[1]
PARENT_SHA='73b1985ad00463fdd5795b9a496ff26400744d0c7c83858f7e49857dee075757'
HEADS=('gb','clf5','clf12','clf25')
WEIGHTS=dict(lin=.5,gb=1.,clf5=1.,clf12=1.,clf25=1.,book=.5)
BASE_PARAMS=dict(objective='regression',learning_rate=.1,num_leaves=15,
    min_data_in_leaf=5000,feature_fraction=.7,bagging_fraction=.5,bagging_freq=1,
    lambda_l2=20.,verbose=-1,seed=7,deterministic=True,force_row_wise=True)
MODEL_FIELDS={'plan_id','status','provenance','features','params','num_boost_round',
              'linear_ridge','component_weights','history_window','seals'}
SEAL_FIELDS={'seal','cutoff','available_from','window_start','earliest_origin','training_rows',
    'slot_training_rows','latest_origin','latest_endpoint','latest_risk_source','linear','trees',
    'tree_export_max_absolute_difference','classifier_audits'}


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def finite(value):
    return isinstance(value,(int,float)) and not isinstance(value,bool) and math.isfinite(value)


def positive(value):
    return isinstance(value,int) and not isinstance(value,bool) and value>0


def timestamp(value):
    if not isinstance(value,str):raise ValueError('Expected a market-clock timestamp string')
    result=pd.Timestamp(value)
    if pd.isna(result) or result.tzinfo is not None:
        raise ValueError('Use a finite naive market-clock timestamp')
    return result


def feature_names(path):
    notebook=json.loads(Path(path).read_text(encoding='utf-8'))
    source='\n'.join(''.join(cell['source']) for cell in notebook['cells'] if cell['cell_type']=='code')
    function=next(node for node in ast.parse(source).body
        if isinstance(node,ast.FunctionDef) and node.name=='tree_components_main')
    values=[ast.literal_eval(node.value) for node in function.body if isinstance(node,ast.Assign)
        and isinstance(node.targets[0],ast.Name) and node.targets[0].id=='FEATURES']
    if len(values)!=1 or len(values[0])!=135 or len(set(values[0]))!=135:
        raise ValueError('Expected the fixed original 135 input names')
    return values[0]


def validate_model(model,features,history_window,num_threads=2):
    if set(model)!=MODEL_FIELDS or model.get('status')!='complete':
        raise ValueError('Complete all model heads; export parameters and aggregate evidence')
    if history_window not in {'all_history','24months'} or model['history_window']!=history_window:
        raise ValueError('Register all-history or fixed trailing-24-month training')
    if model['features']!=features or len(features)!=135 or len(set(features))!=135:
        raise ValueError('Full-135 feature order differs from the frozen parent')
    if (model['num_boost_round']!=120 or model['linear_ridge']!=50.
            or model['component_weights']!=WEIGHTS
            or model['params']!=dict(BASE_PARAMS,num_threads=num_threads)):
        raise ValueError('Fixed model architecture or combination changed')
    if not isinstance(model['seals'],list) or [item['seal'] for item in model['seals']]!=[2024,2025,2026]:
        raise ValueError('Complete exactly the three ordered annual parameter sets')
    audits=[]
    for entry,year in zip(model['seals'],[2024,2025,2026]):
        if set(entry)!=SEAL_FIELDS:raise ValueError('Unexpected seal fields')
        cutoff=pd.Timestamp(year=year,month=1,day=1)
        start=pd.Timestamp('2021-01-01') if history_window=='all_history' else cutoff-pd.DateOffset(months=24)
        if (timestamp(entry['cutoff'])!=cutoff or timestamp(entry['window_start'])!=start
                or timestamp(entry['available_from'])!=pd.Timestamp(year=year,month=2,day=1)):
            raise ValueError('History window, cutoff or activation changed')
        earliest,latest,endpoint,risk=[timestamp(entry[key]) for key in
            ['earliest_origin','latest_origin','latest_endpoint','latest_risk_source']]
        if not start<=earliest<=latest<endpoint<cutoff:
            raise ValueError('Training origin or label endpoint violates the mature history window')
        if not pd.Timestamp('2021-01-01')<=risk<latest.normalize():
            raise ValueError('Risk source date must precede its feature origin')
        rows,counts=entry['training_rows'],entry['slot_training_rows']
        if (not positive(rows) or not isinstance(counts,list) or len(counts)!=16
                or not all(positive(value) for value in counts) or sum(counts)!=rows):
            raise ValueError('Expected consistent positive 16-slot training counts')
        if set(entry['linear'])!=set(features):raise ValueError('Linear feature names differ')
        for weights in entry['linear'].values():
            if not isinstance(weights,list) or len(weights)!=16 or not all(finite(v) for v in weights):
                raise ValueError('Expected 16 finite linear coefficients per feature')
        if set(entry['trees'])!=set(HEADS) or set(entry['tree_export_max_absolute_difference'])!=set(HEADS):
            raise ValueError('Export all four tree heads and numerical checks')
        for name in HEADS:
            trees=entry['trees'][name]
            if not isinstance(trees,list) or len(trees)!=120:
                raise ValueError('Each tree head requires exactly 120 exported trees')
            for tree in trees:verify_tree(tree,135,max_leaves=15)
            error=entry['tree_export_max_absolute_difference'][name]
            if not finite(error) or not 0<=error<1e-8:
                raise ValueError('Each actual model export must agree below 1e-8')
        classes=entry['classifier_audits']
        if set(classes)!={'clf5','clf12','clf25'}:raise ValueError('Audit every classifier training subset')
        for name,item in classes.items():
            if set(item)!={'training_rows','positive_rows','negative_rows','latest_origin','latest_endpoint'}:
                raise ValueError('Unexpected classifier evidence fields')
            if (not all(positive(item[k]) for k in ['training_rows','positive_rows','negative_rows'])
                    or item['positive_rows']+item['negative_rows']!=item['training_rows']
                    or item['training_rows']>rows):
                raise ValueError('Classifier class counts differ from its mature training subset')
            origin,end=timestamp(item['latest_origin']),timestamp(item['latest_endpoint'])
            if not start<=origin<end<cutoff or origin>latest or end>endpoint:
                raise ValueError('Classifier labels violate the mature history prefix')
        audits.append({key:value for key,value in entry.items() if key not in {'linear','trees'}})
    return audits


def import_parameters(model_path,plan_path):
    model_path,plan_path=Path(model_path),Path(plan_path)
    if not model_path.is_file():
        result=dict(status='waiting',pending=['completed_full135_parameters'])
        print(json.dumps(result));return result
    plan=json.loads(plan_path.read_text(encoding='utf-8'))
    model=json.loads(model_path.read_text(encoding='utf-8'))
    parent=ROOT/'notebooks/candidates/M036/factor.ipynb'
    if sha(parent)!=PARENT_SHA:raise ValueError('Frozen full-135 feature parent differs')
    audits=validate_model(model,feature_names(parent),plan['history_window'],plan.get('num_threads',2))
    # The trainer/cache provenance contract is frozen before any learned model is accepted.
    verify_provenance(model,plan,plan_path)
    target=ROOT/'experiments'/plan['plan_id']
    target.mkdir(parents=True,exist_ok=True)
    destination=target/'parameters.json'
    if destination.exists() and destination.read_bytes()!=model_path.read_bytes():
        raise ValueError('Accepted parameter artifact differs; allocate a new training identifier')
    if not destination.exists():destination.write_bytes(model_path.read_bytes())
    result=dict(plan_id=plan['plan_id'],status='complete',model_sha256=sha(destination),
        plan_sha256=sha(plan_path),importer_sha256=sha(__file__),history_window=model['history_window'],
        feature_count=135,features=model['features'],params=model['params'],seals=audits,
        provenance=model['provenance'])
    summary=target/'training.json'
    text=json.dumps(result,ensure_ascii=False,indent=2)+'\n'
    if summary.exists() and summary.read_text(encoding='utf-8')!=text:
        raise ValueError('Accepted training summary differs')
    if not summary.exists():summary.write_text(text,encoding='utf-8')
    print(json.dumps(dict(plan_id=plan['plan_id'],status='complete',model_sha256=result['model_sha256'])))
    return result


def verify_provenance(model,plan,plan_path):
    expected_fields={'plan_id','created_at','script_sha256','history_window','num_threads','cache_directory',
        'cache_manifest_sha256','cache_plan','cache_builder','causal_trainer','output'}
    if set(plan)!=expected_fields or plan['num_threads']!=2 or model['plan_id']!=plan['plan_id']:
        raise ValueError('Register the complete fixed full135 training plan')
    folder=ROOT/'experiments'/plan['plan_id']/'source'
    frozen_plan=folder/Path(plan_path).name
    if not frozen_plan.is_file() or sha(frozen_plan)!=sha(plan_path):
        raise ValueError('The full135 training plan source snapshot differs')
    trainer=ROOT/'scripts/train_zr_full135.py'
    if sha(trainer)!=plan['script_sha256'] or sha(folder/trainer.name)!=plan['script_sha256']:
        raise ValueError('Registered complete-model trainer source differs')
    for key in ('cache_plan','cache_builder','causal_trainer'):
        item=plan[key]
        if set(item)!={'path','sha256'} or Path(item['path']).name!=item['path']:
            raise ValueError('Register flat causal training dependencies')
        local=ROOT/('configs' if key=='cache_plan' else 'scripts')/item['path']
        if sha(local)!=item['sha256'] or sha(folder/item['path'])!=item['sha256']:
            raise ValueError('Causal training dependency differs: '+key)
    cache_plan=json.loads((folder/plan['cache_plan']['path']).read_text(encoding='utf-8'))
    manifest_path=ROOT/'experiments'/cache_plan['plan_id']/'manifest.json'
    if not manifest_path.is_file() or sha(manifest_path)!=plan['cache_manifest_sha256']:
        raise ValueError('Await the completed keyed training cache manifest')
    manifest=json.loads(manifest_path.read_text(encoding='utf-8'))
    context=manifest['context']
    if (manifest['status']!='complete' or len(manifest['months'])!=60 or manifest['rows']<=0
            or context['plan_sha256']!=plan['cache_plan']['sha256']
            or context['script_sha256']!=plan['cache_builder']['sha256']
            or context['features']!=model['features'] or context['exposure_lag_market_days']!=2
            or context['target_pool']!='official PIT pool at origin'
            or context['feature_pool']!='raw observed source universe'
            or context['sources']!=cache_plan['sources']):
        raise ValueError('Keyed cache universe, feature or time conventions differ')
    expected=dict(plan_sha256=sha(plan_path),script_sha256=plan['script_sha256'],
        cache_manifest_sha256=plan['cache_manifest_sha256'],cache_context=context,
        cache_files=manifest['files'],row_key_sha256=manifest['row_key_sha256'],
        cache_plan=plan['cache_plan'],cache_builder=plan['cache_builder'],causal_trainer=plan['causal_trainer'],
        history_window=plan['history_window'],activation='seal_year_February_1',
        inference_inputs='135 ordered float32 zscores plus slot; classifier outputs are raw logits')
    if model['provenance']!=expected:
        raise ValueError('Model provenance differs from the accepted causal cache and trainer')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('parameters')
    parser.add_argument('--plan',required=True)
    args=parser.parse_args()
    import_parameters(args.parameters,args.plan)
