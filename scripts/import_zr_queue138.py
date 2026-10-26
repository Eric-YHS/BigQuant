"""Accept 138-feature models with exact queue augmentation and maturity evidence."""

import argparse
import ast
import copy
import hashlib
import json
from pathlib import Path

from import_zr_full135 import ROOT,PARENT_SHA,feature_names,validate_model as _original_validate


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


_dependency=Path(__file__).with_name('import_zr_full135.py')
if sha(_dependency)!='87963bba6fe7a6487f6de597327fb3d00aaca6eea671db55d08936dd3b12e1b2':
    raise ValueError('The complete model acceptance dependency differs')
_source=_dependency.read_text(encoding='utf-8')
_function=next(n for n in ast.parse(_source).body if isinstance(n,ast.FunctionDef) and n.name=='validate_model')
_changes=0
for _node in ast.walk(_function):
    if isinstance(_node,ast.Constant) and type(_node.value)is int and _node.value==135:
        _node.value=138;_changes+=1
if _changes!=3:raise ValueError('Review the full model feature-width validation boundary')
_namespace=dict(_original_validate.__globals__)
exec(compile(ast.Module(body=[_function],type_ignores=[]),'queue138-complete-model-validation','exec'),_namespace)
validate_model=_namespace['validate_model']


def validate_provenance(model,plan,plan_path):
    folder=ROOT/'experiments'/plan['plan_id']/'source'
    if model['plan_id']!=plan['plan_id'] or sha(folder/Path(plan_path).name)!=sha(plan_path):
        raise ValueError('The frozen queue138 training plan differs')
    if sha(ROOT/'scripts/train_zr_queue138.py')!=plan['script_sha256'] or sha(folder/'train_zr_queue138.py')!=plan['script_sha256']:
        raise ValueError('Queue138 training implementation differs')
    for key in ['cache_plan','cache_builder','causal_trainer','base_training_plan','augmentation_plan','full_trainer']:
        item=plan[key];area='configs' if key.endswith('plan') else 'scripts'
        if Path(item['path']).name!=item['path'] or sha(ROOT/area/item['path'])!=item['sha256'] or sha(folder/item['path'])!=item['sha256']:
            raise ValueError('Queue138 training dependency differs: '+key)
    base_plan=json.loads((folder/plan['base_training_plan']['path']).read_text(encoding='utf-8'))
    cache_plan=json.loads((folder/plan['cache_plan']['path']).read_text(encoding='utf-8'))
    base_path=ROOT/'experiments'/cache_plan['plan_id']/'manifest.json'
    if sha(base_path)!=base_plan['cache_manifest_sha256']:
        raise ValueError('The original keyed full135 cache manifest differs')
    base=json.loads(base_path.read_text(encoding='utf-8'))
    augmentation_plan=json.loads((folder/plan['augmentation_plan']['path']).read_text(encoding='utf-8'))
    augmented_path=ROOT/'experiments'/augmentation_plan['plan_id']/'manifest.json'
    if sha(augmented_path)!=plan['cache_manifest_sha256'] or sha(folder/'queue138_cache_manifest.json')!=plan['cache_manifest_sha256']:
        raise ValueError('The completed augmented array manifest differs')
    augmented=json.loads(augmented_path.read_text(encoding='utf-8'));context=augmented['context']
    if (augmented['status']!='complete' or len(augmented['months'])!=60 or augmented['rows']!=base['rows']
            or context['plan_sha256']!=plan['augmentation_plan']['sha256']
            or context['base_manifest_sha256']!=base_plan['cache_manifest_sha256']
            or context['base_training_plan']!=plan['base_training_plan']
            or context['row_key_sha256']!=base['row_key_sha256'] or context['features']!=model['features']
            or augmented['x']['shape']!=[base['rows'],139] or augmented['x']['dtype']!='float32'):
        raise ValueError('The augmented cache does not preserve original training-row identity')
    if sha(ROOT/'scripts/build_queue138_cache.py')!=augmentation_plan['script_sha256'] or sha(folder/'build_queue138_cache.py')!=augmentation_plan['script_sha256']:
        raise ValueError('The augmentation source differs')
    for key in ['queue_plan','queue_state','queue_helper','model_features']:
        item=context[key]
        if item!=augmentation_plan[key] or sha(folder/item['path'])!=item['sha256']:
            raise ValueError('Queue input source differs: '+key)
    queue_plan=json.loads((folder/context['queue_plan']['path']).read_text(encoding='utf-8'))
    queue_state=json.loads((folder/context['queue_state']['path']).read_text(encoding='utf-8'))
    if (queue_state['status']!='complete' or len(queue_state['months'])!=60
            or queue_state['context']['plan_sha256']!=context['queue_plan']['sha256']
            or queue_state['context']['helper_sha256']!=queue_plan['helper']['sha256']
            or sha(folder/queue_plan['helper']['path'])!=queue_plan['helper']['sha256']
            or queue_state['context']['minimum_valid_triples']!=8):
        raise ValueError('The five-year causal queue input cache is incomplete')
    new_context=copy.deepcopy(base['context']);new_context['features']=context['features']
    new_context['features_sha256']=hashlib.sha256(json.dumps(context['features'],separators=(',',':')).encode()).hexdigest()
    new_context['feature_precision']+='; queue inputs: '+context['normalization']
    new_context['augmentation']=context
    files=copy.deepcopy(base['files']);files['x']=augmented['x']
    expected=dict(plan_sha256=sha(plan_path),script_sha256=plan['script_sha256'],
        cache_manifest_sha256=plan['cache_manifest_sha256'],cache_context=new_context,cache_files=files,
        row_key_sha256=base['row_key_sha256'],cache_plan=plan['cache_plan'],cache_builder=plan['cache_builder'],
        causal_trainer=plan['causal_trainer'],history_window='24months',activation='seal_year_February_1',
        inference_inputs='138 ordered float32 zscores plus slot; classifier outputs are raw logits')
    if model['provenance']!=expected:raise ValueError('The actual model provenance differs from the augmented source')


def import_parameters(model_path,plan_path):
    model_path,plan_path=Path(model_path),Path(plan_path)
    if not model_path.is_file():return dict(status='waiting',pending=['completed_queue138_parameters'])
    model=json.loads(model_path.read_text(encoding='utf-8'));plan=json.loads(plan_path.read_text(encoding='utf-8'))
    parent=ROOT/'notebooks/candidates/M036/factor.ipynb'
    if sha(parent)!=PARENT_SHA:raise ValueError('The frozen full135 feature source differs')
    features=feature_names(parent)+['signed_recovery15','recovery_strength15','quote_stable_fraction15']
    audits=validate_model(model,features,'24months',2)
    validate_provenance(model,plan,plan_path)
    target=ROOT/'experiments'/plan['plan_id'];target.mkdir(parents=True,exist_ok=True)
    parameters=target/'parameters.json'
    if parameters.exists() and parameters.read_bytes()!=model_path.read_bytes():raise ValueError('Accepted queue138 parameters differ')
    if not parameters.exists():parameters.write_bytes(model_path.read_bytes())
    result=dict(plan_id=plan['plan_id'],status='complete',model_sha256=sha(parameters),plan_sha256=sha(plan_path),
        importer_sha256=sha(__file__),features=features,params=model['params'],seals=audits,provenance=model['provenance'])
    summary=target/'training.json';b=(json.dumps(result,ensure_ascii=False,indent=2)+'\n').encode()
    if summary.exists() and summary.read_bytes()!=b:raise ValueError('Accepted queue138 training summary differs')
    if not summary.exists():summary.write_bytes(b)
    return result


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('parameters');parser.add_argument('--plan',required=True)
    args=parser.parse_args();result=import_parameters(args.parameters,args.plan)
    print(json.dumps({k:v for k,v in result.items() if k in {'plan_id','status','model_sha256','pending'}}))
