"""Derive a fixed weighted combination of the two verified prefix models."""

from datetime import datetime
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import sys
from zoneinfo import ZoneInfo

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from gifp_factor.balanced_parameters import mix_prefix_snapshots


def build(weight=.5,name='slot_residual_balanced',identity='residual-balanced-parameters-20261024-at',plan_filename='residual_balanced_parameter_plan.json'):
    root=Path(__file__).resolve().parents[1]
    plan_path=root/'configs'/plan_filename
    output=root/'parameters'/name/'parameters.json'
    if plan_path.exists() or output.exists():
        raise ValueError('Balanced parameter version is already registered')
    sources=[root/'parameters/slot_year/parameters.json',root/'parameters/slot_residual/parameters.json']
    models=[json.loads(path.read_text(encoding='utf-8')) for path in sources]
    if models[0]['features']!=models[1]['features']:
        raise ValueError('Parameter feature orders differ')
    plan=dict(plan_id=identity,created_at=datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(),
              operation='fixed_weight_average_of_matching_past_only_parameter_snapshots',residual_coefficient_weight=weight,
              input_models=[dict(path=path.relative_to(root).as_posix(),sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                                training_plan=model['plan_id']) for path,model in zip(sources,models)],
              script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
              helper_sha256=hashlib.sha256((root/'src/gifp_factor/balanced_parameters.py').read_bytes()).hexdigest())
    plan_path.write_text(json.dumps(plan,indent=2)+'\n',encoding='utf-8')
    model=dict(models[1])
    model.update(plan_id=identity,plan_sha256=hashlib.sha256(plan_path.read_bytes()).hexdigest(),
                 script_sha256=plan['script_sha256'],training_kind='fixed_weight_raw_and_residual_prefix_average',
                 raw_training_plan=models[0]['plan_id'],residual_training_plan=models[1]['plan_id'],
                 component_parameter_sha256=[item['sha256'] for item in plan['input_models']],
                 residual_coefficient_weight=weight,training_rows_policy='union_of_raw_and_residual_training_pairs',
                 snapshots=mix_prefix_snapshots(models[0]['snapshots'],models[1]['snapshots'],weight))
    output.parent.mkdir(parents=True,exist_ok=True)
    output.write_text(json.dumps(model,indent=2)+'\n',encoding='utf-8')
    folder=root/'experiments'/identity/'source'
    folder.mkdir(parents=True,exist_ok=False)
    records=[]
    for path,name in [(Path(__file__),'build_balanced_parameters.py'),
                      (root/'src/gifp_factor/balanced_parameters.py','balanced_parameters.py'),
                      (sources[0],'raw_parameters.json'),(sources[1],'residual_parameters.json'),
                      (plan_path,plan_path.name)]:
        shutil.copyfile(path,folder/name)
        records.append(dict(source_path=path.relative_to(root).as_posix(),file=name,sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
    (folder/'manifest.json').write_text(json.dumps(records,indent=2)+'\n',encoding='utf-8')
    proof=dict(plan_id=identity,status='complete',plan_sha256=model['plan_sha256'],
               parameter_sha256=hashlib.sha256(output.read_bytes()).hexdigest(),
               component_parameter_sha256=model['component_parameter_sha256'],residual_coefficient_weight=weight,
               snapshots=[{key:value for key,value in snapshot.items() if key!='weights'} for snapshot in model['snapshots']])
    (folder.parent/'derivation.json').write_text(json.dumps(proof,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(dict(plan=identity,parameter_sha256=proof['parameter_sha256'])))


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--weight',type=float,default=.5)
    parser.add_argument('--name',default='slot_residual_balanced')
    parser.add_argument('--plan-id',default='residual-balanced-parameters-20261024-at')
    parser.add_argument('--plan-filename',default='residual_balanced_parameter_plan.json')
    args=parser.parse_args()
    build(args.weight,args.name,args.plan_id,args.plan_filename)
