"""Accept dated neural weights and the registered keyed training evidence."""

import argparse
import hashlib
import json
import math
from pathlib import Path
import sys

import numpy as np
import pandas as pd

from import_zr_full135 import ROOT, PARENT_SHA, feature_names, positive, timestamp
from train_zr_neural import PARAMS


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def validate_model(model, plan, plan_path):
    sys.path.insert(0,str(ROOT/'src'))
    from gifp_factor.neural_model import validate_neural_weights

    fields={'plan_id','status','features','params','provenance','seals'}
    if set(model)!=fields or model['status']!='complete' or model['plan_id']!=plan['plan_id']:
        raise ValueError('Complete the registered neural model before acceptance')
    if model['params']!=PARAMS or plan['params']!=PARAMS or plan['history_window']!='24months':
        raise ValueError('The registered neural architecture and optimizer differ')
    parent=ROOT/'notebooks/candidates/M036/factor.ipynb'
    if sha(parent)!=PARENT_SHA or model['features']!=feature_names(parent):
        raise ValueError('The fixed 135-feature order differs')
    folder=ROOT/'experiments'/plan['plan_id']/'source'
    if sha(folder/Path(plan_path).name)!=sha(plan_path):
        raise ValueError('The frozen neural training plan differs')
    trainer=ROOT/'scripts/train_zr_neural.py'
    if sha(trainer)!=plan['script_sha256'] or sha(folder/trainer.name)!=plan['script_sha256']:
        raise ValueError('The registered neural trainer differs')
    for key in ('cache_plan','cache_builder','causal_trainer','full_trainer','neural_helper'):
        item=plan[key]
        if set(item)!={'path','sha256'} or Path(item['path']).name!=item['path']:
            raise ValueError('Register flat neural training source dependencies')
        area='configs' if key=='cache_plan' else ('src/gifp_factor' if key=='neural_helper' else 'scripts')
        if sha(ROOT/area/item['path'])!=item['sha256'] or sha(folder/item['path'])!=item['sha256']:
            raise ValueError('Neural training dependency differs: '+key)
    cache_plan=json.loads((folder/plan['cache_plan']['path']).read_text(encoding='utf-8'))
    manifest_path=ROOT/'experiments'/cache_plan['plan_id']/'manifest.json'
    if sha(manifest_path)!=plan['cache_manifest_sha256']:
        raise ValueError('The keyed training cache manifest differs')
    manifest=json.loads(manifest_path.read_text(encoding='utf-8'))
    context=manifest['context']
    if (manifest['status']!='complete' or len(manifest['months'])!=60
            or context['features']!=model['features'] or context['exposure_lag_market_days']!=2
            or context['target_pool']!='official PIT pool at origin'
            or context['feature_pool']!='raw observed source universe'
            or context['sources']!=cache_plan['sources']):
        raise ValueError('Neural cache normalization or dated universe differs')
    expected=dict(plan_sha256=sha(plan_path),script_sha256=plan['script_sha256'],
        cache_manifest_sha256=plan['cache_manifest_sha256'],cache_context=context,
        cache_files=manifest['files'],row_key_sha256=manifest['row_key_sha256'],
        full_trainer=plan['full_trainer'],neural_helper=plan['neural_helper'],
        cache_plan=plan['cache_plan'],cache_builder=plan['cache_builder'],causal_trainer=plan['causal_trainer'],
        history_window='24months',activation='seal_year_February_1',
        inference_inputs='135 ordered float32 zscores and 16-slot one-hot; NumPy float64 forward')
    if model['provenance']!=expected:
        raise ValueError('The neural model provenance differs from the registered training')
    if [s['seal'] for s in model['seals']]!=[2024,2025,2026]:
        raise ValueError('Complete exactly three ordered neural annual seals')
    audits=[]
    seal_fields={'architecture','weights','epochs','export_max_absolute_difference','training_rows',
        'torch_version','seal','cutoff','window_start','available_from','earliest_origin',
        'latest_origin','latest_endpoint','latest_risk_source'}
    for record in model['seals']:
        if set(record)!=seal_fields:
            raise ValueError('Unexpected neural seal fields')
        validate_neural_weights(record,135)
        year=record['seal'];cutoff=pd.Timestamp(year=year,month=1,day=1)
        start=cutoff-pd.DateOffset(months=24)
        if (timestamp(record['cutoff'])!=cutoff or timestamp(record['window_start'])!=start
                or timestamp(record['available_from'])!=pd.Timestamp(year=year,month=2,day=1)):
            raise ValueError('Neural maturity cutoff or activation differs')
        earliest,latest,endpoint,risk=[timestamp(record[k]) for k in
            ('earliest_origin','latest_origin','latest_endpoint','latest_risk_source')]
        if not start<=earliest<=latest<endpoint<cutoff or not pd.Timestamp('2021-01-01')<=risk<latest.normalize():
            raise ValueError('Neural labels or risk exposures violate the mature prefix')
        if not positive(record['training_rows']):
            raise ValueError('Expected positive neural training rows')
        error=record['export_max_absolute_difference']
        if isinstance(error,bool) or not isinstance(error,(float,int)) or not math.isfinite(error) or not 0<=error<=1e-5:
            raise ValueError('Portable inference differs from the actual trained network')
        epochs=record['epochs']
        if len(epochs)!=8 or [e['epoch'] for e in epochs]!=list(range(1,9)):
            raise ValueError('Complete the fixed eight neural training epochs')
        for epoch in epochs:
            if (epoch['rows']!=record['training_rows'] or not np.isfinite(epoch['training_mse'])
                    or epoch['training_mse']<0 or not np.isfinite(epoch['seconds']) or epoch['seconds']<0):
                raise ValueError('Invalid actual neural epoch evidence')
        audits.append({k:v for k,v in record.items() if k!='weights'})
    return audits


def import_parameters(model_path,plan_path):
    model_path,plan_path=Path(model_path),Path(plan_path)
    if not model_path.is_file():
        return dict(status='waiting',pending=['completed_neural_parameters'])
    plan=json.loads(plan_path.read_text(encoding='utf-8'))
    model=json.loads(model_path.read_text(encoding='utf-8'))
    audits=validate_model(model,plan,plan_path)
    folder=ROOT/'experiments'/plan['plan_id'];folder.mkdir(parents=True,exist_ok=True)
    destination=folder/'parameters.json'
    if destination.exists() and destination.read_bytes()!=model_path.read_bytes():
        raise ValueError('Accepted neural parameters differ; allocate a new experiment')
    if not destination.exists():destination.write_bytes(model_path.read_bytes())
    result=dict(plan_id=plan['plan_id'],status='complete',model_sha256=sha(destination),
        plan_sha256=sha(plan_path),importer_sha256=sha(__file__),features=model['features'],
        params=model['params'],seals=audits,provenance=model['provenance'])
    summary=folder/'training.json';text=json.dumps(result,ensure_ascii=False,indent=2)+'\n'
    if summary.exists() and summary.read_text(encoding='utf-8')!=text:
        raise ValueError('Accepted neural training summary differs')
    if not summary.exists():summary.write_bytes(text.encode())
    return result


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('parameters');parser.add_argument('--plan',required=True)
    args=parser.parse_args()
    result=import_parameters(args.parameters,args.plan)
    print(json.dumps({k:v for k,v in result.items() if k in {'status','plan_id','model_sha256','pending'}}))
