"""Accept annual meta models with exact shared-opinion and mature-label provenance."""

import argparse
import hashlib
import json
import math
from pathlib import Path
import re

import pandas as pd

from import_zr_refit_parameters import verify_tree
from train_zr_meta_stack import FEATURES,PARAMS,DESIGN,FULL135_SHA,sha


ROOT=Path(__file__).resolve().parents[1]
PARENT_SHA='aa13698198b11fddd754b4bc793984b016e1b553380ea375321348a060fa6644'


def validate_model(model):
    fields={'plan_id','status','features','params','design','provenance','input_audit','seals'}
    if set(model)!=fields or model['status']!='complete' or model['features']!=FEATURES or model['params']!=PARAMS or model['design']!=DESIGN:
        raise ValueError('Complete the fixed seven-input annual meta design')
    if [r['seal'] for r in model['seals']]!=[2024,2025,2026]:raise ValueError('Complete all three ordered meta seals')
    audit=model['input_audit']
    if set(audit)!={'joined_rows','finite_rows','missing_rows','selected_row_key_sha256'} or not all(isinstance(audit[k],int) and not isinstance(audit[k],bool) and audit[k]>=0 for k in ['joined_rows','finite_rows','missing_rows']):
        raise ValueError('Require explicit joined/finite/missing input evidence')
    if audit['joined_rows']<=0 or audit['finite_rows']<=0 or audit['finite_rows']+audit['missing_rows']!=audit['joined_rows'] or not re.fullmatch('[0-9a-f]{64}',audit['selected_row_key_sha256']):
        raise ValueError('Meta input row counts or row-key digest differs')
    expected_fields={'seal','cutoff','available_from','window_start','training_rows','earliest_origin','latest_origin','latest_endpoint','latest_risk_source','training_row_key_sha256','trees','tree_count','tree_export_max_absolute_difference'}
    previous=0;records=[]
    for record,year in zip(model['seals'],[2024,2025,2026]):
        if set(record)!=expected_fields:raise ValueError('Unexpected meta seal fields')
        cutoff=pd.Timestamp(year=year,month=1,day=1)
        clocks={key:pd.Timestamp(record[key]) for key in ['cutoff','available_from','window_start','earliest_origin','latest_origin','latest_endpoint','latest_risk_source']}
        if any(pd.isna(v) or v.tzinfo is not None for v in clocks.values()):raise ValueError('Use finite naive market timestamps')
        if (clocks['cutoff']!=cutoff or clocks['available_from']!=pd.Timestamp(year=year,month=2,day=1)
                or clocks['window_start']!=pd.Timestamp(DESIGN['training_start'])
                or not clocks['window_start']<=clocks['earliest_origin']<=clocks['latest_origin']<clocks['latest_endpoint']<cutoff
                or not clocks['latest_risk_source']<clocks['latest_origin'].normalize()):
            raise ValueError('Meta training origin, endpoint, risk date or activation is noncausal')
        count=record['training_rows']
        if not isinstance(count,int) or isinstance(count,bool) or not previous<count<=audit['finite_rows']:
            raise ValueError('Require expanding nonempty mature meta prefixes')
        previous=count
        if not re.fullmatch('[0-9a-f]{64}',record['training_row_key_sha256']):raise ValueError('Require explicit mature training-row identity')
        if not isinstance(record['tree_count'],int) or isinstance(record['tree_count'],bool) or not 1<=record['tree_count']<=120 or len(record['trees'])!=record['tree_count']:
            raise ValueError('Actual portable meta tree count differs')
        for tree in record['trees']:verify_tree(tree,6,max_leaves=15)
        error=record['tree_export_max_absolute_difference']
        if not isinstance(error,(int,float)) or isinstance(error,bool) or not math.isfinite(error) or not 0<=error<=1e-8:
            raise ValueError('Actual portable meta export must agree within1e-8')
        records.append({k:v for k,v in record.items() if k!='trees'})
    return records


def verify_provenance(model,plan,plan_path):
    expected_fields={'plan_id','created_at','script_sha256','history_window','num_threads','cache_directory','cache_manifest_sha256',
        'cache_plan','cache_builder','causal_trainer','full135_trainer','output','capture_plan','capture_state','feature_helper','opinion_files'}
    if set(plan)!=expected_fields or plan['plan_id']!=model['plan_id'] or plan['history_window']!='all_history' or plan['num_threads']!=2:
        raise ValueError('Register the complete fixed causal meta training plan')
    folder=ROOT/'experiments'/plan['plan_id']/'source'
    if sha(folder/Path(plan_path).name)!=sha(plan_path):raise ValueError('Frozen meta training plan differs')
    for local in [ROOT/'scripts/train_zr_meta_stack.py',folder/'train_zr_meta_stack.py']:
        if sha(local)!=plan['script_sha256']:raise ValueError('Frozen meta trainer differs')
    for key in ['cache_plan','cache_builder','causal_trainer','full135_trainer','capture_plan','capture_state','feature_helper']:
        item=plan[key]
        if set(item)!={'path','sha256'} or Path(item['path']).name!=item['path'] or sha(folder/item['path'])!=item['sha256']:
            raise ValueError('Frozen meta dependency differs: '+key)
        if key in ['cache_plan','capture_plan']:local=ROOT/'configs'/item['path']
        elif key=='feature_helper':local=ROOT/'src/gifp_factor'/item['path']
        elif key=='capture_state':local=ROOT/'experiments/shared-m055-capture-20261026-ef/state.json'
        else:local=ROOT/'scripts'/item['path']
        if sha(local)!=item['sha256']:raise ValueError('Current registered meta dependency differs: '+key)
    if plan['full135_trainer']['sha256']!=FULL135_SHA:raise ValueError('Pinned keyed-cache verifier differs')
    manifest_path=ROOT/'experiments/zr-full135-cache-20261026-cv/manifest.json'
    if sha(manifest_path)!=plan['cache_manifest_sha256'] or plan['cache_manifest_sha256']!='6a0b1e8b8fbc2ecda7fac83ed7e636e5d930d3841d09a4d0d92511cab76b2a9b':
        raise ValueError('Pinned mature target cache manifest differs')
    manifest=json.loads(manifest_path.read_bytes());context=manifest['context']
    if (manifest['status']!='complete' or len(manifest['months'])!=60 or context['exposure_lag_market_days']!=2
            or context['target_pool']!='official PIT pool at origin' or context['feature_pool']!='raw observed source universe'
            or context['script_sha256']!=plan['cache_builder']['sha256'] or context['plan_sha256']!=plan['cache_plan']['sha256']):
        raise ValueError('Target cache source, keyed universe or lag2 risk conventions differ')
    capture=json.loads((folder/plan['capture_state']['path']).read_bytes())
    registration=json.loads((folder/plan['capture_plan']['path']).read_bytes())
    if (capture['status']!='complete' or capture['plan_sha256']!=plan['capture_plan']['sha256'] or registration['plan_id']!='shared-m055-capture-20261026-ef'
            or capture['native_parent']['notebook_sha256']!=PARENT_SHA or capture['native_parent']['sections']!=19376
            or capture['coverage']['sections']!=19376 or not capture['coverage']['coverage_validated']
            or [r['label'] for r in capture['comparisons']]!=['early_scored','late_scored']
            or any(not r['keys_equal'] or not 0<=r['max_absolute_difference']<=1e-7 for r in capture['comparisons'])
            or {k:capture['files'][k] for k in ['base','components']}!=plan['opinion_files']):
        raise ValueError('Source-equal out-of-sample parent/native capture evidence differs')
    expected=dict(plan_sha256=sha(plan_path),script_sha256=plan['script_sha256'],cache_manifest_sha256=plan['cache_manifest_sha256'],
        row_key_sha256=manifest['row_key_sha256'],cache_files=manifest['files'],cache_context=context,
        **{k:plan[k] for k in ['cache_plan','cache_builder','causal_trainer','full135_trainer','capture_plan','capture_state','feature_helper','opinion_files']})
    if model['provenance']!=expected:raise ValueError('Meta model source/input provenance differs')


def import_parameters(model_path,plan_path):
    model_path,plan_path=Path(model_path),Path(plan_path)
    if not model_path.is_file():return dict(status='waiting',pending=['completed_meta_stack_parameters'])
    model=json.loads(model_path.read_bytes());plan=json.loads(plan_path.read_bytes())
    audits=validate_model(model);verify_provenance(model,plan,plan_path)
    if sha(ROOT/'notebooks/candidates/M055/factor.ipynb')!=PARENT_SHA:raise ValueError('Frozen M055 parent differs')
    folder=ROOT/'experiments'/plan['plan_id'];folder.mkdir(parents=True,exist_ok=True)
    result=dict(status='complete',plan_id=plan['plan_id'],model_sha256=sha(model_path),plan_sha256=sha(plan_path),
        importer_sha256=sha(__file__),features=FEATURES,params=PARAMS,design=DESIGN,provenance=model['provenance'],input_audit=model['input_audit'],seals=audits)
    for name,data in [('parameters.json',model_path.read_bytes()),('training.json',(json.dumps(result,ensure_ascii=False,indent=2)+'\n').encode('utf-8'))]:
        path=folder/name
        if path.exists() and path.read_bytes()!=data:raise ValueError('Accepted meta artifact differs; allocate a new identifier')
        if not path.exists():path.write_bytes(data)
    return result


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('parameters');parser.add_argument('--plan',required=True)
    args=parser.parse_args();print(json.dumps(import_parameters(args.parameters,args.plan)))
