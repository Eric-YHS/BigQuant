"""Independently accept M045 learned parameters and aggregate state evidence."""

import argparse
import calendar
from datetime import datetime
import hashlib
import importlib.util
import json
from pathlib import Path
import re

import import_zr_refit_parameters as base

ROOT=Path(__file__).resolve().parents[1]
DEPENDENCY_SHA256='640fcc9431724e4721969044b4b036cfa893fd710e810f4c5d6af8fd92400d6b'
if hashlib.sha256(Path(base.__file__).read_bytes()).hexdigest()!=DEPENDENCY_SHA256:
    raise ValueError('Frozen model-validation dependency changed')
STATE_FIELDS=['market_breadth_raw','market_return_raw']
TIMES={'0945','1000','1015','1030','1045','1100','1115','1130','1315','1330','1345','1400','1415','1430','1445','1500'}
QUALITY_FIELDS={'sections','start','end','min_valid_names','max_valid_names','below_180_sections',
    'valid_names_histogram','minimum_valid_names','columns','feature_names','storage'}
PROVENANCE_FIELDS={'plan_sha256','script_sha256','market_helper_sha256','baseline_model_sha256',
    'baseline_trainer_sha256','causal_training','cache_sha256','cache_manifest_sha256','state_context',
    'state_manifest_sha256','state_month_quality','extended_x_sha256','raw_state_features',
    'state_normalization','linear_component','state_lookup'}


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def json_bytes(value):
    return (json.dumps(value,indent=2,ensure_ascii=False)+'\n').encode('utf-8')


def is_digest(value):
    return isinstance(value,str) and re.fullmatch('[0-9a-f]{64}',value) is not None


def validate_quality(quality,first,last):
    if not isinstance(quality,dict) or set(quality)!=QUALITY_FIELDS:
        raise ValueError('Expected only declared market-state quality aggregates')
    if (not base.positive_integer(quality['sections'])
            or type(quality['minimum_valid_names']) is not int or quality['minimum_valid_names']!=30
            or quality['columns']!=['date','valid_names',*STATE_FIELDS]
            or quality['feature_names']!=STATE_FIELDS
            or quality['storage']!='float32 raw states; no cross-sectional standardization'):
        raise ValueError('State schema, sample floor or raw storage differs')
    a,b=base.timestamp(quality['start']),base.timestamp(quality['end'])
    if not first<=a<=b<=last:
        raise ValueError('Market-state quality timestamps leave the registered interval')
    for value in (a,b):
        if value.strftime('%H%M') not in TIMES or value.second or value.microsecond:
            raise ValueError('Market-state quality has an illegal sampling time')
    histogram=quality['valid_names_histogram']
    if (not isinstance(histogram,dict) or not histogram
            or not all(isinstance(key,str) and key.isdigit() and str(int(key))==key
                and 30<=int(key)<=300 and base.positive_integer(count) for key,count in histogram.items())):
        raise ValueError('Market-state valid-name histogram is invalid')
    if (sum(histogram.values())!=quality['sections']
            or type(quality['min_valid_names']) is not int or type(quality['max_valid_names']) is not int
            or quality['min_valid_names']!=min(map(int,histogram))
            or quality['max_valid_names']!=max(map(int,histogram))
            or type(quality['below_180_sections']) is not int
            or quality['below_180_sections']!=sum(count for key,count in histogram.items() if int(key)<180)):
        raise ValueError('Market-state histogram, sample range or low-coverage counts disagree')


def validate_months(months,context,manifest_hash):
    expected=[f'{year}{month:02d}' for year in range(2021,2026) for month in range(1,13)]
    if not isinstance(months,list) or len(months)!=60:
        raise ValueError('Require all sixty monthly state-quality records')
    manifest=dict(context=context,months={})
    for record,month in zip(months,expected):
        if (set(record)!={'month','sha256','quality'} or record['month']!=month
                or not is_digest(record['sha256'])):
            raise ValueError('Monthly state identities or file fingerprints differ')
        year,number=int(month[:4]),int(month[4:])
        validate_quality(record['quality'],datetime(year,number,1),
            datetime(year,number,calendar.monthrange(year,number)[1],23,59,59,999999))
        manifest['months'][month]={key:record[key] for key in ('sha256','quality')}
    if hashlib.sha256(json_bytes(manifest)).hexdigest()!=manifest_hash:
        raise ValueError('Reconstructed state manifest fingerprint differs')


def accepted_baseline(plan,baseline_path):
    baseline_path=Path(baseline_path)
    baseline=read(baseline_path)
    if sha(baseline_path)!=plan['baseline_model']['sha256']:
        raise ValueError('Registered baseline parameter fingerprint differs')
    accepted=ROOT/'experiments'/baseline['plan_id']
    evidence=read(accepted/'training.json')
    if (evidence['status']!='complete' or evidence['model_sha256']!=sha(baseline_path)
            or sha(accepted/'parameters.json')!=sha(baseline_path)):
        raise ValueError('Independently accepted causal baseline is required')
    matches=[path for path in (ROOT/'configs').glob('*.json') if read(path).get('plan_id')==baseline['plan_id']]
    if len(matches)!=1:
        raise ValueError('Expected exactly one registered causal baseline plan')
    path=matches[0]
    registered=read(path)
    folder=accepted/'source'
    if sha(path)!=evidence['plan_sha256'] or sha(folder/path.name)!=evidence['plan_sha256']:
        raise ValueError('Causal baseline plan differs from accepted frozen source')
    base.verify_sources(registered,folder,Path(plan['baseline_trainer']['path']).name,root=ROOT)
    names=base.original_feature_names(ROOT/'team_factors/zr_v2_linear_gbdt/factor.ipynb')
    base.validate_causal_provenance(baseline['provenance'],registered,sha(path),names)
    base.validate_models(baseline,names,dict(base.BASE_PARAMS,num_threads=registered.get('num_threads',4)))
    if baseline['provenance']['script_sha256']!=plan['baseline_trainer']['sha256']:
        raise ValueError('Market baseline trainer lineage differs')
    return baseline


def validate_parameters(model,state,plan,plan_hash,baseline,context):
    if (set(model)!=(base.MODEL_FIELDS-{'feature_validity'})
            or model['plan_id']!=plan['plan_id'] or set(model['provenance'])!=PROVENANCE_FIELDS):
        raise ValueError('Unexpected market model identity or provenance schema')
    provenance=model['provenance']
    expected=dict(plan_sha256=plan_hash,script_sha256=plan['script_sha256'],
        market_helper_sha256=plan['market_helper']['sha256'],baseline_model_sha256=plan['baseline_model']['sha256'],
        baseline_trainer_sha256=plan['baseline_trainer']['sha256'],causal_training=baseline['provenance'],
        cache_sha256=plan['cache_sha256'],cache_manifest_sha256=plan['cache_manifest_sha256'],state_context=context,
        raw_state_features=STATE_FIELDS,state_normalization='raw float32; bypass stock cross-sectional zscore',
        linear_component='original73 copied exactly; both raw state coefficients fixed zero',
        state_lookup='origin timestamp; no label or endpoint used to construct states')
    if any(provenance[key]!=value for key,value in expected.items()):
        raise ValueError('Market-state training lineage or raw feature construction differs')
    if (set(plan['cache_sha256'])!={'x','y','origins','endpoints','risk_dates'}
            or not all(is_digest(value) for value in plan['cache_sha256'].values())
            or hashlib.sha256(json_bytes(baseline['provenance'])).hexdigest()!=plan['cache_manifest_sha256']
            or not is_digest(provenance['extended_x_sha256']) or not is_digest(provenance['state_manifest_sha256'])):
        raise ValueError('Fixed baseline or extended market-state cache fingerprints differ')
    threads=plan['num_threads']
    if not base.positive_integer(threads):
        raise ValueError('Register a positive training thread count')
    audits=base.validate_models(model,baseline['features']+STATE_FIELDS,dict(baseline['params'],num_threads=threads))
    for record,parent in zip(model['seals'],baseline['seals']):
        if any(record[key]!=parent[key] for key in base.SEAL_FIELDS-{'trees','tree_export_max_absolute_difference','linear'}):
            raise ValueError('Market seals changed the mature baseline training sample')
        if record['linear']!={**parent['linear'],**{key:[0.]*16 for key in STATE_FIELDS}}:
            raise ValueError('Market model must preserve all 73 linear features and append two zero coefficients')
    validate_months(provenance['state_month_quality'],context,provenance['state_manifest_sha256'])
    if (set(state)!={'plan_id','status','context','months','completed_seals'}
            or state['status']!='complete' or state['plan_id']!=plan['plan_id'] or state['context']!=context
            or state['months']!=provenance['state_month_quality']
            or state['completed_seals']!=[{key:value for key,value in record.items() if key not in {'linear','trees'}}
                for record in model['seals']]):
        raise ValueError('Independent aggregate state differs from complete model months or seals')
    return audits


def import_parameters(model_path,model_sha256,state_path,plan_path,baseline_path):
    model_path,state_path,plan_path=map(Path,(model_path,state_path,plan_path))
    if not is_digest(model_sha256) or sha(model_path)!=model_sha256:
        raise ValueError('Downloaded complete model differs from the independently captured exact SHA256')
    plan=read(plan_path)
    folder=ROOT/'experiments'/plan['plan_id']/'source'
    if (plan['start'],plan['end'])!=('2021-01-01','2025-12-31') or sha(folder/plan_path.name)!=sha(plan_path):
        raise ValueError('Market training plan differs from its frozen scope or source')
    for name,path,expected in [
        ('train_zr_market_state.py',ROOT/'scripts/train_zr_market_state.py',plan['script_sha256']),
        (Path(plan['market_helper']['path']).name,ROOT/'src/gifp_factor/zr_market_state.py',plan['market_helper']['sha256'])]:
        if sha(path)!=expected or sha(folder/name)!=expected:
            raise ValueError('Frozen market trainer or helper differs from the registered implementation')
    helper_spec=importlib.util.spec_from_file_location('accepted_market_state_helper',folder/Path(plan['market_helper']['path']).name)
    helper=importlib.util.module_from_spec(helper_spec)
    helper_spec.loader.exec_module(helper)
    if plan['datasources']['instruments']!='cpt_gifp_2026_instruments' or helper.STATE_FIELDS!=STATE_FIELDS:
        raise ValueError('Expected the official historical pool and two fixed market-state fields')
    context=dict(plan_sha256=sha(plan_path),script_sha256=plan['script_sha256'],
        helper_sha256=plan['market_helper']['sha256'],datasources=plan['datasources'],
        state_sql_sha256=hashlib.sha256(helper.market_state_sql(plan['datasources']['bar1m'],plan['datasources']['instruments']).encode()).hexdigest(),
        start=plan['start'],end=plan['end'])
    short_path=folder.parent/'sql-check.json'
    short=read(short_path)
    if (set(short)!={'status','context','range','quality','states_sha256'} or short['status']!='complete'
            or short['context']!=context or short['range']!=plan['sql_check'] or not is_digest(short['states_sha256'])):
        raise ValueError('Registered independent short SQL check differs')
    first,last=[datetime.fromisoformat(plan['sql_check'][key]) for key in ('start','end')]
    validate_quality(short['quality'],first,last.replace(hour=23,minute=59,second=59,microsecond=999999))
    baseline=accepted_baseline(plan,baseline_path)
    model,state=read(model_path),read(state_path)
    audits=validate_parameters(model,state,plan,sha(plan_path),baseline,context)
    summary=dict(plan_id=plan['plan_id'],status='complete',model_sha256=model_sha256,plan_sha256=sha(plan_path),
        importer_sha256=sha(__file__),validation_dependency_sha256=DEPENDENCY_SHA256,
        features=model['features'],feature_count=75,params=model['params'],num_boost_round=120,
        linear_ridge=50.,component_weights=model['component_weights'],provenance=model['provenance'],seals=audits,
        aggregate_state_sha256=sha(state_path),short_sql_check_sha256=sha(short_path),
        state_quality_months=60,baseline_model_sha256=sha(baseline_path))
    target=folder.parent
    destinations={target/'parameters.json':model_path.read_bytes(),target/'training.json':json_bytes(summary),
        target/'training-state.json':state_path.read_bytes()}
    for path,payload in destinations.items():
        if path.exists() and path.read_bytes()!=payload:
            raise ValueError('Existing accepted model or training evidence differs; use a new experiment')
    for path,payload in destinations.items():
        if not path.exists():
            path.write_bytes(payload)
    print(json.dumps(dict(plan_id=plan['plan_id'],status='complete',model_sha256=model_sha256,feature_count=75)))
    return summary


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('model')
    parser.add_argument('--model-sha256',required=True)
    parser.add_argument('--state',required=True)
    parser.add_argument('--plan',default=str(ROOT/'configs/zr_market_training_plan.json'))
    parser.add_argument('--baseline-parameters',default=str(ROOT/'experiments/zr-v2-clipped-fit-20261025-cd/parameters.json'))
    args=parser.parse_args()
    import_parameters(args.model,args.model_sha256,args.state,args.plan,args.baseline_parameters)
