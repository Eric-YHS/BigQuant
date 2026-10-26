"""Accept portable annual LambdaRank heads and their causal training evidence."""

import argparse
import json
import re
from pathlib import Path

import pandas as pd

from import_zr_full135 import finite,positive,timestamp,feature_names
from import_zr_refit_parameters import verify_tree
from train_zr_all_rank import PARAMS,DESIGN,FULL135_SHA,sha


ROOT=Path(__file__).resolve().parents[1]
PARENT_SHA='aa13698198b11fddd754b4bc793984b016e1b553380ea375321348a060fa6644'
PLAN_FIELDS={'plan_id','created_at','script_sha256','history_window','num_threads','cache_directory',
    'cache_manifest_sha256','cache_plan','cache_builder','causal_trainer','full135_trainer','output','feature_eligibility_audit'}
RECORD_FIELDS={'seal','cutoff','available_from','window_start','earliest_origin','latest_origin','latest_endpoint',
    'latest_risk_source','ranking_audit','trees','tree_export_max_absolute_difference','head_tree_counts'}
AUDIT_FIELDS={'mature_rows','training_rows','group_count','min_group_size','max_group_size','dropped_rows',
    'dropped_groups','tied_groups','top_relevance_counts','reverse_relevance_counts','selected_row_key_sha256',
    'group_sizes_sha256','top_labels_sha256'}


def validate_model(model,features,baseline):
    if set(model)!={'plan_id','status','features','params','design','provenance','seals'} or model['status']!='complete':
        raise ValueError('Complete all five annual ranking seals')
    if model['features']!=features or model['params']!=PARAMS or model['design']!=DESIGN:
        raise ValueError('Fixed ordered inputs or symmetric LambdaRank design differs')
    if [r['seal'] for r in model['seals']]!=[2022,2023,2024,2025,2026]:raise ValueError('Expected exactly the five annual seals')
    audits=[]
    for record,parent,year in zip(model['seals'],baseline['seals'],[2022,2023,2024,2025,2026]):
        if set(record)!=RECORD_FIELDS:raise ValueError('Unexpected ranking seal fields')
        if parent['seal']!=year:raise ValueError('Early reference seal differs')
        for name in ['cutoff','available_from','window_start','earliest_origin','latest_origin','latest_endpoint','latest_risk_source']:
            if timestamp(record[name])!=timestamp(parent[name]):raise ValueError('Mature early prefix boundary differs: '+name)
        cutoff=pd.Timestamp(year=year,month=1,day=1)
        if not pd.Timestamp('2021-01-01')<=timestamp(record['earliest_origin'])<=timestamp(record['latest_origin'])<timestamp(record['latest_endpoint'])<cutoff:
            raise ValueError('Future training label or origin entered the early seal')
        if not timestamp(record['latest_risk_source'])<timestamp(record['latest_origin']).normalize():
            raise ValueError('Risk exposures must precede origin dates')
        a=record['ranking_audit']
        if set(a)!=AUDIT_FIELDS:raise ValueError('Unexpected ranking group evidence')
        if not all(positive(a[k]) for k in ['mature_rows','training_rows','group_count','min_group_size','max_group_size']):
            raise ValueError('Positive exhaustive group dimensions required')
        if not all(isinstance(a[k],int) and not isinstance(a[k],bool) and a[k]>=0 for k in ['dropped_rows','dropped_groups','tied_groups']):
            raise ValueError('Invalid dropped or tied group dimensions')
        if (a['mature_rows']!=parent['training_rows'] or a['training_rows']+a['dropped_rows']!=a['mature_rows']
                or not 30<=a['min_group_size']<=a['max_group_size']<=300
                or not a['group_count']*a['min_group_size']<=a['training_rows']<=a['group_count']*a['max_group_size']
                or not a['dropped_groups']<=a['dropped_rows']<=29*a['dropped_groups'] or a['tied_groups']>a['group_count']):
            raise ValueError('Group dimensions differ from mature keyed baseline rows')
        for key in ['top_relevance_counts','reverse_relevance_counts']:
            counts=a[key]
            if not isinstance(counts,list) or len(counts)!=5 or not all(isinstance(v,int) and not isinstance(v,bool) and v>=0 for v in counts) or sum(counts)!=a['training_rows']:
                raise ValueError('Five ordinal label counts must cover the training groups')
        if a['reverse_relevance_counts']!=a['top_relevance_counts'][::-1]:raise ValueError('Reverse labels differ from 4 minus top labels')
        for key in ['selected_row_key_sha256','group_sizes_sha256','top_labels_sha256']:
            if not isinstance(a[key],str) or not re.fullmatch('[0-9a-f]{64}',a[key]):raise ValueError('Require ranking key/group/label digests')
        counts=record['head_tree_counts']
        if set(counts)!={'top','reverse'} or any(not isinstance(v,int) or isinstance(v,bool) or not 1<=v<=120 for v in counts.values()):
            raise ValueError('Actual head tree counts must fit the fixed 120 rounds')
        if len(record['trees'])!=sum(counts.values()):raise ValueError('Combined tree count differs')
        for tree in record['trees']:verify_tree(tree,135,max_leaves=15)
        errors=record['tree_export_max_absolute_difference']
        if set(errors)!={'top','reverse','combined'} or any(not finite(v) or not 0<=v<1e-8 for v in errors.values()):
            raise ValueError('Actual individual and combined model exports must agree below 1e-8')
        audits.append({k:v for k,v in record.items() if k!='trees'})
    return audits


def verify_provenance(model,plan,plan_path):
    if set(plan)!=PLAN_FIELDS or plan['history_window']!='all_history' or plan['num_threads']!=2 or model['plan_id']!=plan['plan_id']:
        raise ValueError('Register the complete fixed early ranking plan')
    folder=ROOT/'experiments'/plan['plan_id']/'source'
    if sha(folder/Path(plan_path).name)!=sha(plan_path):raise ValueError('Frozen ranking plan differs')
    trainer=ROOT/'scripts/train_zr_all_rank.py'
    if sha(trainer)!=plan['script_sha256'] or sha(folder/trainer.name)!=plan['script_sha256']:
        raise ValueError('Frozen ranking trainer differs')
    for key in ['cache_plan','cache_builder','causal_trainer','full135_trainer']:
        item=plan[key]
        if set(item)!={'path','sha256'} or Path(item['path']).name!=item['path']:raise ValueError('Flat registered dependency required')
        local=ROOT/('configs' if key=='cache_plan' else 'scripts')/item['path']
        if sha(local)!=item['sha256'] or sha(folder/item['path'])!=item['sha256']:raise ValueError('Causal dependency differs: '+key)
    if plan['full135_trainer']['sha256']!=FULL135_SHA:raise ValueError('Pinned cache verifier differs')
    cache_plan=json.loads((folder/plan['cache_plan']['path']).read_text(encoding='utf-8'))
    path=ROOT/'experiments'/cache_plan['plan_id']/'manifest.json'
    if sha(path)!=plan['cache_manifest_sha256']:raise ValueError('Pinned complete keyed manifest differs')
    manifest=json.loads(path.read_text(encoding='utf-8'));context=manifest['context']
    if (manifest['status']!='complete' or len(manifest['months'])!=60 or context['features']!=model['features']
            or context['exposure_lag_market_days']!=2 or context['target_pool']!='official PIT pool at origin'
            or context['feature_pool']!='raw observed source universe'
            or context['plan_sha256']!=plan['cache_plan']['sha256'] or context['script_sha256']!=plan['cache_builder']['sha256']
            or context['sources']!=cache_plan['sources']):raise ValueError('Keyed cache source, pool or lag2 conventions differ')
    expected=dict(plan_sha256=sha(plan_path),script_sha256=plan['script_sha256'],cache_manifest_sha256=plan['cache_manifest_sha256'],
        row_key_sha256=manifest['row_key_sha256'],cache_files=manifest['files'],cache_context=context,
        **{key:plan[key] for key in ['cache_plan','cache_builder','causal_trainer','full135_trainer','feature_eligibility_audit']})
    if model['provenance']!=expected:raise ValueError('Rank model provenance differs from registered keyed training')
    item=plan['feature_eligibility_audit'];audit_path=folder/item['path']
    if sha(audit_path)!=item['sha256']:raise ValueError('Early eligibility audit differs')
    audit=json.loads(audit_path.read_text(encoding='utf-8'))
    source=ROOT/'experiments'/audit['source']['file']
    if sha(source)!=audit['source']['sha256'] or sha(folder/'early_seal_source_availability.json')!=audit['source']['sha256']:
        raise ValueError('Independent prefix source availability differs')
    evidence=json.loads(source.read_text(encoding='utf-8'))
    if audit['status']!='complete' or set(audit['scopes'])!={'2022','2023','2024','2025','2026'}:raise ValueError('Complete independent early eligibility audits')
    for year in [2022,2023,2024,2025,2026]:
        months=[m for m in evidence['months'] if timestamp(m['start'])<pd.Timestamp(year=year,month=1,day=1)]
        if len(months)!=12*(year-2021):raise ValueError('Independent eligibility prefix length differs')
        total=sum(m['present_rows'] for m in months);names=months[0]['feature_names']
        counts={k:sum(m['finite_counts'][k] for m in months) for k in names}
        expected=dict(months=len(months),latest_source_month=months[-1]['start'],present_rows=total,finite_counts=counts,
            finite_rates={k:v/total for k,v in counts.items()},selected_feature_names=[k for k in names if counts[k]/total>.9],selected_order_matches_actual=True)
        if audit['scopes'][str(year)]!=expected or expected['selected_feature_names']!=model['features']:
            raise ValueError('Early feature eligibility differs from independently reconstructed prefix')


def import_parameters(model_path,plan_path):
    model_path,plan_path=Path(model_path),Path(plan_path)
    if not model_path.is_file():return dict(status='waiting',pending=['completed_early_rank_parameters'])
    model=json.loads(model_path.read_text(encoding='utf-8'));plan=json.loads(plan_path.read_text(encoding='utf-8'))
    parent=ROOT/'notebooks/candidates/M055/factor.ipynb'
    if sha(parent)!=PARENT_SHA:raise ValueError('Frozen M055 differs')
    baseline_path=ROOT/'experiments/zr-full135-early-seals-fit-20261026-dv/parameters.json'
    # Its accepted source and maturity evidence are checked by the original independent importer.
    from import_zr_early_seals import import_parameters as import_baseline
    import_baseline(baseline_path,ROOT/'configs/zr_early_seals_training_plan.json')
    baseline=json.loads(baseline_path.read_text(encoding='utf-8'))
    from import_zr_full135 import import_parameters as import_late
    late_path=ROOT/'experiments/zr-full135-all-fit-20261026-df/parameters.json'
    import_late(late_path,ROOT/'configs/zr_full135_all_training_v2_plan.json')
    baseline['seals']+=json.loads(late_path.read_text(encoding='utf-8'))['seals']
    audits=validate_model(model,feature_names(parent),baseline);verify_provenance(model,plan,plan_path)
    target=ROOT/'experiments'/plan['plan_id'];target.mkdir(parents=True,exist_ok=True)
    result=dict(plan_id=plan['plan_id'],status='complete',model_sha256=sha(model_path),plan_sha256=sha(plan_path),
        importer_sha256=sha(__file__),parent_notebook_sha256=PARENT_SHA,params=PARAMS,design=DESIGN,
        provenance=model['provenance'],seals=audits)
    artifacts={'parameters.json':model_path.read_bytes(),'training.json':(json.dumps(result,ensure_ascii=False,indent=2)+'\n').encode('utf-8')}
    for name,value in artifacts.items():
        path=target/name
        if path.exists() and path.read_bytes()!=value:raise ValueError('Accepted ranking artifact differs; allocate a new identifier')
        if not path.exists():path.write_bytes(value)
    return result


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('parameters');parser.add_argument('--plan',required=True)
    args=parser.parse_args();print(json.dumps(import_parameters(args.parameters,args.plan)))
