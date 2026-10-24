"""Verify full-range runtime and annual inference evidence before local import."""

import hashlib
import json
import math
from pathlib import Path

from import_validation_state import check_cpu_months


CASE_FIELDS=('case_id','experiment','year','role','notebook','notebook_sha256','start','end','rows','sections',
             'min_rows_per_section','metrics','metric_differences_from_annual','ic_within_tolerance',
             'all_metrics_within_1e_8','monthly_audit_equal','cpu_model_audit','compute_seconds','evaluation_seconds',
             'raw_diagnostics_seconds','raw_sections','daily_first','daily_last','raw_inference_by_block_days',
             'completed_at','process_rss_mb')


def validate_records(state,plan):
    references={item['case_id']:item for item in plan['annual_reference_cases']}
    seen=set()
    for case in state['completed']:
        if case['case_id'] not in references or case['case_id'] in seen:
            raise ValueError('Unexpected or repeated annual diagnostic case')
        seen.add(case['case_id'])
        reference=references[case['case_id']]
        if (case['notebook_sha256']!=plan['notebook_sha256'] or case['experiment']!=plan['experiment']
                or (case['start'],case['end'],case['rows'])!=(reference['start'],reference['end'],reference['rows'])):
            raise ValueError('Annual scope differs from its fixed reference')
        check_cpu_months(case)
        if case['cpu_model_audit']!=reference['cpu_model_audit'] or not case['monthly_audit_equal']:
            raise ValueError('Monthly evidence differs from the independent annual run')
        differences={key:case['metrics'][key]-value for key,value in reference['metrics'].items()}
        if not all(math.isfinite(value) for value in case['metrics'].values()):
            raise ValueError('Nonfinite official metric')
        if any(not math.isclose(value,case['metric_differences_from_annual'][key],abs_tol=1e-12) for key,value in differences.items()):
            raise ValueError('The reported official metric difference is inconsistent')
        if case['ic_within_tolerance']!=(abs(differences['ic_mean'])<=plan['official_ic_tolerance']):
            raise ValueError('The IC consistency flag is inconsistent')
        if case['all_metrics_within_1e_8']!=all(abs(value)<=1e-8 for value in differences.values()):
            raise ValueError('The five-metric consistency flag is inconsistent')
        if state['status']=='complete' and not case['ic_within_tolerance']:
            raise ValueError('A completed request failed its consistency requirement')
        inferred=case['raw_inference_by_block_days']
        if set(inferred)!={str(block) for block in plan['settings']['block_trading_days']}:
            raise ValueError('Bootstrap settings differ from the registered plan')
        for block,value in inferred.items():
            if (value['days']<20 or value['bootstrap_block_trading_days']!=int(block)
                    or value['bootstrap_samples']!=plan['settings']['bootstrap_samples']
                    or value['bootstrap_seed']!=plan['settings']['seed']
                    or not math.isfinite(value['mean_daily_rank_ic'])):
                raise ValueError('Invalid daily inference evidence')
            lo,hi=value['bootstrap_ci95']
            if not -1<=lo<=hi<=1:
                raise ValueError('Invalid block-bootstrap interval')
        values=list(inferred.values())
        if any(value['days']!=values[0]['days'] or abs(value['mean_daily_rank_ic']-values[0]['mean_daily_rank_ic'])>1e-12 for value in values):
            raise ValueError('The two block lengths do not use the same daily series')
    if state['status']=='complete' and seen!=set(references):
        raise ValueError('A completed full request is missing an annual case')
    profile_fields=('full_request_rows','full_request_sections','full_request_compute_seconds',
                    'factor_return_rss_mb','process_peak_rss_mb','cpu_model_audit')
    if state['status']=='complete' and any(key not in state for key in profile_fields):
        raise ValueError('A completed full request lacks its runtime profile')
    if 'full_request_rows' in state:
        if any(key not in state for key in profile_fields):
            raise ValueError('Incomplete full-request runtime evidence')
        for key in ('full_request_compute_seconds','factor_return_rss_mb','process_peak_rss_mb'):
            if not isinstance(state[key],(int,float)) or not math.isfinite(state[key]) or state[key]<=0:
                raise ValueError('Invalid full-request runtime measurement')
        if state['process_peak_rss_mb']<state['factor_return_rss_mb']:
            raise ValueError('Peak memory is lower than a recorded resident measurement')
        if state['full_request_rows']!=sum(case['rows'] for case in references.values()):
            raise ValueError('Full-range output rows differ from the annual references')
        if state['full_request_sections']!=sum(case['sections'] for case in references.values()):
            raise ValueError('Full-range output sections differ from the annual references')
        check_cpu_months(dict(rows=state['full_request_rows'],start=plan['start'],end=plan['end'],
                             cpu_model_audit=state['cpu_model_audit']))
        expected=[month for case in references.values() for month in case['cpu_model_audit']]
        if state['cpu_model_audit']!=expected:
            raise ValueError('Full-range monthly evidence differs from annual references')


def import_state(path):
    root=Path(__file__).resolve().parents[1]
    state=json.loads(Path(path).read_text(encoding='utf-8'))
    plan_paths=[path for path in (root/'configs').glob('*.json') if json.loads(path.read_text(encoding='utf-8')).get('plan_id')==state['plan_id']]
    if len(plan_paths)!=1 or hashlib.sha256(plan_paths[0].read_bytes()).hexdigest()!=state['plan_sha256']:
        raise ValueError('Registered full-range plan fingerprint mismatch')
    plan=json.loads(plan_paths[0].read_text(encoding='utf-8'))
    for relative,key in [('scripts/run_cpu_scope_diagnostics.py','script_sha256'),
                         ('src/gifp_factor/statistics.py','statistics_sha256'),
                         (f"notebooks/candidates/{plan['experiment']}/factor.ipynb",'notebook_sha256')]:
        digest=hashlib.sha256((root/relative).read_bytes()).hexdigest()
        if digest!=state[key] or digest!=plan[key]:
            raise ValueError('Registered diagnostic source fingerprint mismatch')
    if state['settings']!=plan['settings'] or state['label_usage']!='retrospective_evaluation_only':
        raise ValueError('Unexpected inference scope')
    validate_records(state,plan)
    fields=('plan_id','plan_sha256','status','notebook_sha256','script_sha256','statistics_sha256','scope',
            'label_usage','settings','full_request_compute_seconds','full_request_rows','full_request_sections',
            'cpu_model_audit','factor_return_rss_mb','process_peak_rss_mb')
    public={key:state[key] for key in fields if key in state}
    public['completed']=[{key:case[key] for key in CASE_FIELDS if key in case} for case in state['completed']]
    if state['status']=='failed':
        public['failure']=dict(type=state.get('error_type'),case_id=state.get('current_case'),phase=state.get('phase'))
    folder=root/'experiments'/state['plan_id']
    folder.mkdir(exist_ok=True)
    (folder/'results.json').write_text(json.dumps(public,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(dict(plan=state['plan_id'],status=state['status'],annual_cases=len(state['completed']))))


if __name__=='__main__':
    import sys
    import_state(sys.argv[1])
