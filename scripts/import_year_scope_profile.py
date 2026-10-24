"""Match full-request coverage and model audits to annual platform runs."""

import hashlib
import json
import math
from pathlib import Path
import sys

from import_validation_state import check_year_months


def run(path):
    root=Path(__file__).resolve().parents[1]
    state=json.loads(Path(path).read_text(encoding='utf-8'))
    plans=[p for p in (root/'configs').glob('*.json')
           if json.loads(p.read_text(encoding='utf-8')).get('plan_id')==state['plan_id']]
    if len(plans)!=1 or hashlib.sha256(plans[0].read_bytes()).hexdigest()!=state['plan_sha256']:
        raise ValueError('Unmatched full-request plan')
    plan=json.loads(plans[0].read_text(encoding='utf-8'))
    archived=root/'experiments'/state['plan_id']/'source/run_year_scope_profile.py'
    if hashlib.sha256(archived.read_bytes()).hexdigest()!=state['script_sha256'] or state['script_sha256']!=plan['script_sha256']:
        raise ValueError('Full-request profile source changed')
    digest=hashlib.sha256((root/f"notebooks/candidates/{plan['experiment']}/factor.ipynb").read_bytes()).hexdigest()
    if digest!=state['notebook_sha256'] or digest!=plan['notebook_sha256']:
        raise ValueError('Full-request candidate differs')
    annual=json.loads((root/'experiments'/plan['reference_plan']/'results.json').read_text(encoding='utf-8'))
    if state['status']!='complete' or annual['status']!='complete':
        raise ValueError('Finish the full request and annual reference plan')
    cases=sorted(annual['completed'],key=lambda item:item['start'])
    expected=[dict(year=int(item['start'][:4]),rows=item['rows'],sections=item['sections']) for item in cases]
    if state['yearly_coverage']!=expected or state['rows']!=sum(item['rows'] for item in cases) or state['sections']!=sum(item['sections'] for item in cases):
        raise ValueError('Full-request coverage differs from annual runs')
    audits=[month for item in cases for month in item['year_model_audit']]
    if state['year_model_audit']!=audits:
        raise ValueError('Full-request monthly model audits differ from annual runs')
    check_year_months(dict(state,start=plan['start'],end=plan['end']))
    for key in ('compute_seconds','factor_return_rss_mb','process_peak_rss_mb'):
        if not math.isfinite(state[key]) or state[key]<=0:
            raise ValueError('Invalid runtime profile measurement')
    if state['factor_return_rss_mb']>state['process_peak_rss_mb']:
        raise ValueError('Recorded resident memory exceeds process peak')
    fields=('plan_id','plan_sha256','script_sha256','notebook_sha256','status','rows','sections',
            'min_rows_per_section','yearly_coverage','year_model_audit','compute_seconds',
            'factor_return_rss_mb','process_peak_rss_mb','started_at','completed_at')
    public={key:state[key] for key in fields}
    public.update(reference_plan=plan['reference_plan'],annual_coverage_equal=True,monthly_audit_equal=True)
    destination=root/'experiments'/state['plan_id']/'profile.json'
    destination.write_text(json.dumps(public,indent=2)+'\n',encoding='utf-8')
    print(json.dumps({key:public[key] for key in ('status','rows','sections','compute_seconds','process_peak_rss_mb','monthly_audit_equal')}))


if __name__=='__main__':
    run(sys.argv[1])
