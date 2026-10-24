"""Verify fixed overlap diagnostics and keep their aggregate evidence."""

import hashlib
import json
import math
from pathlib import Path
import sys


def run(path):
    root=Path(__file__).resolve().parents[1]
    state=json.loads(Path(path).read_text(encoding='utf-8'))
    plans=[p for p in (root/'configs').glob('*.json')
           if json.loads(p.read_text(encoding='utf-8')).get('plan_id')==state['plan_id']]
    if len(plans)!=1 or hashlib.sha256(plans[0].read_bytes()).hexdigest()!=state['plan_sha256']:
        raise ValueError('Unmatched causality plan')
    plan=json.loads(plans[0].read_text(encoding='utf-8'))
    if state['status']!='complete' or state['script_sha256']!=plan['script_sha256']:
        raise ValueError('Causality run has not completed with the registered script')
    archived=root/'experiments'/state['plan_id']/'source/run_slot_causality.py'
    if hashlib.sha256(archived.read_bytes()).hexdigest()!=plan['script_sha256']:
        raise ValueError('Causality script fingerprint changed')
    expected={item['experiment']:item for item in plan['candidates']}
    if {case['experiment'] for case in state['completed']}!=set(expected) or len(state['completed'])!=len(expected):
        raise ValueError('Incomplete candidate checks')
    for case in state['completed']:
        entry=expected[case['experiment']]
        digest=hashlib.sha256((root/f"notebooks/candidates/{case['experiment']}/factor.ipynb").read_bytes()).hexdigest()
        if digest!=entry['notebook_sha256'] or digest!=case['notebook_sha256']:
            raise ValueError('Causality evidence refers to different factor code')
        if not math.isfinite(case['compute_seconds']) or case['compute_seconds']<=0:
            raise ValueError('Invalid execution duration')
        checks={check['request']:check for check in case['checks']}
        if set(checks)!={'prefix','suffix'} or len(case['checks'])!=2:
            raise ValueError('Incomplete overlap checks')
        for label,start,end in [('prefix',plan['start'],plan['prefix_end']),('suffix',plan['suffix_start'],plan['end'])]:
            check=checks[label]
            if check['start']!=start or check['end']!=end or not isinstance(check['rows'],int) or check['rows']<=0:
                raise ValueError('Unexpected overlap interval or row count')
            if not check['monthly_training_audits_equal'] or not math.isfinite(check['max_absolute_difference']) or not 0<=check['max_absolute_difference']<=plan['absolute_tolerance']:
                raise ValueError('Overlap or training audit changed')
    public={key:state[key] for key in ('plan_id','plan_sha256','script_sha256','status','completed','completed_at','process_peak_rss_mb')}
    (root/'experiments'/state['plan_id']/'diagnostics.json').write_text(json.dumps(public,indent=2)+'\n',encoding='utf-8')
    print(json.dumps({'status':public['status'],'overlap_checks':sum(len(case['checks']) for case in public['completed']),
                      'maximum_difference':max(check['max_absolute_difference'] for case in public['completed'] for check in case['checks'])}))


if __name__=='__main__':
    run(sys.argv[1])
