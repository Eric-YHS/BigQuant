"""Accept the fixed algorithm screen and its original source/control lineage."""

import argparse
import hashlib
import json
import math
from pathlib import Path


ROOT=Path(__file__).resolve().parents[1]
METRICS={'ic_mean','ic_ir','sharpe_ratio','turnover','max_drawdown'}


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def accept(state_path,plan_path):
    state_path,plan_path=Path(state_path),Path(plan_path)
    state=json.loads(state_path.read_bytes());plan=json.loads(plan_path.read_bytes())
    if state['status']!='complete' or state['plan_id']!=plan['plan_id'] or state['plan_sha256']!=sha(plan_path):
        raise ValueError('Complete the exact registered algorithm screen')
    folder=ROOT/'experiments'/plan['plan_id'];source=folder/'source'
    if sha(source/plan_path.name)!=sha(plan_path):raise ValueError('Frozen screen plan changed')
    for name,digest in plan['sources'].items():
        local=ROOT/'src/gifp_factor'/name if name=='consensus_blend.py' else ROOT/'scripts'/name
        if sha(local)!=digest or sha(source/name)!=digest:raise ValueError('Frozen algorithm source changed: '+name)
    control=json.loads((ROOT/'experiments/full135-research-m048-20261026-dk/results.json').read_bytes())
    reference=next(c for c in control['completed'] if c['case_id']=='M036-PRIMARY24_25')
    old_plan=json.loads((ROOT/'configs/full135_research_m048_plan.json').read_bytes())
    if plan['window']!=old_plan['calculation_window'] or plan['base']!=old_plan['base_cache'] or plan['components']!=old_plan['control_cache']:
        raise ValueError('The original scored component source or interval changed')
    if len(state['completed'])!=len(plan['cases']) or len(plan['cases'])!=10:
        raise ValueError('Complete all ten registered screen cases')
    if [c['case_id'] for c in state['completed']]!=[c['id'] for c in plan['cases']]:
        raise ValueError('Screen cases are missing, reordered or duplicated')
    for actual,expected in zip(state['completed'],plan['cases']):
        if actual['spec']!=expected['spec'] or any(actual[k]!=reference[k] for k in ['rows','sections']):
            raise ValueError('The scored algorithm or official grid changed')
        values=actual['metrics']
        if set(values)!=METRICS or not all(isinstance(v,(int,float)) and not isinstance(v,bool) and math.isfinite(v) for v in values.values()):
            raise ValueError('All five actual finite official metrics are required')
    original=state['completed'][0]
    if original['spec']!={'mode':'linear'} or any(abs(original['metrics'][k]-reference['metrics'][k])>1e-5 for k in METRICS):
        raise ValueError('The original M036 control does not reproduce')
    target=folder/'state.json'
    if target.exists() and target.read_bytes()!=state_path.read_bytes():raise ValueError('Frozen screen state changed')
    target.write_bytes(state_path.read_bytes())
    result=dict(plan_id=plan['plan_id'],status='complete',plan_sha256=sha(plan_path),state_sha256=sha(target),
        importer_sha256=sha(__file__),control_research_plan_id=control['plan_id'],
        control_notebook_sha256=reference['notebook_sha256'],window=plan['window'],
        completed=state['completed'],validation_role=plan['validation_role'])
    target=folder/'results.json';b=(json.dumps(result,indent=2)+'\n').encode()
    if target.exists() and target.read_bytes()!=b:raise ValueError('Frozen accepted screen changed')
    target.write_bytes(b)
    print(json.dumps(dict(status='complete',plan_id=plan['plan_id'],cases=len(state['completed']))))
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('state');p.add_argument('--plan',required=True)
    a=p.parse_args();accept(a.state,a.plan)
