"""Accept complete aggregate official comparisons without exporting factor rows."""

import argparse
import hashlib
import json
import math
from pathlib import Path


ROOT=Path(__file__).resolve().parents[1]
METRICS={'ic_mean','ic_ir','sharpe_ratio','turnover','max_drawdown'}


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def validate(state,plan):
    identity=plan['candidate']
    if state['status']!='complete' or state['plan_id']!=plan['plan_id']:
        raise ValueError('Complete the registered model research comparison')
    expected={(experiment+'-'+w['id'],experiment,w['start'],w['end']) for experiment in ['M036',identity] for w in plan['windows']}
    observed=[]
    for record in state['completed']:
        observed.append((record['case_id'],record['experiment'],record['start'],record['end']))
        metrics=record['metrics']
        if set(metrics)!=METRICS or not all(isinstance(v,(int,float)) and not isinstance(v,bool) and math.isfinite(v) for v in metrics.values()):
            raise ValueError('Expected all five actual finite official metrics')
        item=plan['candidate_notebook' if record['experiment']==identity else 'control_notebook']
        if record['notebook_sha256']!=item['sha256'] or record['rows']<=0 or record['sections']<=0:
            raise ValueError('Research evaluation source or coverage differs')
    if len(observed)!=len(expected) or set(observed)!=expected:
        raise ValueError('Complete both primary and all four regime comparisons exactly once')
    if set(state['factor_caches'])!={'M036',identity}:
        raise ValueError('Register both officially scored factor inputs')
    for experiment,item in state['factor_caches'].items():
        source=plan['candidate_notebook' if experiment==identity else 'control_notebook']
        primary=next(r for r in state['completed'] if r['case_id']==experiment+'-PRIMARY24_25')
        if (item['notebook_sha256']!=source['sha256'] or item['base_cache']!=plan['base_cache']
                or item['rows']!=primary['rows'] or item['sections']!=primary['sections']):
            raise ValueError('Scored factor cache provenance or coverage differs')


def accept(state_path,plan_path):
    state_path,plan_path=Path(state_path),Path(plan_path)
    state=json.loads(state_path.read_text(encoding='utf-8'));plan=json.loads(plan_path.read_text(encoding='utf-8'))
    validate(state,plan)
    if state['plan_sha256']!=sha(plan_path):raise ValueError('The cloud research plan differs')
    folder=ROOT/'experiments'/plan['plan_id'];source=folder/'source'
    if sha(source/plan_path.name)!=sha(plan_path):raise ValueError('Frozen research plan source differs')
    for name,expected in plan['sources'].items():
        if sha(ROOT/'scripts'/name)!=expected or sha(source/name)!=expected:
            raise ValueError('Frozen research implementation differs: '+name)
    for key in ['candidate_notebook','control_notebook','baseline_notebook']:
        item=plan[key]
        identity=Path(item['file']).stem
        if sha(ROOT/f'notebooks/candidates/{identity}/factor.ipynb')!=item['sha256'] or sha(source/item['file'])!=item['sha256']:
            raise ValueError('Frozen research Notebook differs: '+identity)
    destination=folder/'state.json'
    if destination.exists() and destination.read_bytes()!=state_path.read_bytes():
        raise ValueError('Accepted completed research state differs')
    if not destination.exists():destination.write_bytes(state_path.read_bytes())
    result=dict(plan_id=plan['plan_id'],status='complete',plan_sha256=sha(plan_path),state_sha256=sha(destination),
        importer_sha256=sha(__file__),candidate=plan['candidate'],completed=state['completed'],
        factor_cache_provenance=state['factor_caches'],process_peak_rss_mib=state['process_peak_rss_mib'],
        validation_role=plan['validation_role'])
    target=folder/'results.json';b=(json.dumps(result,ensure_ascii=False,indent=2)+'\n').encode()
    if target.exists() and target.read_bytes()!=b:raise ValueError('Accepted research summary differs')
    if not target.exists():target.write_bytes(b)
    print(json.dumps(dict(plan_id=plan['plan_id'],status='complete',cases=len(state['completed']))))
    return result


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('state');parser.add_argument('--plan',required=True)
    args=parser.parse_args();accept(args.state,args.plan)
