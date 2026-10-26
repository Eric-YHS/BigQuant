"""Run complete request, five-year coverage and metric checks for new models."""

import ast
import hashlib
from pathlib import Path
import sys


DEPENDENCY_SHA256={'run_zr_refit_checks.py':'221ab65c31845d3d47c22352f5df585105120ea4f476783c2b0e9d8cc5f06837'}
_dependency=Path(__file__).with_name('run_zr_refit_checks.py')
_bytes=_dependency.read_bytes()
if hashlib.sha256(_bytes).hexdigest()!=DEPENDENCY_SHA256[_dependency.name]:
    raise ValueError('The complete native-check dependency differs')
_tree=ast.parse(_bytes.decode('utf-8'))
_tree.body=[node for node in _tree.body if not
    (isinstance(node,ast.If) and isinstance(node.test,ast.Compare)
     and isinstance(node.test.left,ast.Name) and node.test.left.id=='__name__')
    and not (isinstance(node,ast.FunctionDef) and node.name in {'validate_plan','scored_reference'})]
DERIVED_AST_SHA256=hashlib.sha256(ast.dump(_tree,include_attributes=False).encode()).hexdigest()
exec(compile(_tree,str(_dependency),'exec'),globals())


def validate_plan(plan):
    if plan.get('dependency_sha256')!=DEPENDENCY_SHA256:
        raise ValueError('Register the exact complete-check dependency')
    if plan.get('blend_kind')!='full135_successor' or plan.get('experiment') not in {'M048','M049','M050','M051','M052','M053','M054','M055'}:
        raise ValueError('Register one full135 model successor')
    for key in ['script_sha256','notebook_sha256']:
        if not isinstance(plan.get(key),str) or not re.fullmatch('[0-9a-f]{64}',plan[key]):
            raise ValueError('Register exact runner and Notebook fingerprints')
    if plan.get('requests')!=REQUESTS:
        raise ValueError('Keep all three complete request boundary checks')
    if not isinstance(plan.get('datasources',{}).get('bar1m'),str):
        raise ValueError('Register the authorized market mapping')
    if not finite(plan.get('absolute_tolerance')) or not 0<plan['absolute_tolerance']<=1e-7:
        raise ValueError('Native equality tolerance must be at most 1e-7')
    scope=plan['scope']
    if bounds(scope)!=tuple(map(datetime.fromisoformat,SCOPE)):
        raise ValueError('Keep the complete five-year native scope')
    spec=scope['comparison_components']
    if bounds(spec)!=tuple(map(datetime.fromisoformat,REFERENCE)):
        raise ValueError('Keep the exact two-year scored factor comparison')
    for key in ['factor_sha256','research_plan_sha256','research_state_sha256']:
        if not isinstance(spec.get(key),str) or not re.fullmatch('[0-9a-f]{64}',spec[key]):
            raise ValueError('Register exact factor and research provenance hashes')
    for key in ['factor','research_plan','research_state']:
        if not isinstance(spec.get(key),str) or not spec[key]:raise ValueError('Register scored input evidence')
    seen=set();primary=False
    for case in scope.get('evaluations',[]):
        first,last=bounds(case)
        if not bounds(scope)[0]<=first<=last<=bounds(scope)[1] or case['case_id'] in seen:
            raise ValueError('Invalid native evaluation bounds or case identities')
        seen.add(case['case_id'])
        metrics=case.get('expected_metrics',{})
        if set(metrics)!=METRICS or not all(finite(v) for v in metrics.values()):
            raise ValueError('Register all five actual official research metrics')
        primary|=(first,last)==tuple(map(datetime.fromisoformat,REFERENCE))
    if not primary:raise ValueError('Repeat the complete two-year official evaluation')


def scored_reference(namespace,plan,reader=None):
    import pandas as pd
    validate_plan(plan)
    spec=plan['scope']['comparison_components']
    for key in ['factor','research_plan','research_state']:
        if sha(spec[key])!=spec[key+'_sha256']:
            raise ValueError('The scored factor or research provenance changed')
    research=json.loads(Path(spec['research_plan']).read_text(encoding='utf-8'))
    state=json.loads(Path(spec['research_state']).read_text(encoding='utf-8'))
    identity=plan['experiment']
    if (state['status']!='complete' or state['plan_sha256']!=spec['research_plan_sha256']
            or research['candidate']!=identity or research['candidate_notebook']['sha256']!=plan['notebook_sha256']
            or state['factor_caches'][identity]['sha256']!=spec['factor_sha256']
            or state['factor_caches'][identity]['notebook_sha256']!=plan['notebook_sha256']):
        raise ValueError('Native candidate differs from the officially scored research factor')
    for case in plan['scope']['evaluations']:
        matches=[r for r in state['completed'] if r['experiment']==identity
                 and r['start']==case['start'] and r['end']==case['end']]
        if len(matches)!=1 or matches[0]['metrics']!=case['expected_metrics']:
            raise ValueError('Native expected metrics differ from the actual official research record')
    reader=pd.read_parquet if reader is None else reader
    result=reader(spec['factor'])
    if list(result)!=['date','instrument','factor'] or result.duplicated(['date','instrument']).any():
        raise ValueError('Invalid scored factor schema or keys')
    return result.loc[result.date.between(spec['start'],spec['end'])].copy()


if __name__=='__main__':
    run(sys.argv[1])
