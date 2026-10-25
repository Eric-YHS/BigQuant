"""Validate refit research aggregates against registered source artifacts."""

import argparse
import csv
from datetime import datetime
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import re
import sys


ROOT = Path(__file__).resolve().parents[1]
METRICS = ('ic_mean', 'ic_ir', 'sharpe_ratio', 'turnover', 'max_drawdown')
CASE_FIELDS = ('case_id', 'experiment', 'start', 'end', 'role', 'notebook_sha256',
    'component_source_notebook_sha256', 'metrics', 'rows', 'sections',
    'min_rows_per_section', 'evaluation_seconds', 'completed_at')
PRIMARY = ('2024-01-01 00:00:00', '2025-12-30 23:59:59')


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def finite(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def positive(value):
    return isinstance(value, int) and not isinstance(value, bool) and value > 0


def digest(value):
    return isinstance(value, str) and re.fullmatch('[0-9a-f]{64}', value) is not None


def bounds(item):
    values = tuple(datetime.fromisoformat(item[key]) for key in ('start', 'end'))
    if any(value.tzinfo is not None for value in values) or values[0] > values[1]:
        raise ValueError('Research bounds must use ordered naive market timestamps')
    return values


def timestamp(value):
    if not isinstance(value, str):
        raise ValueError('Expected an aggregate completion timestamp')
    datetime.fromisoformat(value)


def frozen_file(folder, filename, expected):
    path = folder/Path(filename).name
    if not digest(expected) or not path.is_file() or sha(path) != expected:
        raise ValueError('Frozen source fingerprint differs: '+Path(filename).name)
    return path


def derived_context(plan, folder):
    """Recreate the registered AST transformation without executing a Notebook."""
    script = folder/'run_zr_refit_research.py'
    spec = importlib.util.spec_from_file_location('registered_refit_research_import_source', script)
    module = importlib.util.module_from_spec(spec)
    sys.path.insert(0, str(folder.parents[2]/'scripts'))
    try:
        spec.loader.exec_module(module)
    finally:
        sys.path.pop(0)
    text = module.source(folder/Path(plan['notebooks'][plan['component_entry']]['file']).name)
    derived = module.derive_shared_component_source(text, plan['variants'])
    return dict(derived_source_sha256=hashlib.sha256(derived.encode()).hexdigest(),
        notebook_sha256={key:plan['notebooks'][key]['sha256'] for key in plan['variants']},
        **plan['calculation_window'])


def verify_registration(plan, plan_path, root):
    folder = root/'experiments'/plan['plan_id']/'source'
    frozen_file(folder,Path(plan_path).name,sha(plan_path))
    runner = frozen_file(folder,'run_zr_refit_research.py',plan['script_sha256'])
    if sha(root/'scripts'/runner.name) != plan['script_sha256']:
        raise ValueError('Current refit research runner differs from frozen source')
    helper = folder/'run_platform_validation.py'
    if not helper.is_file() or sha(helper) != sha(root/'scripts'/helper.name):
        raise ValueError('Frozen research helper differs from local implementation')
    candidates, variants = plan['candidates'],plan['variants']
    if (not isinstance(candidates,list) or not isinstance(variants,list) or not variants
            or len(set(candidates)) != len(candidates) or len(set(variants)) != len(variants)
            or not set(variants).issubset({'M041','M042','M043','M044'})
            or set(candidates) != {'M008','M036',*variants}
            or set(plan['notebooks']) != set(candidates) or set(plan['parameters']) != set(variants)
            or plan['component_entry'] not in variants):
        raise ValueError('Register distinct baseline, full-v3 and refit candidates with all parameter artifacts')
    if not all(digest(plan[key]['sha256']) for key in ('baseline_cache','full_cache')):
        raise ValueError('Register exact baseline and full-v3 component fingerprints')
    for identity,item in plan['notebooks'].items():
        frozen_file(folder,item['file'],item['sha256'])
        local=root/'notebooks/candidates'/identity/'factor.ipynb'
        if sha(local) != item['sha256']:
            raise ValueError('Local candidate differs from frozen Notebook: '+identity)
    for identity,item in plan['parameters'].items():
        model=read(frozen_file(folder,item['file'],item['sha256']))
        accepted=root/'experiments'/model['plan_id']
        evidence=read(accepted/'training.json')
        if (model['status'] != 'complete' or evidence['status'] != 'complete'
                or sha(accepted/'parameters.json') != item['sha256']
                or evidence['model_sha256'] != item['sha256']
                or evidence['plan_sha256'] != model['provenance']['plan_sha256']):
            raise ValueError('Refit parameters lack an independently accepted training artifact: '+identity)
    windows={window['id']:window for window in plan['windows']}
    if len(windows) != len(plan['windows']) or 'PRIMARY24_25' not in windows:
        raise ValueError('Register unique research windows and the primary interval')
    a,b=bounds(plan['calculation_window'])
    for window in windows.values():
        first,last=bounds(window)
        if not a <= first <= last <= b or window['role'] != 'previously_observed_research_period':
            raise ValueError('Research windows or roles differ from the registered calculation range')
    if bounds(windows['PRIMARY24_25']) != tuple(map(datetime.fromisoformat,PRIMARY)):
        raise ValueError('The primary research interval must cover 2024 through 2025-12-30')
    return folder,windows


def verify_provenance(state,plan,folder):
    provenance=state.get('component_cache_provenance')
    if provenance is None:
        if state['completed'] or state['status']=='complete' or state.get('comparison_components'):
            raise ValueError('Evaluated research lacks component-cache provenance')
        return {},{}
    fields={'baseline_file_sha256','full_components_file_sha256','refit_components',
        'common_feature_source_equal','source_component_standardization','parameters_sha256'}
    if not isinstance(provenance,dict) or set(provenance) != fields:
        raise ValueError('Unexpected component-cache provenance fields')
    if (provenance['baseline_file_sha256'] != plan['baseline_cache']['sha256']
            or provenance['full_components_file_sha256'] != plan['full_cache']['sha256']
            or provenance['parameters_sha256'] != {key:item['sha256'] for key,item in plan['parameters'].items()}
            or provenance['common_feature_source_equal'] is not True
            or provenance['source_component_standardization'] != 'same raw source grid; before official pool merge'):
        raise ValueError('Component-cache lineage differs from the registered research input')
    component=provenance['refit_components']
    required={'context','sha256','rows','sections','compute_seconds'}
    if set(component)-{'assembled'} != required or component['context'] != derived_context(plan,folder):
        raise ValueError('Shared refit context differs from the registered AST source and interval')
    if (not digest(component['sha256']) or not positive(component['rows']) or not positive(component['sections'])
            or component['rows'] < component['sections'] or not finite(component['compute_seconds'])
            or component['compute_seconds'] < 0):
        raise ValueError('Invalid shared component aggregates')
    assembled=component.get('assembled',{})
    if not isinstance(assembled,dict) or not set(assembled).issubset(plan['variants']):
        raise ValueError('Unexpected assembled model components')
    for identity,item in assembled.items():
        if (set(item) != {'sha256','rows'} or not digest(item['sha256'])
                or item['rows'] != component['rows']):
            raise ValueError('Assembled component hash or row count differs')
    comparison={}
    for identity,item in state.get('comparison_components',{}).items():
        fields={'base','components','base_sha256','components_sha256','start','end'}
        if identity not in plan['variants'] or set(item) != fields:
            raise ValueError('Unexpected scored comparison-component schema')
        if (not all(isinstance(item[key],str) and item[key] for key in ('base','components'))
                or item['base_sha256'] != plan['baseline_cache']['sha256']
                or identity not in assembled or item['components_sha256'] != assembled[identity]['sha256']
                or any(item[key] != plan['calculation_window'][key] for key in ('start','end'))):
            raise ValueError('Scored component paths, fingerprints or time bounds differ')
        comparison[identity]={key:item[key] for key in fields}
    required_variants={case['experiment'] for case in state['completed'] if case['experiment'] in plan['variants']}
    if state['status']=='complete':
        required_variants=set(plan['variants'])
    if not required_variants.issubset(comparison):
        raise ValueError('Evaluated refit lacks its scored assembled-component reference')
    public=dict(baseline_file_sha256=provenance['baseline_file_sha256'],
        full_components_file_sha256=provenance['full_components_file_sha256'],
        parameters_sha256=provenance['parameters_sha256'],common_feature_source_equal=True,
        source_component_standardization=provenance['source_component_standardization'],
        refit_components={key:component[key] for key in required})
    if assembled:
        public['refit_components']['assembled']={identity:dict(item) for identity,item in assembled.items()}
    return public,comparison


def verify_state(state,plan,plan_path,root=None):
    root=ROOT if root is None else Path(root)
    plan_hash=sha(plan_path)
    if state['plan_id'] != plan['plan_id'] or state['plan_sha256'] != plan_hash:
        raise ValueError('Research plan identity or fingerprint differs')
    if state['status'] not in {'running','failed','complete'}:
        raise ValueError('Unexpected research status')
    folder,windows=verify_registration(plan,plan_path,root)
    expected={identity+'-'+key:(identity,window) for identity in plan['candidates'] for key,window in windows.items()}
    records=[]
    seen=set()
    for case in state['completed']:
        if set(case) != set(CASE_FIELDS) or case['case_id'] not in expected or case['case_id'] in seen:
            raise ValueError('Unexpected, duplicate or nonaggregate completed research record')
        identity,window=expected[case['case_id']]
        if (case['experiment'] != identity or any(case[key] != window[key] for key in ('start','end','role'))
                or case['notebook_sha256'] != plan['notebooks'][identity]['sha256']
                or case['component_source_notebook_sha256'] != plan['notebooks'][plan['component_entry']]['sha256']):
            raise ValueError('Research case differs from its registered source, interval or role')
        metrics=case['metrics']
        if set(metrics) != set(METRICS) or not all(finite(value) for value in metrics.values()):
            raise ValueError('Expected all five finite official metrics')
        if (not all(positive(case[key]) for key in ('rows','sections','min_rows_per_section'))
                or case['rows'] < case['sections']*case['min_rows_per_section']
                or not finite(case['evaluation_seconds']) or case['evaluation_seconds'] < 0):
            raise ValueError('Invalid aggregate research counts or evaluation duration')
        timestamp(case['completed_at'])
        records.append({key:case[key] for key in CASE_FIELDS})
        seen.add(case['case_id'])
    if state['status']=='complete' and seen != set(expected):
        raise ValueError('Completed research lacks registered cases or candidate primary results')
    provenance,comparison=verify_provenance(state,plan,folder)
    public=dict(plan_id=plan['plan_id'],plan_sha256=plan_hash,status=state['status'],completed=records,
        candidates=list(plan['candidates']),variants=list(plan['variants']),
        component_source_notebook_sha256=plan['notebooks'][plan['component_entry']]['sha256'])
    if provenance:
        public['component_cache_provenance']=provenance
        public['comparison_components']=comparison
    for key in ('started_at','completed_at'):
        if key in state:
            timestamp(state[key])
            public[key]=state[key]
    if state['status']=='failed':
        error_type=state.get('error_type','unknown')
        public['failure']={'type':error_type if isinstance(error_type,str) and re.fullmatch('[A-Za-z][A-Za-z0-9_]{0,100}',error_type) else 'unknown'}
    return public


def build_report(public,plan):
    by_id={case['case_id']:case for case in public['completed']}
    lines=['# 第十三轮模型与特征比较','',
        '比较 zr 原结构中的成熟前缀 L2、Huber、成交碎片化特征与截面排序模型。'
        '下表为复用研究区间的官方评测指标，正式综合分以公榜提交结果为准。','',
        '状态：`'+public['status']+'`；已完成 '+str(len(public['completed']))+' 项。','']
    for window in plan['windows']:
        lines+=['## '+window['id'],'',window['start']+' 至 '+window['end'],'',
            '| 候选 | IC | ICIR | 夏普 | 换手 | 最大回撤 |',
            '| --- | ---: | ---: | ---: | ---: | ---: |']
        for identity in plan['candidates']:
            case=by_id.get(identity+'-'+window['id'])
            if case:
                lines.append('| '+identity+' | '+' | '.join(f"{case['metrics'][key]:.6f}" for key in METRICS)+' |')
        lines.append('')
    lines+=['证据：[聚合评测记录](../experiments/'+public['plan_id']+'/results.json)。','']
    return '\n'.join(lines)


def import_state(state_path,plan_path=None,report=False):
    state=read(state_path)
    if plan_path is None:
        matches=[path for path in (ROOT/'configs').glob('*.json') if read(path).get('plan_id')==state['plan_id']]
        if len(matches)!=1:
            raise ValueError('Expected one registered refit research plan')
        plan_path=matches[0]
    plan_path=Path(plan_path)
    plan=read(plan_path)
    public=verify_state(state,plan,plan_path)
    target=ROOT/'experiments'/plan['plan_id']
    target.mkdir(parents=True,exist_ok=True)
    previous_path=target/'results.json'
    if previous_path.exists():
        previous=read(previous_path)
        if previous['plan_sha256'] != public['plan_sha256']:
            raise ValueError('Existing research export belongs to another frozen plan')
        now={case['case_id']:case for case in public['completed']}
        if any(now.get(case['case_id']) != case for case in previous['completed']):
            raise ValueError('Imported research would remove or alter an already recorded result')
    previous_path.write_text(json.dumps(public,indent=2,ensure_ascii=False)+'\n',encoding='utf-8')
    fields=['case_id','experiment','start','end','role',*METRICS,'rows','sections','min_rows_per_section','evaluation_seconds']
    with (target/'metrics.csv').open('w',encoding='utf-8',newline='') as handle:
        writer=csv.DictWriter(handle,fieldnames=fields)
        writer.writeheader()
        for case in public['completed']:
            writer.writerow({key:case['metrics'][key] if key in METRICS else case[key] for key in fields})
    if report:
        (ROOT/'docs').mkdir(exist_ok=True)
        (ROOT/'docs/ROUND13_REFIT_RESULTS.md').write_text(build_report(public,plan),encoding='utf-8')
    print(json.dumps(dict(plan_id=public['plan_id'],status=public['status'],completed=len(public['completed']))))
    return public


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('state')
    parser.add_argument('--plan')
    parser.add_argument('--report',action='store_true')
    args=parser.parse_args()
    import_state(args.state,args.plan,args.report)
