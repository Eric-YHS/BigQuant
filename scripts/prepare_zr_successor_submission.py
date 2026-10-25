"""Freeze M036 after exact successor native checks and verified research."""

import argparse
import ast
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path

from import_zr_refit_research import verify_state as verify_research
from run_zr_successor_checks import validate_plan as validate_native_plan
from import_zr_successor_state import verify_state as verify_successor


ROOT=Path(__file__).resolve().parents[1]
ALGORITHMS={'M036':'mature_full_v3_component_ablation'}
METRICS=('ic_mean','ic_ir','sharpe_ratio','turnover','max_drawdown')
WINDOWS={'PRIMARY24_25','H2024_1','H2024_2','H2025_1','H2025_2'}
WINDOW_BOUNDS={
    'PRIMARY24_25':('2024-01-01 00:00:00','2025-12-30 23:59:59'),
    'H2024_1':('2024-01-01 00:00:00','2024-06-30 23:59:59'),
    'H2024_2':('2024-07-01 00:00:00','2024-12-31 23:59:59'),
    'H2025_1':('2025-01-01 00:00:00','2025-06-30 23:59:59'),
    'H2025_2':('2025-07-01 00:00:00','2025-12-30 23:59:59')}


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def finite(value):
    return isinstance(value,(int,float)) and not isinstance(value,bool) and math.isfinite(value)


def positive(value):
    return isinstance(value,int) and not isinstance(value,bool) and value>0


def verify_counts(case):
    if (not all(positive(case[key]) for key in ('rows','sections'))
            or case['rows']<case['sections']):
        raise ValueError('Invalid native row or section counts')
    if 'min_rows_per_section' in case and (not positive(case['min_rows_per_section'])
            or case['rows']<case['sections']*case['min_rows_per_section']):
        raise ValueError('Native minimum section coverage is inconsistent')


def verify_metrics(actual,expected):
    if (set(actual)!=set(METRICS) or set(expected)!=set(METRICS)
            or not all(finite(value) for value in [*actual.values(),*expected.values()])
            or any(abs(actual[key]-expected[key])>1e-5 for key in METRICS)):
        raise ValueError('Native official metrics differ from the actual research result')


def verify_native(native,plan,plan_path,candidate,fingerprint,primary,research):
    validate_native_plan(plan)
    if (native['status']!='complete' or native['plan_id']!=plan['plan_id']
            or native['plan_sha256']!=sha(plan_path) or plan['experiment']!=candidate
            or native['notebook_sha256']!=fingerprint or plan['notebook_sha256']!=fingerprint
            or native['script_sha256']!=plan['script_sha256']):
        raise ValueError('Native evidence differs from the selected candidate and registered plan')
    folder=ROOT/'experiments'/plan['plan_id']/'source'
    runner=plan.get('prepared_execution',{}).get('runner_filename','run_zr_successor_checks.py')
    if runner!='run_zr_successor_checks.py':
        raise ValueError('Register the M036 successor native checker')
    for path in (folder/runner,ROOT/'scripts'/runner):
        if sha(path)!=plan['script_sha256']:
            raise ValueError('Native checker differs from frozen source')
    if sha(folder/Path(plan_path).name)!=sha(plan_path):
        raise ValueError('Native plan differs from its frozen snapshot')
    if sha(folder/Path(plan['notebook']).name)!=fingerprint:
        raise ValueError('Native source snapshot contains a different Notebook')
    helper=folder/'run_platform_validation.py'
    if sha(helper)!=sha(ROOT/'scripts'/helper.name):
        raise ValueError('Native checker helper differs from its frozen snapshot')
    expected={case['id']:case for case in plan['requests']}
    completed=native['completed']
    if len(completed)!=3 or {case['request_id'] for case in completed}!=set(expected):
        raise ValueError('Complete all three native boundary requests')
    tolerance=plan['absolute_tolerance']
    for case in completed:
        registered=expected[case['request_id']]
        if any(case[key]!=registered[key] for key in ('start','end')):
            raise ValueError('Native boundary dates differ')
        verify_counts(case)
        if (not finite(case['compute_seconds']) or case['compute_seconds']<0
                or len(case['checks'])!=2
                or {item['request'] for item in case['checks']}!={'prefix','intraday_suffix'}):
            raise ValueError('Native overlap checks or timing are incomplete')
        for item in case['checks']:
            if (not positive(item['rows']) or not finite(item['max_absolute_difference'])
                    or not 0<=item['max_absolute_difference']<=tolerance):
                raise ValueError('Native prefix or suffix values changed')
    scope=native['scope']
    if (scope['coverage_validated'] is not True or scope['output_columns']!=['date','instrument','factor']
            or any(scope[key]!=plan['scope'][key] for key in ('start','end'))
            or scope['sections']!=19376 or not finite(scope['compute_seconds']) or scope['compute_seconds']<=0):
        raise ValueError('Native five-year scope coverage, schema or duration is invalid')
    verify_counts(scope)
    years=scope['yearly_coverage']
    if (len(years)!=5 or {item['year'] for item in years}!=set(range(2021,2026))
            or sum(item['rows'] for item in years)!=scope['rows']
            or sum(item['sections'] for item in years)!=scope['sections']):
        raise ValueError('Native yearly coverage differs from the complete five-year totals')
    for item in years:
        verify_counts(item)
    if any(sum(item[key] for item in years if item['year'] in {2024,2025})!=primary[key]
           for key in ('rows','sections')):
        raise ValueError('Native 2024-2025 coverage differs from the primary research interval')
    comparison=scope['scored_input_comparison']
    spec=plan['scope']['comparison_components']
    research_spec=dict(base_sha256=research['component_cache_provenance']['baseline_file_sha256'],
        tree_sha256=research['component_cache_provenance']['full_components_file_sha256'])
    if (comparison['keys_equal'] is not True or comparison['rows']!=primary['rows']
            or any(comparison[key]!=primary[key] or spec[key]!=primary[key] for key in ('start','end'))
            or not finite(comparison['max_absolute_difference'])
            or not 0<=comparison['max_absolute_difference']<=tolerance
            or any(spec[key]!=research_spec[key] for key in ('base_sha256','tree_sha256'))):
        raise ValueError('Native scored comparison differs from the actual two-year research input')
    if 'comparison_components' in scope and scope['comparison_components']!=spec:
        raise ValueError('Native scored component registration differs')
    actual_evaluations=native.get('evaluations',[])
    expected_evaluations={case['case_id']:case for case in plan['scope']['evaluations']}
    if (len(actual_evaluations)!=len(expected_evaluations)
            or {case['case_id'] for case in actual_evaluations}!=set(expected_evaluations)
            or primary['case_id'] not in expected_evaluations):
        raise ValueError('Native primary official reproduction is incomplete')
    research_cases={case['case_id']:case for case in research['completed']}
    for case in actual_evaluations:
        expected=expected_evaluations[case['case_id']]
        source=research_cases.get(case['case_id'])
        if source is None or source['experiment']!=candidate:
            raise ValueError('Native evaluation does not belong to the selected research candidate')
        if any(case[key]!=source[key] or expected[key]!=source[key] for key in ('start','end')):
            raise ValueError('Native official evaluation dates differ from research')
        verify_counts(case)
        if any(case[key]!=source[key] for key in ('rows','sections')):
            raise ValueError('Native official evaluation coverage differs from research')
        verify_metrics(expected['expected_metrics'],source['metrics'])
        verify_metrics(case['metrics'],source['metrics'])
    if not finite(native['process_peak_rss_mb']) or native['process_peak_rss_mb']<=0:
        raise ValueError('Native peak RSS evidence is missing')


def prepare(candidate,research_plan_path,checks_plan_path,check_only=False):
    if candidate not in ALGORITHMS:
        raise ValueError('Select the registered M036 successor')
    research_plan_path,checks_plan_path=Path(research_plan_path).resolve(),Path(checks_plan_path).resolve()
    if not research_plan_path.is_file():
        raise ValueError('Research plan is missing')
    research_plan=read(research_plan_path)
    if not checks_plan_path.is_file():
        result=dict(candidate=candidate,status='waiting',pending=['native_check_plan'])
        print(json.dumps(result))
        return result
    checks_plan=read(checks_plan_path)
    evidence_paths={'research':ROOT/'experiments'/research_plan['plan_id']/'results.json',
        'native':ROOT/'experiments'/checks_plan['plan_id']/'checks.json',
        'research_plan':research_plan_path,'native_plan':checks_plan_path}
    missing=[key for key,path in evidence_paths.items() if not path.is_file()]
    if missing:
        result=dict(candidate=candidate,status='waiting',pending=missing)
        print(json.dumps(result))
        return result
    research,native=read(evidence_paths['research']),read(evidence_paths['native'])
    if research['status']!='complete':
        raise ValueError('Complete all registered research evaluations before preparing a submission')
    verify_research(research,research_plan,research_plan_path,root=ROOT)
    if ({window['id'] for window in research_plan['windows']}!=WINDOWS or len(research_plan['windows'])!=5
            or len(research_plan['candidates'])!=6 or len(research['completed'])!=30):
        raise ValueError('Complete the fixed six-candidate primary and four-half research comparison')
    if any((window['start'],window['end'])!=WINDOW_BOUNDS[window['id']] for window in research_plan['windows']):
        raise ValueError('Research halves differ from the fixed calendar intervals')
    notebook=ROOT/f'notebooks/candidates/{candidate}/factor.ipynb'
    fingerprint=sha(notebook)
    nb=read(notebook)
    metadata=nb['metadata']['gifp']
    code='\n'.join(''.join(cell['source']) for cell in nb['cells'] if cell['cell_type']=='code')
    if (metadata['experiment']!=candidate or metadata['kind']!=ALGORITHMS[candidate]
            or metadata['source_sha256']!=hashlib.sha256(code.encode()).hexdigest()
            or research_plan['notebooks'][candidate]['sha256']!=fingerprint):
        raise ValueError('Selected Notebook source or algorithm metadata differs')
    if any(cell.get('outputs') or cell.get('execution_count') is not None for cell in nb['cells']):
        raise ValueError('Prepare a Notebook with cleared execution output')
    mains=[node for node in ast.parse(code).body if isinstance(node,ast.FunctionDef) and node.name=='main']
    if not mains or [arg.arg for arg in mains[-1].args.args]!=['datasources','start_date','end_date']:
        raise ValueError('The Notebook lacks the registered main entrypoint')
    successor_plan_path=ROOT/'configs/zr_successor_research_plan.json'
    successor_plan=read(successor_plan_path)
    successor_path=ROOT/'experiments'/successor_plan['plan_id']/'results.json'
    successor=read(successor_path)
    verify_successor(successor,successor_plan,sha(successor_plan_path),root=ROOT)
    if (successor_plan['notebooks'][candidate]['sha256']!=fingerprint
            or sha(successor_plan_path)!=research_plan['full_cache']['plan_sha256']
            or successor['component_cache_provenance']['components_file_sha256']
               !=research['component_cache_provenance']['full_components_file_sha256']
            or metadata['blend']!=dict(base_weight=1.,tree_weight=1.,memory=0.,
                component_weights=dict(lin=.5,gb=1.,clf5=1.,clf12=1.,clf25=1.,book=.5))
            or metadata['parameter_availability']!='seal_year_February_1'
            or metadata['tree_lookback_calendar_days']!=60 or metadata['full_first_day'] is not True):
        raise ValueError('M036 source, mature activation, blend or frozen full-component lineage differs')
    cases={case['case_id']:case for case in research['completed']}
    selected={window:cases[candidate+'-'+window] for window in WINDOWS}
    primary=selected['PRIMARY24_25']
    if any(sum(selected[window][key] for window in WINDOWS-{'PRIMARY24_25'})!=primary[key]
           for key in ('rows','sections')):
        raise ValueError('Four-half research coverage differs from the complete primary interval')
    successor_cases={case['case_id']:case for case in successor['completed']}
    for window,case in selected.items():
        source=successor_cases[case['case_id']]
        if any(source[key]!=case[key] for key in ('notebook_sha256','start','end','rows','sections')):
            raise ValueError('Successor and CH research coverage differs')
        verify_metrics(source['metrics'],case['metrics'])
    verify_native(native,checks_plan,checks_plan_path,candidate,fingerprint,primary,research)
    evidence_paths.update(successor_plan=successor_plan_path,successor_research=successor_path)
    evidence={key:dict(path=path.relative_to(ROOT).as_posix(),sha256=sha(path)) for key,path in evidence_paths.items()}
    target=ROOT/f'submissions/{candidate}-20261025-prepared'
    result=dict(candidate=candidate,status='ready',sha256=fingerprint,directory=str(target))
    manifest=dict(experiment=candidate,algorithm=ALGORITHMS[candidate],
        prepared_at_utc=datetime.now(timezone.utc).isoformat(),notebook=candidate+'.ipynb',
        notebook_sha256=fingerprint,source_sha256=metadata['source_sha256'],
        metric_scope='previously_observed_research_2024_2025',primary_metrics=primary['metrics'],
        half_year_metrics={window:selected[window]['metrics'] for window in sorted(WINDOWS-{'PRIMARY24_25'})},
        blend=metadata['blend'],parameter_availability=metadata['parameter_availability'],
        source_team_notebook_sha256=metadata['team_notebook_sha256'],
        native_verification=dict(scope=native['scope'],requests=native['completed'],evaluations=native['evaluations'],
            process_peak_rss_mb=native['process_peak_rss_mb']),evidence=evidence)
    metrics=primary['metrics']
    scope=native['scope']
    readme=f'''# {candidate} 提交文件

在比赛页面选择 `{candidate}.ipynb` 上传。平台调用 `main(datasources, start_date, end_date)`，行情通过 `datasources["bar1m"]` 读取。

2024-01-01 至 2025-12-30 研究指标：IC {metrics['ic_mean']:.6f}、ICIR {metrics['ic_ir']:.6f}、夏普 {metrics['sharpe_ratio']:.6f}、换手 {metrics['turnover']:.6f}、最大回撤 {metrics['max_drawdown']:.6f}。正式综合分由提交评测生成。

原生五年调用输出 {scope['rows']:,} 行、{scope['sections']:,} 个截面，耗时 {scope['compute_seconds']/60:.2f} 分钟，峰值 RSS {native['process_peak_rss_mb']/1024:.2f} GiB。三组请求边界、两年评分输入及五项指标复现完成，四个半年结果与模型来源见 `manifest.json`。

Notebook SHA-256：`{fingerprint}`。
'''
    if target.exists():
        previous=read(target/'manifest.json')
        comparable=lambda item:{key:value for key,value in item.items() if key!='prepared_at_utc'}
        if (comparable(previous)!=comparable(manifest) or sha(target/(candidate+'.ipynb'))!=fingerprint
                or (target/'README.md').read_text(encoding='utf-8')!=readme):
            raise ValueError('Existing prepared artifact differs; allocate a new directory')
        print(json.dumps(result))
        return result
    if check_only:
        print(json.dumps(result))
        return result
    target.mkdir(parents=True)
    (target/(candidate+'.ipynb')).write_bytes(notebook.read_bytes())
    (target/'manifest.json').write_text(json.dumps(manifest,indent=2,ensure_ascii=False)+'\n',encoding='utf-8')
    (target/'README.md').write_text(readme,encoding='utf-8')
    print(json.dumps(result))
    return result


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--candidate',required=True,choices=list(ALGORITHMS))
    parser.add_argument('--research-plan',default=str(ROOT/'configs/zr_refit_research_plan.json'))
    parser.add_argument('--checks-plan',required=True)
    parser.add_argument('--check-only',action='store_true')
    args=parser.parse_args()
    prepare(args.candidate,args.research_plan,args.checks_plan,args.check_only)
