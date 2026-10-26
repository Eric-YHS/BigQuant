"""Freeze complete model submissions with scored-input and native execution evidence."""

import argparse
import ast
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path

from prepare_zr_refit_submission import verify_counts, verify_metrics


ROOT = Path(__file__).resolve().parents[1]
METRICS = {'ic_mean','ic_ir','sharpe_ratio','turnover','max_drawdown'}


def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def read(path): return json.loads(Path(path).read_bytes())


def verify_native(state, plan, plan_path, research, candidate):
    if candidate == 'M055':
        import run_early_seal_checks as checker
        runner = 'run_early_seal_checks.py'
    elif candidate == 'M056':
        import run_2021_prefix_checks as checker
        runner = 'run_2021_prefix_checks.py'
    elif candidate in {'M048','M049','M050','M051','M052','M053','M054'}:
        import run_full135_checks as checker
        runner = 'run_full135_checks.py'
    else: raise ValueError('Register the selected model candidate')
    checker.validate_plan(plan)
    if (state['status'] != 'complete' or state['plan_id'] != plan['plan_id']
            or state['plan_sha256'] != sha(plan_path) or plan['experiment'] != candidate
            or state['notebook_sha256'] != plan['notebook_sha256']
            or state['script_sha256'] != plan['script_sha256']):
        raise ValueError('Native evidence differs from its complete registered execution')
    folder = ROOT/'experiments'/plan['plan_id']/'source'
    sources = dict(checker.DEPENDENCY_SHA256)
    if candidate == 'M055': sources.update(checker.EARLY_DEPENDENCY_SHA256)
    if candidate == 'M056': sources.update(checker.PREFIX_DEPENDENCY_SHA256)
    sources[runner] = plan['script_sha256']
    sources['run_platform_validation.py'] = sha(ROOT/'scripts/run_platform_validation.py')
    for name, digest in sources.items():
        if sha(folder/name) != digest or sha(ROOT/'scripts'/name) != digest:
            raise ValueError('Native source snapshot changed: '+name)
    if sha(folder/Path(plan_path).name) != sha(plan_path) or sha(folder/plan['notebook']) != plan['notebook_sha256']:
        raise ValueError('Native plan or Notebook snapshot changed')
    expected = {c['id']:c for c in plan['requests']}
    if len(state['completed']) != 3 or {c['request_id'] for c in state['completed']} != set(expected):
        raise ValueError('Complete all three independent boundary requests')
    tolerance = plan['absolute_tolerance']
    for case in state['completed']:
        verify_counts(case)
        if any(case[k] != expected[case['request_id']][k] for k in ['start','end']):
            raise ValueError('Native boundary request dates changed')
        if len(case['checks']) != 2 or {c['request'] for c in case['checks']} != {'prefix','intraday_suffix'}:
            raise ValueError('Complete both prefix and intraday suffix checks')
        for check in case['checks']:
            if not isinstance(check['rows'],int) or check['rows'] <= 0 or not math.isfinite(check['max_absolute_difference']) or not 0 <= check['max_absolute_difference'] <= tolerance:
                raise ValueError('Native overlapping requests differ')
    scope = state['scope']
    verify_counts(scope)
    if (scope['coverage_validated'] is not True or scope['output_columns'] != ['date','instrument','factor']
            or scope['sections'] != 19376 or any(scope[k] != plan['scope'][k] for k in ['start','end'])
            or not math.isfinite(scope['compute_seconds']) or scope['compute_seconds'] <= 0):
        raise ValueError('Complete native five-year coverage and schema validation')
    years = scope['yearly_coverage']
    if len(years) != 5 or {c['year'] for c in years} != set(range(2021,2026)):
        raise ValueError('Complete all five coverage years')
    for item in years: verify_counts(item)
    if any(sum(c[k] for c in years) != scope[k] for k in ['rows','sections']):
        raise ValueError('Yearly coverage totals differ')
    reference = plan['scope']['comparison_components']
    cache = research['factor_cache_provenance'][candidate]
    if cache['sha256'] != reference['factor_sha256'] or research['state_sha256'] != reference['research_state_sha256'] or research['plan_sha256'] != reference['research_plan_sha256']:
        raise ValueError('Native scored input differs from the accepted research factor')
    comparison = scope['scored_input_comparison']
    verify_comparison(comparison, reference, cache['rows'], tolerance)
    primary = next(c for c in research['completed'] if c['experiment'] == candidate and c['start'] == reference['start'] and c['end'] == reference['end'])
    included_years = {int(reference['start'][:4]), int(reference['end'][:4])}
    if any(sum(c[k] for c in years if c['year'] in included_years) != primary[k] for k in ['rows','sections']):
        raise ValueError('Native reference interval coverage differs')
    expected_evaluations = {c['case_id']:c for c in plan['scope']['evaluations']}
    actual_evaluations = state['evaluations']
    if len(actual_evaluations) != len(expected_evaluations) or {c['case_id'] for c in actual_evaluations} != set(expected_evaluations):
        raise ValueError('Complete the repeated official evaluation')
    cases = {c['case_id']:c for c in research['completed']}
    for case in actual_evaluations:
        original = cases[case['case_id']]
        verify_counts(case)
        if original['experiment'] != candidate or any(case[k] != original[k] for k in ['start','end','rows','sections']):
            raise ValueError('Repeated official coverage differs')
        verify_metrics(case['metrics'], original['metrics'])
        verify_metrics(expected_evaluations[case['case_id']]['expected_metrics'], original['metrics'])
    if candidate == 'M055':
        late = scope['late_control_comparison']
        late_spec = plan['scope']['late_control']
        if sha(folder/late_spec['notebook']) != late_spec['notebook_sha256']:
            raise ValueError('The original late-model control source changed')
        if late['rows'] <= 0: raise ValueError('Complete the unchanged late-model comparison')
        verify_comparison(late, late_spec, late['rows'], tolerance)
    if candidate == 'M056':
        actual_controls=scope['later_control_comparisons']
        if len(actual_controls)!=2:raise ValueError('Complete both preserved later-model comparisons')
        for actual_control,registered_control in zip(actual_controls,plan['scope']['late_controls']):
            if sha(folder/registered_control['notebook'])!=registered_control['notebook_sha256'] or actual_control['rows']<=0:
                raise ValueError('Preserved model source or comparison coverage changed')
            verify_comparison(actual_control,registered_control,actual_control['rows'],tolerance)
    if not math.isfinite(state['process_peak_rss_mb']) or state['process_peak_rss_mb'] <= 0:
        raise ValueError('Native execution peak memory is missing')


def verify_comparison(comparison, spec, rows, tolerance):
    if (comparison['keys_equal'] is not True or comparison['rows'] != rows
            or any(comparison[k] != spec[k] for k in ['start','end'])
            or not math.isfinite(comparison['max_absolute_difference'])
            or not 0 <= comparison['max_absolute_difference'] <= tolerance):
        raise ValueError('Native values differ from the registered scored input')


def prepare(candidate, research_plan_path, checks_plan_path, native_state_path):
    research_plan_path, checks_plan_path, native_state_path = [Path(p).resolve() for p in [research_plan_path,checks_plan_path,native_state_path]]
    plan, checks = read(research_plan_path), read(checks_plan_path)
    folder = ROOT/'experiments'/plan['plan_id']
    research = read(folder/'results.json')
    research_state = read(folder/'state.json')
    if candidate == 'M055':
        from import_early_coverage_research import validate
    elif candidate == 'M056':
        from import_2021_coverage_research import validate
    else:
        from import_full135_research import validate
    validate(research_state, plan)
    if research['status'] != 'complete' or research['state_sha256'] != sha(folder/'state.json') or research['plan_sha256'] != sha(research_plan_path):
        raise ValueError('The accepted complete research changed')
    if research['completed'] != research_state['completed'] or research['factor_cache_provenance'] != research_state['factor_caches']:
        raise ValueError('Accepted research metrics or scored input changed')
    for name, digest in plan['sources'].items():
        if sha(ROOT/'scripts'/name) != digest or sha(folder/'source'/name) != digest:
            raise ValueError('Research execution source changed')
    notebook_path = ROOT/f'notebooks/candidates/{candidate}/factor.ipynb'
    fingerprint = sha(notebook_path)
    if fingerprint != plan['candidate_notebook']['sha256'] or fingerprint != checks['notebook_sha256'] or sha(folder/'source'/plan['candidate_notebook']['file']) != fingerprint:
        raise ValueError('Selected Notebook differs from evaluated source')
    notebook = read(notebook_path)
    if any(c.get('outputs') or c.get('execution_count') is not None for c in notebook['cells']):
        raise ValueError('Clear Notebook execution outputs')
    code = '\n'.join(''.join(c['source']) for c in notebook['cells'] if c['cell_type'] == 'code')
    meta = notebook['metadata']['gifp']
    if meta['experiment'] != candidate or meta['source_sha256'] != hashlib.sha256(code.encode()).hexdigest():
        raise ValueError('Notebook source metadata differs')
    mains = [n for n in ast.parse(code).body if isinstance(n,ast.FunctionDef) and n.name == 'main']
    if not mains or [a.arg for a in mains[-1].args.args] != ['datasources','start_date','end_date']:
        raise ValueError('Expected the complete evaluator entrypoint')
    native = read(native_state_path)
    verify_native(native,checks,checks_plan_path,research,candidate)
    evidence = [research_plan_path,checks_plan_path,folder/'results.json',folder/'state.json',native_state_path]
    if candidate == 'M055':
        from import_zr_early_seals import import_parameters
        training_plan = ROOT/'configs/zr_early_seals_training_plan.json'
        parameters = ROOT/'experiments'/meta['early_training_plan_id']/'parameters.json'
        if sha(parameters) != meta['early_model_parameters_sha256'] or import_parameters(parameters,training_plan)['status'] != 'complete':
            raise ValueError('The accepted mature early-model training differs')
        evidence.extend([parameters,training_plan])
    elif candidate == 'M056':
        from import_zr_2021_prefix import import_parameters
        training_plan=ROOT/'configs/zr_2021_prefix_training_plan.json'
        parameters=ROOT/'experiments'/meta['prefix_training_plan_id']/'parameters.json'
        if sha(parameters)!=meta['prefix_model_parameters_sha256'] or import_parameters(parameters,training_plan)['status']!='complete':
            raise ValueError('Accepted mature 2021 training differs')
        evidence.extend([parameters,training_plan])
    destination = ROOT/f'submissions/{candidate}-20261026-prepared'
    destination.mkdir(parents=True,exist_ok=True)
    output = destination/(candidate+'.ipynb')
    if output.exists() and sha(output) != fingerprint: raise ValueError('Frozen submission Notebook differs')
    output.write_bytes(notebook_path.read_bytes())
    native_target = ROOT/'experiments'/checks['plan_id']/'checks.json'
    if native_target.exists() and native_target.read_bytes() != native_state_path.read_bytes(): raise ValueError('Frozen native evidence differs')
    native_target.write_bytes(native_state_path.read_bytes())
    manifest = dict(candidate=candidate,status='ready',prepared_at=datetime.now(timezone.utc).isoformat(),
        notebook_sha256=fingerprint,source_sha256=meta['source_sha256'],
        research_plan_id=plan['plan_id'],native_plan_id=checks['plan_id'],
        research_metrics={c['case_id']:c['metrics'] for c in research['completed']},
        native_scope=native['scope'],native_process_peak_rss_mb=native['process_peak_rss_mb'],
        evidence=[dict(path=p.relative_to(ROOT).as_posix(),sha256=sha(p)) for p in evidence])
    manifest_path = destination/'manifest.json'
    if manifest_path.exists():
        old = read(manifest_path); manifest['prepared_at'] = old['prepared_at']
        if old != manifest: raise ValueError('Frozen preparation manifest differs')
    else: manifest_path.write_bytes((json.dumps(manifest,indent=2,ensure_ascii=False)+'\n').encode())
    print(json.dumps(dict(status='ready',candidate=candidate,notebook_sha256=fingerprint,path=str(output))))
    return manifest


if __name__ == '__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--candidate',required=True); p.add_argument('--research-plan',required=True)
    p.add_argument('--checks-plan',required=True); p.add_argument('--native-state',required=True)
    a=p.parse_args(); prepare(a.candidate,a.research_plan,a.checks_plan,a.native_state)
