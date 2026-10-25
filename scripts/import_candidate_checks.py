"""Import source-checked request and runtime summaries without raw factor rows."""

import argparse
import hashlib
import json
import math
from pathlib import Path


def run(path):
    root = Path(__file__).resolve().parents[1]
    state = json.loads(Path(path).read_text(encoding='utf-8'))
    plans = [(p, json.loads(p.read_text(encoding='utf-8'))) for p in (root/'configs').glob('*.json')]
    plans = [(p, value) for p, value in plans if value.get('plan_id') == state['plan_id']]
    if len(plans) != 1:
        raise ValueError('Expected one matching request-check plan')
    plan_file, plan = plans[0]
    folder = root/'experiments'/state['plan_id']
    runner = plan.get('prepared_execution', {}).get('runner_filename', 'run_candidate_request_checks.py')
    source = folder/'source'/runner
    if hashlib.sha256(plan_file.read_bytes()).hexdigest() != state['plan_sha256']:
        raise ValueError('Request check plan changed')
    if hashlib.sha256(source.read_bytes()).hexdigest() != state['script_sha256'] or state['script_sha256'] != plan['script_sha256']:
        raise ValueError('Request check source differs from registered snapshot')
    notebook = root/f"notebooks/candidates/{plan['experiment']}/factor.ipynb"
    if hashlib.sha256(notebook.read_bytes()).hexdigest() != state['notebook_sha256'] or state['notebook_sha256'] != plan['notebook_sha256']:
        raise ValueError('Checked candidate differs from local artifact')
    if state['status'] != 'complete':
        raise ValueError('Finish native request checks before importing final verification')
    if {c['request_id'] for c in state['completed']} != {c['id'] for c in plan['requests']}:
        raise ValueError('Request checks incomplete')
    if len(state['completed']) != len(plan['requests']):
        raise ValueError('Duplicate request checks')
    expected_requests = {case['id']: case for case in plan['requests']}
    for case in state['completed']:
        expected_request = expected_requests[case['request_id']]
        if (case['start'], case['end']) != (expected_request['start'], expected_request['end']):
            raise ValueError('Request dates differ from registered scope')
        if {check['request'] for check in case['checks']} != {'prefix','intraday_suffix'}:
            raise ValueError('Missing prefix or intraday suffix check')
        if len(case['checks']) != 2:
            raise ValueError('Duplicate overlap checks')
        if any(not math.isfinite(check['max_absolute_difference']) or check['max_absolute_difference'] > plan['absolute_tolerance'] for check in case['checks']):
            raise ValueError('Overlap values differ beyond registered tolerance')
    if 'scope' in plan:
        measured = state['scope']
        if (measured['start'], measured['end']) != (plan['scope']['start'], plan['scope']['end']):
            raise ValueError('Native scope dates differ from registered scope')
        if not measured['coverage_validated'] or measured['output_columns'] != ['date','instrument','factor']:
            raise ValueError('Native scope coverage or output schema is invalid')
        if measured['rows'] != sum(c['rows'] for c in measured['yearly_coverage']):
            raise ValueError('Scope annual counts disagree')
        if 'comparison_components' in plan['scope']:
            comparison = measured['scored_input_comparison']
            expected_comparison = plan['scope']['comparison_components']
            if (comparison['start'], comparison['end']) != (expected_comparison['start'], expected_comparison['end']):
                raise ValueError('Scored comparison dates differ from registered scope')
            if not comparison['keys_equal'] or not math.isfinite(comparison['max_absolute_difference']) or comparison['max_absolute_difference'] > plan['absolute_tolerance']:
                raise ValueError('Scored inputs differ from native full request')
        expected_evaluations = plan['scope'].get('evaluations', [])
        evaluations = state.get('evaluations', [])
        if {case['case_id'] for case in evaluations} != {case['case_id'] for case in expected_evaluations}:
            raise ValueError('Native official evaluations incomplete')
        if len(evaluations) != len(expected_evaluations):
            raise ValueError('Duplicate native official evaluations')
        expected_by_id = {case['case_id']: case for case in expected_evaluations}
        metric_names = {'ic_mean', 'ic_ir', 'sharpe_ratio', 'turnover', 'max_drawdown'}
        for case in evaluations:
            expected = expected_by_id[case['case_id']]
            if (case['start'], case['end']) != (expected['start'], expected['end']):
                raise ValueError('Native evaluation dates differ from registered scope')
            metrics = case['metrics']
            if set(metrics) != metric_names or not all(isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value) for value in metrics.values()):
                raise ValueError('Native evaluation metrics are invalid')
            if any(abs(metrics[key] - value) > 1e-5 for key, value in expected.get('expected_metrics', {}).items()):
                raise ValueError('Native metrics differ from registered research result')
    elif state.get('evaluations'):
        raise ValueError('Unexpected official evaluations without registered scope')
    fields = ['plan_id','plan_sha256','notebook_sha256','script_sha256','status','completed','scope',
              'evaluations','process_peak_rss_mb','started_at','completed_at']
    public = {key: state[key] for key in fields if key in state}
    folder.mkdir(exist_ok=True)
    (folder/'checks.json').write_text(json.dumps(public, indent=2, ensure_ascii=False)+'\n', encoding='utf-8')
    print(json.dumps({'plan':state['plan_id'],'status':state['status'],'requests':len(state['completed']),
                      'rows':state.get('scope',{}).get('rows'),'peak_rss_mb':state['process_peak_rss_mb']}))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('state')
    run(parser.parse_args().state)
