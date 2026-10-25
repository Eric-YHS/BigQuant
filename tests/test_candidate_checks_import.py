"""Verify aggregate native-evaluation imports against a frozen synthetic project."""

import copy
import hashlib
import importlib.util
import json
from pathlib import Path

import pytest


METRICS = {
    'ic_mean': .039295313744686894,
    'ic_ir': .6954320800778622,
    'sharpe_ratio': 22.79424007756193,
    'turnover': .7765131769475818,
    'max_drawdown': .1686500120671286,
}


@pytest.fixture
def import_project(tmp_path, monkeypatch):
    script = Path(__file__).resolve().parents[1] / 'scripts/import_candidate_checks.py'
    spec = importlib.util.spec_from_file_location('candidate_checks_import_under_test', script)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    root = tmp_path / 'project'
    (root / 'configs').mkdir(parents=True)
    snapshots = root / 'experiments/synthetic-native-checks/source'
    snapshots.mkdir(parents=True)
    runner = snapshots / 'run_candidate_request_checks.py'
    runner.write_bytes(b'# Synthetic immutable check implementation\n')
    notebook = root / 'notebooks/candidates/M031/factor.ipynb'
    notebook.parent.mkdir(parents=True)
    notebook.write_bytes(b'{"cells": []}\n')
    script_hash = hashlib.sha256(runner.read_bytes()).hexdigest()
    notebook_hash = hashlib.sha256(notebook.read_bytes()).hexdigest()
    plan = {
        'plan_id': 'synthetic-native-checks', 'experiment': 'M031',
        'script_sha256': script_hash, 'notebook_sha256': notebook_hash,
        'absolute_tolerance': 1e-7,
        'requests': [
            {'id': 'EARLY', 'start': '2023-01-03 00:00:00', 'end': '2023-01-06 23:59:59',
             'prefix_end': '2023-01-04 23:59:59', 'suffix_start': '2023-01-05 10:00:00'},
            {'id': 'MODEL_TRANSITION', 'start': '2025-01-16 00:00:00', 'end': '2025-02-14 23:59:59',
             'prefix_end': '2025-01-27 23:59:59', 'suffix_start': '2025-02-07 10:00:00'},
        ],
        'scope': {
            'start': '2021-01-01 00:00:00', 'end': '2025-12-30 23:59:59',
            'comparison_components': {'start': '2024-01-01 00:00:00', 'end': '2025-12-30 23:59:59'},
            'evaluations': [
                {'case_id': 'M031-PRIMARY24_25', 'start': '2024-01-01 00:00:00',
                 'end': '2025-12-30 23:59:59', 'expected_metrics': copy.deepcopy(METRICS)},
                {'case_id': 'M031-Y2024', 'start': '2024-01-01 00:00:00', 'end': '2024-12-31 23:59:59'},
                {'case_id': 'M031-Y2025', 'start': '2025-01-01 00:00:00', 'end': '2025-12-30 23:59:59'},
            ],
        },
    }
    state = {
        'plan_id': plan['plan_id'], 'script_sha256': script_hash,
        'notebook_sha256': notebook_hash, 'status': 'complete',
        'completed': [
            {'request_id': request['id'], 'start': request['start'], 'end': request['end'],
             'rows': 200, 'sections': 20, 'compute_seconds': 1., 'checks': [
                {'request': 'prefix', 'rows': 100, 'max_absolute_difference': 0.},
                {'request': 'intraday_suffix', 'rows': 100, 'max_absolute_difference': 0.},
            ]} for request in plan['requests']
        ],
        'scope': {
            'start': plan['scope']['start'], 'end': plan['scope']['end'],
            'rows': 200, 'output_columns': ['date', 'instrument', 'factor'],
            'coverage_validated': True,
            'yearly_coverage': [{'year': 2024, 'rows': 100}, {'year': 2025, 'rows': 100}],
            'scored_input_comparison': {
                'start': '2024-01-01 00:00:00', 'end': '2025-12-30 23:59:59',
                'keys_equal': True, 'max_absolute_difference': 0.,
            },
        },
        'evaluations': [
            {'case_id': case['case_id'], 'start': case['start'], 'end': case['end'],
             'metrics': copy.deepcopy(METRICS), 'rows': 100, 'sections': 10, 'evaluation_seconds': 1.}
            for case in plan['scope']['evaluations']
        ],
        'process_peak_rss_mb': 4096.,
        'pid': 12345, 'process_created': 123.,
    }
    monkeypatch.setattr(module, '__file__', str(root / 'scripts/import_candidate_checks.py'))
    state_file = root / 'captured.state.json'
    output_file = snapshots.parent / 'checks.json'

    def run():
        plan_file = root / 'configs/native_checks.json'
        plan_file.write_text(json.dumps(plan, indent=2) + '\n', encoding='utf-8')
        state['plan_sha256'] = hashlib.sha256(plan_file.read_bytes()).hexdigest()
        state_file.write_text(json.dumps(state, indent=2) + '\n', encoding='utf-8')
        module.run(state_file)
        return json.loads(output_file.read_text(encoding='utf-8'))

    return plan, state, run, output_file


def test_imports_all_three_registered_native_official_evaluations(import_project):
    plan, state, run, _ = import_project
    public = run()
    assert public['status'] == 'complete'
    assert public['evaluations'] == state['evaluations']
    assert len(public['evaluations']) == len(plan['scope']['evaluations']) == 3
    assert public['scope']['scored_input_comparison']['max_absolute_difference'] == 0.
    assert 'pid' not in public and 'process_created' not in public


@pytest.mark.parametrize('corruption', ['missing_case', 'duplicate_case', 'extra_case', 'absent_evaluations'])
def test_rejects_missing_duplicate_or_unregistered_evaluations(import_project, corruption):
    _, state, run, output = import_project
    if corruption == 'missing_case':
        state['evaluations'].pop()
    elif corruption == 'duplicate_case':
        state['evaluations'].append(copy.deepcopy(state['evaluations'][0]))
    elif corruption == 'extra_case':
        extra = copy.deepcopy(state['evaluations'][0])
        extra['case_id'] = 'UNREGISTERED'
        state['evaluations'].append(extra)
    else:
        state.pop('evaluations')
    with pytest.raises(ValueError, match='evaluations'):
        run()
    assert not output.exists()


@pytest.mark.parametrize('invalid', [float('nan'), float('inf'), -float('inf')])
@pytest.mark.parametrize('metric', list(METRICS))
def test_rejects_nonfinite_official_metrics_in_every_field(import_project, invalid, metric):
    _, state, run, output = import_project
    state['evaluations'][1]['metrics'][metric] = invalid
    with pytest.raises(ValueError, match='metrics are invalid'):
        run()
    assert not output.exists()


@pytest.mark.parametrize('field', ['start', 'end'])
def test_rejects_native_evaluation_dates_that_differ_from_the_plan(import_project, field):
    _, state, run, _ = import_project
    state['evaluations'][2][field] = '2025-01-02 00:00:00'
    with pytest.raises(ValueError, match='dates differ'):
        run()


@pytest.mark.parametrize('corruption', ['missing', 'extra'])
def test_rejects_incomplete_or_expanded_metric_schemas(import_project, corruption):
    _, state, run, _ = import_project
    if corruption == 'missing':
        state['evaluations'][1]['metrics'].pop('ic_ir')
    else:
        state['evaluations'][1]['metrics']['unregistered_metric'] = 1.
    with pytest.raises(ValueError, match='metrics are invalid'):
        run()


@pytest.mark.parametrize('metric', list(METRICS))
def test_rejects_metric_drift_from_registered_research_in_every_field(import_project, metric):
    _, state, run, output = import_project
    state['evaluations'][0]['metrics'][metric] += 2e-5
    with pytest.raises(ValueError, match='differ from registered research'):
        run()
    assert not output.exists()


def test_accepts_native_reproduction_within_registered_metric_tolerance(import_project):
    _, state, run, _ = import_project
    for name in METRICS:
        state['evaluations'][0]['metrics'][name] += 5e-6
    assert run()['evaluations'] == state['evaluations']


@pytest.mark.parametrize('empty_field', [False, True])
def test_legacy_scope_plan_without_evaluations_remains_compatible(import_project, empty_field):
    plan, state, run, _ = import_project
    plan['scope'].pop('evaluations')
    if empty_field:
        state['evaluations'] = []
    else:
        state.pop('evaluations')
    public = run()
    assert public['scope']['coverage_validated'] is True
    assert public.get('evaluations', []) == []


def test_legacy_plan_rejects_unregistered_evaluation_records(import_project):
    plan, _, run, _ = import_project
    plan['scope'].pop('evaluations')
    with pytest.raises(ValueError, match='evaluations incomplete'):
        run()


def test_legacy_request_only_plan_without_scope_remains_compatible(import_project):
    plan, state, run, _ = import_project
    plan.pop('scope')
    state.pop('scope')
    state.pop('evaluations')
    assert run()['completed'] == state['completed']


def test_request_only_plan_rejects_unregistered_evaluations(import_project):
    plan, state, run, output = import_project
    plan.pop('scope')
    state.pop('scope')
    with pytest.raises(ValueError, match='Unexpected official evaluations'):
        run()
    assert not output.exists()


@pytest.mark.parametrize('invalid', [False, True])
@pytest.mark.parametrize('metric', list(METRICS))
def test_rejects_boolean_official_metrics_even_without_expected_values(import_project, invalid, metric):
    _, state, run, _ = import_project
    # Annual evaluations have no expected_metrics, so numerical type checks are essential.
    state['evaluations'][1]['metrics'][metric] = invalid
    with pytest.raises(ValueError, match='metrics are invalid'):
        run()


@pytest.mark.parametrize('field', ['start', 'end'])
@pytest.mark.parametrize('target', ['request', 'scope', 'scored_input_comparison'])
def test_rejects_dates_differing_from_registered_request_or_scope(import_project, field, target):
    _, state, run, output = import_project
    if target == 'request':
        record = state['completed'][0]
    elif target == 'scope':
        record = state['scope']
    else:
        record = state['scope']['scored_input_comparison']
    record[field] = '1999-01-01 00:00:00'
    with pytest.raises(ValueError, match='dates differ'):
        run()
    assert not output.exists()


def test_rejects_duplicate_request_results_even_when_id_sets_match(import_project):
    _, state, run, _ = import_project
    state['completed'].append(copy.deepcopy(state['completed'][0]))
    with pytest.raises(ValueError, match='Duplicate request checks'):
        run()


def test_rejects_duplicate_overlap_checks_even_when_kind_sets_match(import_project):
    _, state, run, _ = import_project
    checks = state['completed'][0]['checks']
    checks.append(copy.deepcopy(checks[0]))
    with pytest.raises(ValueError, match='Duplicate overlap checks'):
        run()


@pytest.mark.parametrize('tampered', [False, True])
def test_registered_runner_alias_is_used_and_its_fingerprint_is_verified(import_project, tampered):
    plan, state, run, output = import_project
    plan['prepared_execution'] = {'runner_filename': 'run_m035_request_checks.py'}
    snapshots = output.parent / 'source'
    original = snapshots / 'run_candidate_request_checks.py'
    alias = snapshots / plan['prepared_execution']['runner_filename']
    original.rename(alias)
    assert not original.exists()
    if tampered:
        alias.write_bytes(alias.read_bytes() + b'# changed alias implementation\n')
        with pytest.raises(ValueError, match='source differs from registered snapshot'):
            run()
        assert not output.exists()
    else:
        public = run()
        assert public['script_sha256'] == hashlib.sha256(alias.read_bytes()).hexdigest()
        assert public['script_sha256'] == state['script_sha256'] == plan['script_sha256']
        assert public['evaluations'] == state['evaluations']
