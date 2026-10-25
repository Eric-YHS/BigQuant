import importlib.util
from pathlib import Path
import sys

import pytest


def runner():
    scripts = Path(__file__).resolve().parents[1] / 'scripts'
    sys.path.insert(0, str(scripts))
    try:
        spec = importlib.util.spec_from_file_location('zr_successor_research', scripts / 'run_zr_successor_research.py')
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module
    finally:
        sys.path.pop(0)


def test_primary_gate_requires_actual_pareto_dominance():
    module = runner()
    baseline = dict(ic_mean=.04, ic_ir=.7, sharpe_ratio=22., turnover=.75, max_drawdown=.12)
    assert module.baseline_dominates(baseline, dict(baseline, ic_mean=.03))
    assert not module.baseline_dominates(baseline, baseline)
    # A drawdown improvement keeps a candidate eligible despite alpha losses.
    assert not module.baseline_dominates(baseline, dict(baseline, ic_mean=.03, max_drawdown=.11))
    # A higher-alpha candidate remains eligible despite worse drawdown.
    assert not module.baseline_dominates(baseline, dict(baseline, ic_mean=.05, max_drawdown=.2))


def test_official_metrics_reject_partial_and_nonfinite_aggregates():
    module = runner()
    good = 'ic_mean=.04 ic_ir=.7 sharpe_ratio=22 turnover=.75 max_drawdown=.12'
    assert module.parse_metrics(good)['ic_mean'] == .04
    with pytest.raises(ValueError, match='five finite'):
        module.parse_metrics('ic_mean=.04 ic_ir=.7 sharpe_ratio=22 turnover=.75')
    with pytest.raises(ValueError, match='five finite'):
        module.parse_metrics(good.replace('22', '1e999'))


def test_baseline_prefix_rejects_alias_to_another_function():
    module = runner()
    baseline = 'def main(mapping, first, last):\n    return None\n'
    candidate = baseline + '\n_base_main = main\n\ndef main(mapping, first, last):\n    return 1\n'
    assert module.baseline_prefix(candidate) == baseline.strip()
    with pytest.raises(ValueError, match='baseline entrypoint'):
        module.baseline_prefix(candidate.replace('_base_main = main', '_base_main = other'))


def test_source_function_comparison_includes_parameters_and_body():
    module = runner()
    old = 'def tree_components_main(mapping, first, last):\n    seed = 7\n    return seed\n'
    assert module.function_source(old, 'tree_components_main') != module.function_source(
        old.replace('seed = 7', 'seed = 8'), 'tree_components_main')


def importer():
    path = Path(__file__).resolve().parents[1] / 'scripts/import_zr_successor_state.py'
    spec = importlib.util.spec_from_file_location('zr_successor_importer', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def import_fixture(tmp_path):
    module = importer()
    script = tmp_path / 'scripts/runner.py'
    script.parent.mkdir()
    script.write_text('source', encoding='utf-8')
    hashes = {}
    for identity in ('M008', 'M036'):
        notebook = tmp_path / f'notebooks/candidates/{identity}/factor.ipynb'
        notebook.parent.mkdir(parents=True)
        notebook.write_text(identity, encoding='utf-8')
        hashes[identity] = module.sha256(notebook)
    windows = [dict(id='PRIMARY24_25', start='2024-01-01', end='2025-12-30', role='research'),
               dict(id='H2024_1', start='2024-01-01', end='2024-06-30', role='research')]
    plan = dict(plan_id='fixed-test', candidates=['M036'], component_entry='M036', primary_gate=True,
                source_sha256={'runner.py': module.sha256(script)}, windows=windows,
                notebooks={identity: {'sha256': digest} for identity, digest in hashes.items()})
    metrics = dict(ic_mean=.04, ic_ir=.7, sharpe_ratio=22., turnover=.75, max_drawdown=.12)
    cases = []
    for identity, window in [('M008', windows[0]), ('M008', windows[1]), ('M036', windows[0])]:
        cases.append(dict(case_id=identity + '-' + window['id'], experiment=identity,
                          start=window['start'], end=window['end'], role=window['role'],
                          notebook_sha256=hashes[identity], component_source_notebook_sha256=hashes['M036'],
                          metrics=dict(metrics, ic_mean=.03) if identity == 'M036' else dict(metrics),
                          rows=3000, sections=10, min_rows_per_section=300, evaluation_seconds=1., completed_at='now'))
    state = dict(plan_id='fixed-test', plan_sha256='plan-hash', status='complete', completed=cases,
                 primary_gates={'M036': 'baseline_dominated'},
                 skipped=[dict(case_id='M036-H2024_1', reason='same_window_primary_baseline_pareto_dominance')])
    return module, plan, state


def test_importer_rejects_false_gate_before_accepting_skipped_cases(tmp_path):
    module, plan, state = import_fixture(tmp_path)
    state['completed'][-1]['metrics']['max_drawdown'] = .1
    with pytest.raises(ValueError, match='gate disagrees'):
        module.verify_state(state, plan, 'plan-hash', tmp_path)


def test_importer_requires_cache_evidence_for_official_results(tmp_path):
    module, plan, state = import_fixture(tmp_path)
    with pytest.raises(ValueError, match='lacks component provenance'):
        module.verify_state(state, plan, 'plan-hash', tmp_path)


def test_importer_rejects_modified_source_even_with_matching_plan_id(tmp_path):
    module, plan, state = import_fixture(tmp_path)
    (tmp_path / 'scripts/runner.py').write_text('modified', encoding='utf-8')
    with pytest.raises(ValueError, match='source differs'):
        module.verify_state(state, plan, 'plan-hash', tmp_path)


def test_importer_accepts_accounted_gate_and_exports_aggregate_allowlist(tmp_path):
    module, plan, state = import_fixture(tmp_path)
    plan['calculation_window'] = {'start': '2024-01-01', 'end': '2025-12-30'}
    digest = 'a' * 64
    state['component_cache_provenance'] = dict(
        context=dict(component_notebook_sha256=plan['notebooks']['M036']['sha256'],
                     baseline_notebook_sha256=plan['notebooks']['M008']['sha256'], **plan['calculation_window']),
        baseline={'kind': 'computed_once_for_full_range'}, source_functions_equal=True,
        baseline_file_sha256='b' * 64, components_file_sha256=digest,
        full_components=dict(sha256=digest, rows=3000, sections=10, compute_seconds=1.))
    state['pid'] = 12345
    state['untrusted_extra'] = {'factor_rows': [1, 2, 3]}
    public = module.verify_state(state, plan, 'plan-hash', tmp_path)
    assert len(public['completed']) == 3
    assert len(public['skipped']) == 1
    assert 'pid' not in public and 'untrusted_extra' not in public
    text = module.build_report(public, plan)
    assert 'M008 五项支配' in text
    assert '公榜综合分' in text
