"""Check source-bound aggregate feature-audit evidence in an isolated project."""

import copy
import hashlib
import importlib.util
import json
from pathlib import Path

import pytest


@pytest.fixture
def audit_project(tmp_path, monkeypatch):
    real_root = Path(__file__).resolve().parents[1]
    monkeypatch.syspath_prepend(str(real_root / 'scripts'))
    location = real_root / 'scripts/import_tree_feature_audit.py'
    spec = importlib.util.spec_from_file_location('feature_audit_import_tested', location)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    root = tmp_path / 'isolated-project'
    source = root / 'experiments/synthetic-feature-audit/source'
    source.mkdir(parents=True)
    (root / 'configs').mkdir()
    (source / 'M031.ipynb').write_bytes((real_root / 'notebooks/candidates/M031/factor.ipynb').read_bytes())
    (source / 'audit_tree_feature_availability.py').write_bytes(b'# Frozen synthetic audit source marker\n')
    (source / 'feat.py').write_bytes(b'# Frozen synthetic feature source marker\n')
    actual = module.embedded_spec(source / 'M031.ipynb')['actual_features']
    names = actual + ['abuy_l5']
    fingerprints = {key: hashlib.sha256((source / filename).read_bytes()).hexdigest()
        for filename, key in [('audit_tree_feature_availability.py', 'script_sha256'),
                              ('M031.ipynb', 'candidate_sha256'), ('feat.py', 'feature_source_sha256')]}
    plan = dict(plan_id='synthetic-feature-audit', start='2021-01-01', end='2025-12-31',
                datasources={'bar1m': 'authorized_bar_mapping'}, **fingerprints)
    state = dict(plan_id=plan['plan_id'], status='complete',
        provenance=dict(start=plan['start'], end=plan['end'], bar1m=plan['datasources']['bar1m'], **fingerprints),
        actual_features=actual, months=[], equivalence={'scope': 'synthetic aggregate-count fixture'})
    for first, last in module.monthly_windows(plan['start'], plan['end']):
        state['months'].append(dict(start=str(first.date()), end=str(last.date()), present_rows=100,
            feature_names=names.copy(), finite_counts={name: 90 if name == 'abuy_l5' else 95 for name in names}))

    def recompute():
        state['scopes'] = module.summarize(state['months'], state['actual_features'])
        state['all_prefix_lists_match'] = all(state['scopes'][str(year)]['selected_order_matches_actual']
                                             for year in [2024, 2025, 2026])
    recompute()
    monkeypatch.setattr(module, '__file__', str(root / 'scripts/import_tree_feature_audit.py'))
    captured = root / 'captured.json'
    output = source.parent / 'summary.json'

    def run():
        (root / 'configs/tree_feature_availability_plan.json').write_text(json.dumps(plan), encoding='utf-8')
        captured.write_text(json.dumps(state), encoding='utf-8')
        module.import_summary(captured)
        return json.loads(output.read_text(encoding='utf-8'))

    return state, plan, source, run, recompute, output


def test_imports_sixty_months_and_recomputed_136_to_135_prefix_catalogues(audit_project):
    state, _, _, run, _, _ = audit_project
    public = run()
    assert len(public['months']) == 60
    assert len(public['months'][0]['feature_names']) == 136
    assert len(public['actual_features']) == 135
    assert public['all_prefix_lists_match'] is True
    assert public['scopes']['2024']['present_rows'] == 3600
    assert public['scopes']['2025']['present_rows'] == 4800
    assert public['scopes']['2026']['present_rows'] == 6000
    # Exactly 90% availability is excluded by the original strictly-greater rule.
    assert public['scopes']['all_panel']['finite_rates']['abuy_l5'] == .9
    assert 'abuy_l5' not in public['scopes']['all_panel']['selected_feature_names']
    assert public['scopes'] == state['scopes']


def test_imports_a_genuine_prefix_failure_instead_of_overwriting_the_conclusion(audit_project):
    state, _, _, run, recompute, _ = audit_project
    feature = state['actual_features'][0]
    for month in state['months'][:36]:
        month['finite_counts'][feature] = 90
    recompute()
    public = run()
    assert public['all_prefix_lists_match'] is False
    assert feature in public['scopes']['2024']['omitted_actual_features']
    assert feature in public['scopes']['all_panel']['selected_feature_names']


@pytest.mark.parametrize('filename', ['audit_tree_feature_availability.py', 'M031.ipynb', 'feat.py'])
def test_rejects_tampering_with_any_registered_source_snapshot(audit_project, filename):
    _, _, source, run, _, output = audit_project
    with (source / filename).open('ab') as handle:
        handle.write(b' changed')
    with pytest.raises(ValueError, match='source fingerprint mismatch'):
        run()
    assert not output.exists()


@pytest.mark.parametrize('corruption', ['missing', 'duplicate', 'reordered'])
def test_rejects_missing_duplicate_or_reordered_months(audit_project, corruption):
    state, _, _, run, _, _ = audit_project
    if corruption == 'missing':
        state['months'].pop()
    elif corruption == 'duplicate':
        state['months'][1] = copy.deepcopy(state['months'][0])
    else:
        state['months'][0], state['months'][1] = state['months'][1], state['months'][0]
    with pytest.raises(ValueError, match='monthly coverage'):
        run()


@pytest.mark.parametrize('invalid', [0, -1, True, 100.0])
def test_rejects_invalid_presence_denominators(audit_project, invalid):
    state, _, _, run, _, _ = audit_project
    state['months'][17]['present_rows'] = invalid
    with pytest.raises(ValueError, match='availability denominator'):
        run()


@pytest.mark.parametrize('invalid', [-1, 101, True, 95.0])
def test_rejects_counts_outside_presence_or_using_wrong_numeric_types(audit_project, invalid):
    state, _, _, run, _, _ = audit_project
    state['months'][17]['finite_counts'][state['actual_features'][0]] = invalid
    with pytest.raises(ValueError, match='finite feature counts'):
        run()


@pytest.mark.parametrize('corruption', ['wrong_name', 'wrong_order'])
def test_rejects_a_self_consistent_forged_actual_feature_list(audit_project, corruption):
    state, _, _, run, recompute, _ = audit_project
    if corruption == 'wrong_name':
        old = state['actual_features'][0]
        state['actual_features'][0] = 'invented_feature'
        for month in state['months']:
            month['feature_names'][0] = 'invented_feature'
            month['finite_counts']['invented_feature'] = month['finite_counts'].pop(old)
    else:
        state['actual_features'][0], state['actual_features'][1] = state['actual_features'][1], state['actual_features'][0]
        for month in state['months']:
            month['feature_names'][0], month['feature_names'][1] = month['feature_names'][1], month['feature_names'][0]
    recompute()
    assert state['all_prefix_lists_match'] is True
    with pytest.raises(ValueError, match='model names differ from the source candidate'):
        run()


def test_rejects_an_arbitrary_136th_feature_in_place_of_abuy_l5(audit_project):
    state, _, _, run, recompute, _ = audit_project
    for month in state['months']:
        month['feature_names'][-1] = 'invented_excluded_feature'
        month['finite_counts']['invented_excluded_feature'] = month['finite_counts'].pop('abuy_l5')
    recompute()
    with pytest.raises(ValueError, match='registered 136 names'):
        run()


@pytest.mark.parametrize('corruption', ['duplicate', 'month_order', 'missing_count'])
def test_rejects_inconsistent_or_duplicate_catalogues(audit_project, corruption):
    state, _, _, run, _, _ = audit_project
    if corruption == 'duplicate':
        state['months'][0]['feature_names'][-1] = state['actual_features'][0]
    elif corruption == 'month_order':
        names = state['months'][1]['feature_names']
        names[0], names[1] = names[1], names[0]
    else:
        state['months'][1]['finite_counts'].pop(state['actual_features'][0])
    with pytest.raises(ValueError, match='catalogue'):
        run()


def test_rejects_scope_values_not_reproduced_by_monthly_counts(audit_project):
    state, _, _, run, _, _ = audit_project
    state['scopes']['2024']['finite_counts'][state['actual_features'][0]] -= 1
    with pytest.raises(ValueError, match='scope summaries differ'):
        run()


@pytest.mark.parametrize('claim', [False, 1])
def test_rejects_a_wrong_or_nonboolean_prefix_conclusion(audit_project, claim):
    state, _, _, run, _, _ = audit_project
    state['all_prefix_lists_match'] = claim
    with pytest.raises(ValueError, match='prefix conclusion differs'):
        run()


@pytest.mark.parametrize('target', ['scope', 'mapping', 'registration'])
def test_rejects_range_mapping_or_plan_source_provenance_drift(audit_project, target):
    state, plan, _, run, _, _ = audit_project
    if target == 'scope':
        state['provenance']['end'] = '2025-12-30'
    elif target == 'mapping':
        state['provenance']['bar1m'] = 'other_mapping'
    else:
        plan['feature_source_sha256'] = '0' * 64
    with pytest.raises(ValueError, match='differs'):
        run()
