import copy
import hashlib
import json
from pathlib import Path
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
import shared_robust_m062 as contract
from build_shared_robust_m062 import accepted_parent
from run_full135_research import source
from build_robust_candidate import candidate_source
import run_shared_robust_m062_research as research
import run_shared_robust_m062_checks as checks


def encoded(value): return json.dumps(value, indent=2, ensure_ascii=False).encode('utf-8')


def native_fixture():
    sha = 'a' * 64
    metrics = dict.fromkeys(['ic_mean', 'ic_ir', 'sharpe_ratio', 'turnover', 'max_drawdown'], .1)
    plan = dict(plan_id='native-m060-20261026-eq', experiment='M060', notebook_sha256=sha, script_sha256='b' * 64,
        datasources={'bar1m': 'authorized'}, requests=contract.REQUESTS,
        scope=dict(evaluations=[dict(case_id='M060-PRIMARY24_25', start='2024-01-01 00:00:00',
            end=contract.SCOPE['end'], expected_metrics=metrics)]))
    state = dict(status='complete', plan_sha256='c' * 64, notebook_sha256=sha, script_sha256='b' * 64,
        completed=[dict(request_id=r['id'], start=r['start'], end=r['end'],
            checks=[dict(request=name, rows=100, max_absolute_difference=0.) for name in ['prefix', 'intraday_suffix']])
            for r in contract.REQUESTS], evaluations=[dict(case_id='M060-PRIMARY24_25', start='2024-01-01 00:00:00',
                end=contract.SCOPE['end'], metrics=metrics)],
        scope=dict(**contract.SCOPE, rows=100000, sections=19376, coverage_validated=True,
            output_columns=['date', 'instrument', 'factor'],
            yearly_coverage=[dict(year=y, rows=20000, sections=4000 if y < 2025 else 3376) for y in range(2021, 2026)],
            scored_input_comparison=dict(rows=100, keys_equal=True, max_absolute_difference=0.)))
    directory = '.native-m060-capture/' + plan['plan_id']
    manifest = dict(capture_kind='actual_complete_native_m060_calls', plan_id=plan['plan_id'],
        plan_sha256=state['plan_sha256'], script_sha256=plan['script_sha256'], notebook_sha256=sha,
        notebook_source_sha256='d' * 64, datasources=plan['datasources'], scope=contract.SCOPE,
        native_state_hash_role='complete_validation_state_before_capture_link',
        native_validation_state_sha256=hashlib.sha256(encoded(state)).hexdigest(), files={})
    for key, callable in [('base', '_base_main'), ('components', 'tree_components_main'), ('factor', 'main')]:
        manifest['files'][key] = dict(file=directory + '/' + key + '.parquet', sha256='e' * 64,
            rows=100000 if key != 'components' else 80000, sections=19376 if key != 'components' else 16000,
            source_callable=callable, call_start=contract.SCOPE['start'], call_end=contract.SCOPE['end'],
            output_columns=['date', 'instrument', 'factor'] + (contract.COMPONENTS if key == 'components' else []),
            first_date='2022-02-01 09:45:00' if key == 'components' else '2021-01-04 09:45:00',
            last_date='2025-12-30 15:00:00')
    state['native_capture'] = dict(manifest_file=directory + '/manifest.json',
        manifest_sha256=hashlib.sha256(encoded(manifest)).hexdigest(), manifest=manifest)
    return plan, state, sha


def test_actual_parent_native_capture_requires_complete_source_calls_and_gates():
    plan, state, sha = native_fixture()
    assert contract.native_contract(plan, state, sha)['capture_kind'] == 'actual_complete_native_m060_calls'
    mutations = [lambda s: s.update(status='running'), lambda s: s['completed'].pop(),
        lambda s: s['scope']['scored_input_comparison'].update(max_absolute_difference=float('nan')),
        lambda s: s['scope']['yearly_coverage'].pop(),
        lambda s: s['native_capture']['manifest']['files']['components'].update(source_callable='main'),
        lambda s: s['native_capture']['manifest']['files']['factor'].update(file='other.parquet'),
        lambda s: s['native_capture']['manifest'].update(native_validation_state_sha256='f' * 64),
        lambda s: s['native_capture'].update(manifest_sha256='f' * 64)]
    for mutate in mutations:
        changed = copy.deepcopy(state); mutate(changed)
        with pytest.raises(ValueError): contract.native_contract(plan, changed, sha)
    with pytest.raises(ValueError): contract.native_contract(plan, state, 'f' * 64)


def test_no_actual_parent_means_no_placeholder_candidate(tmp_path):
    before = set(tmp_path.iterdir())
    with pytest.raises(ValueError, match='must exist'):
        accepted_parent(tmp_path / 'M060.ipynb', tmp_path / 'training.json', tmp_path / 'parameters.json')
    assert set(tmp_path.iterdir()) == before


def test_dynamic_parent_proof_preserves_whole_source_and_exact_fixed_helper():
    # A real existing source exercises the composition contract without pretending
    # that an uncreated M060 model has been trained or freezing an M062 Notebook.
    parent = source(ROOT / 'notebooks/candidates/M055/factor.ipynb')
    helper = (ROOT / 'src/gifp_factor/robust_opinion_blend.py').read_text(encoding='utf-8')
    candidate = candidate_source(parent, helper)
    proof = contract.source_proof(parent, candidate, helper, 'a' * 64)
    assert proof['parent_notebook_sha256'] == 'a' * 64 and proof['actual_packaged_main_used']
    with pytest.raises(ValueError): contract.source_proof(parent, candidate.replace('start.normalize(),end)', 'start,end)'), helper, 'a' * 64)


def test_derived_research_and_native_flows_have_dynamic_parent_registration():
    constants = repr(research.run.__code__.co_consts)
    assert 'M062' in constants and 'M060' in constants and 'parent_packaged_replay_comparison' in constants
    assert 'M061' not in constants and 'M055' not in constants
    assert 'M062' in repr(checks.run.__code__.co_consts)
    assert len(contract.REQUESTS) == 3 and contract.REQUESTS[-1]['start'].startswith('2025-')
