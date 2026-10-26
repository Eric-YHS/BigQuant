import copy
from pathlib import Path
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
from build_meta_delivery_plans import actual_model
import shared_meta_m064 as contract
import run_shared_meta_research as research
import run_shared_meta_checks as native
from prepare_shared_meta_submission import request_gates
from test_robust_m061 import evidence_fixture
from test_shared_request_recovery import sessions


def meta_evidence():
    args = evidence_fixture(); capture, _, robust, _, _, _, proof, capture_hash, _ = args
    factor = robust['factor_caches'].pop('M061'); robust['factor_caches']['M064'] = factor
    for record in robust['completed']:
        if record['experiment'] == 'M061':
            record['experiment'] = 'M064'; record['case_id'] = record['case_id'].replace('M061', 'M064')
    robust['parent_packaged_replay_comparison'] = dict(rows=capture['coverage']['rows'], max_absolute_difference=0.)
    plan = dict(candidate_notebook=dict(sha256=factor['notebook_sha256']))
    return plan, robust, capture, capture_hash, proof


def test_no_actual_meta_model_cannot_create_placeholder_delivery(tmp_path):
    before = set(tmp_path.iterdir())
    with pytest.raises(ValueError, match='must exist'):
        actual_model(tmp_path / 'parameters.json', tmp_path / 'plan.json', tmp_path / 'M064.ipynb')
    assert set(tmp_path.iterdir()) == before


def test_meta_research_requires_full_parent_replay_and_all_ten_scored_cases():
    args = meta_evidence()
    assert contract.research_records(*args)['sections'] == 19376
    mutations = [lambda a: a[1]['parent_packaged_replay_comparison'].update(rows=1),
                 lambda a: a[1]['parent_packaged_replay_comparison'].update(max_absolute_difference=1e-6),
                 lambda a: a[1]['completed'].pop(),
                 lambda a: a[1]['completed'][1].update(factor_sha256='f' * 64),
                 lambda a: a[1]['completed'][1]['metrics'].update(ic_ir=float('nan')),
                 lambda a: a[1]['factor_caches']['M064'].update(sections=19375)]
    for mutate in mutations:
        changed = copy.deepcopy(args); mutate(changed)
        with pytest.raises(ValueError): contract.research_records(*changed)


def test_meta_actual_native_checks_require_valid_calendar_and_exact_score_linkage():
    plan, research_state, capture, capture_hash, proof = meta_evidence()
    candidate_sha = plan['candidate_notebook']['sha256']
    checked = dict(status='complete', research_state_sha256='a' * 64, source_proof=proof,
        notebook_sha256=candidate_sha, scored_factor=research_state['factor_caches']['M064'],
        validation_kind='actual_short_native_requests_plus_shared_kernel_five_year_replay',
        requests=[dict(request_id=r['id'], start=r['start'], end=r['end'], rows=100, coverage_validated=True,
            scored_input_comparison=dict(rows=100, max_absolute_difference=0.),
            checks=[dict(request=name, rows=100, max_absolute_difference=0.) for name in ['prefix', 'intraday_suffix']])
            for r in contract.REQUESTS])
    request_plan = dict(requests=contract.REQUESTS, absolute_tolerance=1e-7)
    request_gates(request_plan, checked, research_state, 'a' * 64, proof, candidate_sha)
    changed = copy.deepcopy(checked); changed['requests'][1]['checks'].pop()
    with pytest.raises(ValueError): request_gates(request_plan, changed, research_state, 'a' * 64, proof, candidate_sha)
    for item in contract.REQUESTS:
        assert sessions(item['start'], item['prefix_end']) and sessions(item['suffix_start'], item['end'])
    assert contract.REQUESTS[0]['id'] == 'PARENT_FALLBACK_2023'


def test_meta_runner_keeps_frozen_flow_and_mandatory_actual_parent_replay():
    constants = repr(research.run.__code__.co_consts)
    assert 'M064' in constants and 'parent_packaged_replay_comparison' in constants
    assert 'M061' not in constants and 'M055' in constants
    assert 'M064' in repr(native.run.__code__.co_consts)
