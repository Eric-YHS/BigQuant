import ast
import copy
from datetime import date, timedelta
from pathlib import Path
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
import shared_request_recovery as recovery
import run_shared_consensus_checks_ev as ev
import run_shared_robust_checks_ew as ew
import prepare_shared_consensus_ev as prepare_ev
import prepare_shared_robust_ew as prepare_ew
from test_shared_m055_capture import prepared_fixture
from test_robust_m061 import evidence_fixture


def sessions(first, last):
    # Public exchange closure relevant to these fixed boundary fixtures. The
    # actual runtime still validates every returned section against the PIT pool.
    closures = [(date(2022, 1, 31), date(2022, 2, 6)), (date(2024, 2, 9), date(2024, 2, 18))]
    cursor = date.fromisoformat(first[:10]); last = date.fromisoformat(last[:10]); result = []
    while cursor <= last:
        if cursor.weekday() < 5 and not any(a <= cursor <= b for a, b in closures): result.append(cursor)
        cursor += timedelta(days=1)
    return result


def test_recovered_fixture_every_full_prefix_suffix_contains_trading_sessions():
    assert not sessions(recovery.OLD_EARLY['start'], recovery.OLD_EARLY['prefix_end'])
    assert ev.REQUESTS == ew.REQUESTS and ev.REQUESTS[1] == recovery.NEW_EARLY
    assert len(sessions(ev.REQUESTS[1]['start'], ev.REQUESTS[1]['end'])) == 10
    for request in ev.REQUESTS:
        assert sessions(request['start'], request['end'])
        assert sessions(request['start'], request['prefix_end'])
        assert sessions(request['suffix_start'], request['end'])
        assert request['start'] <= request['prefix_end'] <= request['end']
        assert request['start'] <= request['suffix_start'] <= request['end']


def test_corrected_fixture_matches_actual_official_pool_aggregate_calendar_audit():
    early = ev.REQUESTS[1]
    # Aggregate official PIT-calendar evidence: 16 slots/session and 300 members
    # in this request; a 10:00 suffix removes its first day's 09:45 slot.
    full = len(sessions(early['start'], early['end'])) * 16
    prefix = len(sessions(early['start'], early['prefix_end'])) * 16
    suffix = len(sessions(early['suffix_start'], early['end'])) * 16 - 1
    assert (full, prefix, suffix) == (160, 64, 63)
    assert tuple(value * 300 for value in (full, prefix, suffix)) == (48000, 19200, 18900)


def test_recovery_preserves_all_original_request_gates_and_other_boundaries():
    import run_shared_consensus_checks as original
    assert ev.REQUESTS[0] == original.REQUESTS[0] and ev.REQUESTS[2] == original.REQUESTS[2]
    assert ev.run.__code__.co_code == original.run.__code__.co_code
    import run_shared_robust_checks as robust
    assert ew.run.__code__.co_code == robust.run.__code__.co_code
    with pytest.raises(ValueError): recovery.recovered_requests(ev.REQUESTS)


def test_new_preparers_require_recovered_actual_checks_and_keep_metric_hash_gates():
    args = prepared_fixture()
    args[4]['requests'] = ev.REQUESTS
    for item in args[5]['candidates'].values():
        for actual, registered in zip(item['requests'], ev.REQUESTS):
            actual.update(request_id=registered['id'], start=registered['start'], end=registered['end'])
    assert len(prepare_ev.evidence('M057', *args)) == 10
    bad = copy.deepcopy(args); bad[3]['completed'][0]['metrics']['ic_mean'] = float('nan')
    with pytest.raises(ValueError): prepare_ev.evidence('M057', *bad)
    robust_args = evidence_fixture(); robust_args[3]['requests'] = ew.REQUESTS
    for actual, registered in zip(robust_args[4]['requests'], ew.REQUESTS):
        actual.update(request_id=registered['id'], start=registered['start'], end=registered['end'])
    assert prepare_ew.aggregate_gates(*robust_args)['sections'] == 19376
    bad = copy.deepcopy(robust_args); bad[4]['requests'][1]['checks'].pop()
    with pytest.raises(ValueError): prepare_ew.aggregate_gates(*bad)


def test_only_new_preparer_config_literal_is_changed():
    path = ROOT / 'scripts/prepare_shared_consensus_submission.py'
    old = recovery.derived(path, '563626fabd4c3fcc2a250bc49d20c9ea11987f8bc071b79a2ab55eb9d06c5c9a')
    changed = recovery.derived(path, '563626fabd4c3fcc2a250bc49d20c9ea11987f8bc071b79a2ab55eb9d06c5c9a',
        {'shared_consensus_checks_eh_plan.json': 'shared_consensus_checks_ev_plan.json'})
    for node in ast.walk(changed):
        if isinstance(node, ast.Constant) and node.value == 'shared_consensus_checks_ev_plan.json': node.value = 'shared_consensus_checks_eh_plan.json'
    assert ast.dump(old) == ast.dump(changed)
