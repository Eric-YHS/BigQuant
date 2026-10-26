"""Native date fixtures contain observed sessions and retain strict M063 gates."""

from copy import deepcopy
import importlib.util
import json
from pathlib import Path

import pandas as pd
import pytest


ROOT = Path(__file__).resolve().parents[1]


def module(monkeypatch, name):
    monkeypatch.syspath_prepend(str(ROOT / 'scripts'))
    spec = importlib.util.spec_from_file_location(name, ROOT / 'scripts' / (name + '.py'))
    result = importlib.util.module_from_spec(spec); spec.loader.exec_module(result); return result


def test_request_prefix_and_intraday_suffix_contain_actual_post_holiday_sessions(monkeypatch):
    m = module(monkeypatch, 'run_shared_trimmed_checks_ex')
    business_days = pd.bdate_range('2022-01-31', '2022-02-18')
    trading_days = business_days.difference(pd.date_range('2022-01-31', '2022-02-06'))
    clock = ['0945','1000','1015','1030','1045','1100','1115','1130',
             '1315','1330','1345','1400','1415','1430','1445','1500']
    grid = pd.DatetimeIndex([day + pd.Timedelta(hours=int(slot[:2]), minutes=int(slot[2:])) for day in trading_days for slot in clock])
    frame = pd.DataFrame(dict(date=grid, instrument='synthetic', factor=range(len(grid))))
    corrected = m.REQUESTS[1]; old = m.CORRECTION['original_request']
    assert frame.loc[frame.date.between(old['start'], old['prefix_end'])].empty
    full = frame.loc[frame.date.between(corrected['start'], corrected['end'])]
    prefix = frame.loc[frame.date.between(corrected['start'], corrected['prefix_end'])]
    suffix = frame.loc[frame.date.between(corrected['suffix_start'], corrected['end'])]
    assert len(full) == 160 and len(prefix) == 64 and len(suffix) == 63
    from run_zr_refit_checks import compare_frames
    for actual, first, last in [(prefix, corrected['start'], corrected['prefix_end']), (suffix, corrected['suffix_start'], corrected['end'])]:
        result = compare_frames(full.loc[full.date.between(first, last)], actual, 1e-7, 'Observed post-holiday fixture')
        assert result['rows'] > 0 and result['max_absolute_difference'] == 0


def test_corrected_plan_changes_only_registered_fixture_and_runner(monkeypatch):
    m = module(monkeypatch, 'run_shared_trimmed_checks_ex')
    path = ROOT / 'configs/shared_trimmed_m063_ex_plan.json'; plan = json.loads(path.read_bytes())
    m.validate_fixture_plan(plan, ROOT / 'configs/shared_trimmed_m063_eu_plan.json')
    for mutation in ['request', 'source', 'research', 'tolerance']:
        changed = deepcopy(plan)
        if mutation == 'request': changed['requests'][1]['start'] = '2022-02-01 00:00:00'
        elif mutation == 'source': changed['sources']['run_shared_trimmed_checks.py'] = '0' * 64
        elif mutation == 'research': changed['research_plan']['sha256'] = '0' * 64
        else: changed['absolute_tolerance'] = .01
        with pytest.raises(ValueError, match='complete EU contract'):
            m.validate_fixture_plan(changed, ROOT / 'configs/shared_trimmed_m063_eu_plan.json')
    observed = []
    monkeypatch.setattr(m._original, 'run', lambda p: observed.append((p, deepcopy(m._original.REQUESTS))))
    m.run(path)
    assert observed == [(path, m.REQUESTS)]


def test_corrected_preparer_retains_all_replay_metric_and_native_comparison_gates(monkeypatch):
    m = module(monkeypatch, 'prepare_shared_trimmed_submission_ex')
    helper_spec = importlib.util.spec_from_file_location('m063_original_test_fixture', ROOT / 'tests/test_trimmed_m063.py')
    helper = importlib.util.module_from_spec(helper_spec); helper_spec.loader.exec_module(helper)
    args = helper.evidence_fixture()
    args[3]['requests'] = deepcopy(m.REQUESTS)
    for actual, request in zip(args[4]['requests'], m.REQUESTS):
        actual.update(request_id=request['id'], start=request['start'], end=request['end'])
    assert m.aggregate_gates(*args)['sections'] == 19376
    for mutate in [lambda a: a[4]['requests'].pop(), lambda a: a[2]['completed'].pop(),
                   lambda a: a[4]['requests'][1]['scored_input_comparison'].update(max_absolute_difference=1e-5),
                   lambda a: a[2]['completed'][0]['metrics'].update(ic_mean=float('nan'))]:
        changed = deepcopy(args); mutate(changed)
        with pytest.raises(ValueError): m.aggregate_gates(*changed)
