import copy
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
import run_shared_m055_capture as capture
import run_shared_consensus_research as research
import run_shared_consensus_checks as checks
import prepare_shared_consensus_submission as prepare
from run_full135_research import source


def test_actual_frozen_consensus_packaging_proof():
    parent = source(ROOT / 'notebooks/candidates/M055/factor.ipynb')
    helper = (ROOT / 'src/gifp_factor/consensus_blend.py').read_text(encoding='utf-8')
    for identity in ['M057', 'M058']:
        candidate = source(ROOT / ('notebooks/candidates/' + identity + '/factor.ipynb'))
        proof = research.packaged_source_proof(parent, candidate, identity, helper)
        assert proof['complete_parent_source_equal'] and proof['actual_packaged_main_used']
        with pytest.raises(ValueError, match='changes the parent'):
            research.packaged_source_proof(parent, candidate.replace('tree_components_main(datasources,start.normalize(),end)',
                'tree_components_main(datasources,start,end)'), identity, helper)


def test_bounded_provider_enforces_mapping_and_full_source_interval():
    frame = pd.DataFrame(dict(date=pd.to_datetime(['2024-01-31 10:00', '2024-02-01 10:00']),
                              instrument=['A', 'A'], factor=[1., 2.]))
    provide = capture.bounded_provider(frame, {'bar1m': 'authorized'}, capture.SCOPE)
    result = provide({'bar1m': 'authorized'}, '2024-02-01', '2024-02-01 11:00')
    assert list(result.factor) == [2.]
    result.loc[:, 'factor'] = 99.
    assert list(frame.factor) == [1., 2.]
    for mapping, first, last in [({'bar1m': 'other'}, '2024-01-01', '2024-02-01'),
                                 ({'bar1m': 'authorized'}, '2020-12-31', '2024-02-01'),
                                 ({'bar1m': 'authorized'}, '2024-01-01', '2026-01-01')]:
        with pytest.raises(ValueError, match='outside'):
            provide(mapping, first, last)


def test_frame_contract_rejects_nonfinite_duplicate_and_wrong_interval():
    frame = pd.DataFrame(dict(date=pd.to_datetime(['2024-01-31 10:00']), instrument=['A'], factor=[1.]))
    capture.frame_contract(frame, capture.KEYS + ['factor'], capture.SCOPE)
    for changed in [pd.concat([frame, frame]), frame.assign(factor=np.nan),
                    frame.assign(date=pd.to_datetime(['2026-01-01']))]:
        with pytest.raises(ValueError): capture.frame_contract(changed, capture.KEYS + ['factor'], capture.SCOPE)


def native_fixture(tmp_path):
    plan = json.loads((ROOT / 'configs/full135_native_m055_dx_plan.json').read_bytes())
    state = dict(status='complete', notebook_sha256=capture.PARENT_SHA,
        script_sha256=plan['script_sha256'], completed=[dict(request_id=r['id'], start=r['start'], end=r['end'],
            checks=[dict(request=name, rows=1200, max_absolute_difference=0.) for name in ['prefix', 'intraday_suffix']])
            for r in plan['requests']], scope=dict(**capture.SCOPE, rows=5807304, sections=19376,
            output_columns=['date', 'instrument', 'factor'], coverage_validated=True,
            yearly_coverage=[dict(year=y, rows=1, sections=1) for y in range(2021, 2026)],
            scored_input_comparison=dict(keys_equal=True, rows=100, max_absolute_difference=0.),
            late_control_comparison=dict(keys_equal=True, rows=100, max_absolute_difference=0.)),
        evaluations=[dict(case_id=c['case_id'], start=c['start'], end=c['end'], metrics=c['expected_metrics'])
                     for c in plan['scope']['evaluations']])
    path = tmp_path / 'plan.json'; path.write_text(json.dumps(plan), encoding='utf-8')
    digest = capture.sha(path); state['plan_sha256'] = digest
    state_path = tmp_path / 'state.json'
    spec = dict(plan=dict(file=str(path), sha256=digest), state=str(state_path))
    return state, state_path, spec


def test_complete_native_parent_evidence_required(tmp_path):
    state, path, spec = native_fixture(tmp_path)
    path.write_text(json.dumps(state), encoding='utf-8')
    assert capture.native_evidence(spec)['sections'] == 19376
    mutations = [lambda s: s.update(status='running'),
                 lambda s: s['completed'].pop(),
                 lambda s: s['completed'][0]['checks'].pop(),
                 lambda s: s['scope'].update(sections=19375),
                 lambda s: s['scope']['late_control_comparison'].update(max_absolute_difference=float('nan')),
                 lambda s: s['evaluations'][0]['metrics'].update(ic_mean=.2)]
    for mutate in mutations:
        changed = copy.deepcopy(state); mutate(changed)
        path.write_text(json.dumps(changed), encoding='utf-8')
        with pytest.raises(ValueError): capture.native_evidence(spec)


def test_research_windows_include_correct_primary_and_halves():
    assert len(research.WINDOWS) == 10
    assert research.WINDOWS[1] == dict(id='PRIMARY24_25', start='2024-01-01 00:00:00', end='2025-12-30 23:59:59')
    assert research.WINDOWS[-1]['end'] == capture.SCOPE['end']


def prepared_fixture():
    years = [dict(year=y, rows=100, sections=4000 if y < 2025 else 3376) for y in range(2021, 2026)]
    proof = dict(proven=True)
    captured = dict(status='complete', native_parent=proof, validation_kind='shared_kernel_replay',
        coverage=dict(coverage_validated=True, sections=19376, rows=500,
            output_columns=['date', 'instrument', 'factor'], yearly_coverage=years),
        comparisons=[dict(label=label, start=first, end=last, rows=100, keys_equal=True, max_absolute_difference=0.)
            for label, first, last in [('early_scored', '2022-01-01 00:00:00', '2023-12-31 23:59:59'),
                                     ('late_scored', capture.LATE['start'], capture.LATE['end'])]])
    research_plan = dict(windows=research.WINDOWS, candidates=dict.fromkeys(research.SPECS))
    researched = dict(status='complete', validation_kind='shared_kernel_replay', capture_state_sha256='a' * 64,
                     completed=[], factor_caches={})
    checked_state = dict(status='complete', research_state_sha256='b' * 64,
        validation_kind='actual_short_native_requests_plus_shared_kernel_five_year_replay', candidates={})
    checks_plan = dict(requests=checks.REQUESTS, absolute_tolerance=1e-7)
    for identity in research.SPECS:
        factor = dict(sha256='c' * 64, notebook_sha256=research.CANDIDATE_SHA[identity],
                      coverage_validated=True, sections=19376, rows=500, yearly_coverage=years)
        researched['factor_caches'][identity] = factor
        for window in research.WINDOWS:
            researched['completed'].append(dict(experiment=identity, case_id=identity + '-' + window['id'],
                start=window['start'], end=window['end'], notebook_sha256=research.CANDIDATE_SHA[identity],
                factor_sha256='c' * 64, metrics=dict.fromkeys(prepare.METRICS, .1), rows=100, sections=100))
        checked_state['candidates'][identity] = dict(notebook_sha256=research.CANDIDATE_SHA[identity],
            scored_factor=factor, full_scope_validation_kind='shared_kernel_replay',
            requests=[dict(request_id=r['id'], start=r['start'], end=r['end'], rows=100, coverage_validated=True,
                scored_input_comparison=dict(rows=100, max_absolute_difference=0.),
                checks=[dict(request=name, rows=100, max_absolute_difference=0.) for name in ['prefix', 'intraday_suffix']])
                for r in checks.REQUESTS])
    return [{}, captured, research_plan, researched, checks_plan, checked_state, proof, 'a' * 64, 'b' * 64]


def test_preparer_requires_actual_metrics_scored_hashes_native_requests_and_coverage():
    args = prepared_fixture()
    assert len(prepare.evidence('M057', *args)) == 10
    mutations = [lambda a: a[3]['completed'][1].update(factor_sha256='d' * 64),
                 lambda a: a[3]['completed'][1].update(end='2024-01-31 23:59:59'),
                 lambda a: a[3]['completed'][0]['metrics'].update(ic_mean=float('nan')),
                 lambda a: a[5]['candidates']['M057']['requests'].pop(),
                 lambda a: a[5]['candidates']['M057']['requests'][0]['scored_input_comparison'].update(max_absolute_difference=1e-6),
                 lambda a: a[1]['coverage']['yearly_coverage'].pop(),
                 lambda a: a[3].update(capture_state_sha256='d' * 64)]
    for mutate in mutations:
        changed = copy.deepcopy(args); mutate(changed)
        with pytest.raises(ValueError): prepare.evidence('M057', *changed)
