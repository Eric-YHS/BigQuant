"""Keep complete native gates and bind their score input to research provenance."""

from copy import deepcopy
import importlib.util
import json
from pathlib import Path

import pandas as pd
import pytest

ROOT=Path(__file__).resolve().parents[1]


def module(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT/'scripts'))
    spec=importlib.util.spec_from_file_location('full135_native_contract_test',ROOT/'scripts/run_full135_checks.py')
    value=importlib.util.module_from_spec(spec);spec.loader.exec_module(value);return value


def make_plan(m,tmp_path):
    metric=dict(ic_mean=.03,ic_ir=.6,sharpe_ratio=20.,turnover=.7,max_drawdown=.1)
    factor=tmp_path/'factor.parquet';factor.write_bytes(b'synthetic-factor-cache')
    research_path=tmp_path/'research.json';state_path=tmp_path/'research.state.json'
    notebook_hash='a'*64
    research=dict(candidate='M049',candidate_notebook={'sha256':notebook_hash})
    research_path.write_text(json.dumps(research),encoding='utf-8')
    state=dict(status='complete',plan_sha256=m.sha(research_path),
        factor_caches={'M049':dict(sha256=m.sha(factor),notebook_sha256=notebook_hash)},
        completed=[dict(experiment='M049',start=m.REFERENCE[0],end=m.REFERENCE[1],metrics=metric)])
    state_path.write_text(json.dumps(state),encoding='utf-8')
    spec=dict(start=m.REFERENCE[0],end=m.REFERENCE[1],factor=str(factor),factor_sha256=m.sha(factor),
        research_plan=str(research_path),research_plan_sha256=m.sha(research_path),
        research_state=str(state_path),research_state_sha256=m.sha(state_path))
    return dict(dependency_sha256=m.DEPENDENCY_SHA256,blend_kind='full135_successor',experiment='M049',
        script_sha256='b'*64,notebook_sha256=notebook_hash,requests=deepcopy(m.REQUESTS),
        datasources={'bar1m':'authorized_table'},absolute_tolerance=1e-7,
        scope=dict(start=m.SCOPE[0],end=m.SCOPE[1],comparison_components=spec,
            evaluations=[dict(case_id='M049-PRIMARY',start=m.REFERENCE[0],end=m.REFERENCE[1],expected_metrics=metric)]))


def test_scored_input_is_bound_to_completed_research_and_actual_metrics(monkeypatch,tmp_path):
    m=module(monkeypatch);plan=make_plan(m,tmp_path)
    frame=pd.DataFrame(dict(date=pd.to_datetime(['2024-01-02 09:45']),instrument=['synthetic'],factor=[.5]))
    pd.testing.assert_frame_equal(m.scored_reference({},plan,reader=lambda _:frame),frame)
    changed=deepcopy(plan);changed['scope']['evaluations'][0]['expected_metrics']['ic_mean']+=.001
    with pytest.raises(ValueError,match='actual official research'):
        m.scored_reference({},changed,reader=lambda _:frame)


@pytest.mark.parametrize('kind',['missing_request','shortened_scope','loose_tolerance','missing_metric','wrong_candidate'])
def test_all_native_gates_remain_required(monkeypatch,tmp_path,kind):
    m=module(monkeypatch);plan=make_plan(m,tmp_path)
    if kind=='missing_request':plan['requests'].pop()
    elif kind=='shortened_scope':plan['scope']['start']='2024-01-01 00:00:00'
    elif kind=='loose_tolerance':plan['absolute_tolerance']=.01
    elif kind=='missing_metric':plan['scope']['evaluations'][0]['expected_metrics'].pop('turnover')
    elif kind=='wrong_candidate':plan['experiment']='M001'
    with pytest.raises(ValueError):m.validate_plan(plan)


def test_modified_scored_factor_is_rejected(monkeypatch,tmp_path):
    m=module(monkeypatch);plan=make_plan(m,tmp_path)
    Path(plan['scope']['comparison_components']['factor']).write_bytes(b'changed-cache')
    with pytest.raises(ValueError,match='provenance changed'):
        m.scored_reference({},plan)
