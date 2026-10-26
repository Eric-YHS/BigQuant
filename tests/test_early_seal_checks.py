"""Expanded-model checks retain full scope and bind unchanged late predictions."""

from copy import deepcopy
import importlib.util
from pathlib import Path

import pandas as pd
import pytest

ROOT=Path(__file__).resolve().parents[1]


def module(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT/'scripts'))
    spec=importlib.util.spec_from_file_location('expanded_model_native_test',ROOT/'scripts/run_early_seal_checks.py')
    value=importlib.util.module_from_spec(spec);spec.loader.exec_module(value);return value


def plan_and_frame(m,tmp_path):
    frame=pd.DataFrame(dict(date=pd.to_datetime(['2024-02-01 09:45','2024-02-01 10:00','2025-07-01 09:45']),
        instrument=['synthetic_a','synthetic_a','synthetic_b'],factor=[.2,-.3,.5]))
    factor=tmp_path/'late.parquet';frame.to_parquet(factor,index=False)
    metrics=dict(ic_mean=.03,ic_ir=.6,sharpe_ratio=20.,turnover=.7,max_drawdown=.1)
    plan=dict(dependency_sha256=m.DEPENDENCY_SHA256,early_dependency_sha256=m.EARLY_DEPENDENCY_SHA256,
        blend_kind='full135_successor',experiment='M055',script_sha256='1'*64,notebook_sha256='2'*64,
        requests=deepcopy(m.REQUESTS),datasources={'bar1m':'authorized_bars'},absolute_tolerance=1e-7,
        scope=dict(start=m.SCOPE[0],end=m.SCOPE[1],comparison_components=dict(start=m.REFERENCE[0],end=m.REFERENCE[1],
            factor='early.parquet',factor_sha256='3'*64,research_plan='research.json',research_plan_sha256='4'*64,
            research_state='research.state.json',research_state_sha256='5'*64),
            late_control=dict(start='2024-02-01 00:00:00',end=m.SCOPE[1],factor=str(factor),factor_sha256=m.sha(factor),
                notebook=str(ROOT/'notebooks/candidates/M036/factor.ipynb'),
                notebook_sha256='73b1985ad00463fdd5795b9a496ff26400744d0c7c83858f7e49857dee075757'),
            evaluations=[dict(case_id='M055-PRIMARY22_23',start=m.REFERENCE[0],end=m.REFERENCE[1],expected_metrics=metrics)]))
    return plan,frame


def test_late_control_comparison_executes_inside_full_scope_run(monkeypatch,tmp_path):
    m=module(monkeypatch);plan,frame=plan_and_frame(m,tmp_path)
    m.validate_plan(plan)
    assert 'compare_late_control' in m.run.__code__.co_names
    result=m.compare_late_control(frame.copy(),plan)
    assert result['rows']==3 and result['max_absolute_difference']==0
    changed=frame.copy();changed.loc[0,'factor']+=.001
    with pytest.raises(ValueError,match='values changed'):
        m.compare_late_control(changed,plan)


@pytest.mark.parametrize('kind',['old_request_dates','short_scope','wrong_early_period','short_late_period','missing_dependency'])
def test_complete_early_and_late_validation_gates_are_required(monkeypatch,tmp_path,kind):
    m=module(monkeypatch);plan,_=plan_and_frame(m,tmp_path)
    if kind=='old_request_dates':plan['requests'][0]['start']='2023-01-03 00:00:00'
    elif kind=='short_scope':plan['scope']['start']='2022-01-01 00:00:00'
    elif kind=='wrong_early_period':plan['scope']['comparison_components']['start']='2024-01-01 00:00:00'
    elif kind=='short_late_period':plan['scope']['late_control']['start']='2025-01-01 00:00:00'
    elif kind=='missing_dependency':plan.pop('early_dependency_sha256')
    with pytest.raises(ValueError):m.validate_plan(plan)


def test_modified_late_control_cache_is_rejected(monkeypatch,tmp_path):
    m=module(monkeypatch);plan,frame=plan_and_frame(m,tmp_path)
    frame.loc[0,'factor']+=.1;frame.to_parquet(plan['scope']['late_control']['factor'],index=False)
    with pytest.raises(ValueError,match='scored rows changed'):
        m.compare_late_control(frame,plan)
