"""Reject impossible monthly training evidence before importing aggregates."""

from copy import deepcopy
import importlib.util
from pathlib import Path

import pytest


spec=importlib.util.spec_from_file_location('validation_import',Path(__file__).resolve().parents[1]/'scripts/import_validation_state.py')
module=importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


def audit_case():
    return dict(rows=4800,start='2024-02-01 00:00:00',end='2024-02-29 23:59:59',
        cpu_model_audit=[dict(cutoff='2024-02-01 00:00:00',
        training_rows=600000,training_days=126,prediction_rows=4800,trained=True,
        latest_origin='2024-01-30 15:00:00',latest_endpoint='2024-01-31 15:00:00',feature_count=10)])


def test_valid_mature_fit_and_warmup():
    module.check_cpu_months(audit_case())
    case=audit_case()
    case['cpu_model_audit'][0].update(trained=False,training_rows=0,training_days=0)
    module.check_cpu_months(case)


@pytest.mark.parametrize('mutation', ['endpoint','count','samples','cutoff','skipped','future_fit'])
def test_rejects_immature_or_inconsistent_audit(mutation):
    case=deepcopy(audit_case())
    month=case['cpu_model_audit'][0]
    if mutation=='endpoint':
        month['latest_endpoint']=month['cutoff']
    elif mutation=='count':
        month['prediction_rows']-=1
    elif mutation=='samples':
        month['training_rows']=49999
    elif mutation=='cutoff':
        month['cutoff']='2024-02-02 00:00:00'
    elif mutation=='skipped':
        month['trained']=False
    else:
        month['cutoff']='2024-03-01 00:00:00'
    with pytest.raises(ValueError):
        module.check_cpu_months(case)


def slot_case():
    return dict(rows=4800,start='2024-02-01 00:00:00',end='2024-02-29 23:59:59',
        slot_model_audit=[dict(cutoff='2024-02-01 00:00:00',training_rows=96000,
            training_days=20,prediction_rows=4800,trained=True,trained_slots=list(range(16)),
            slot_training_sections=[20]*16,feature_count=48,
            latest_origin='2024-01-30 15:00:00',latest_endpoint='2024-01-31 15:00:00')])


def test_valid_slot_training_evidence():
    module.check_slot_months(slot_case())


@pytest.mark.parametrize('mutation',['future_endpoint','ineligible_slot','output_count'])
def test_rejects_invalid_slot_training_evidence(mutation):
    case=slot_case()
    month=case['slot_model_audit'][0]
    if mutation=='future_endpoint':
        month['latest_endpoint']=month['cutoff']
    elif mutation=='ineligible_slot':
        month['slot_training_sections'][0]=19
    else:
        month['prediction_rows']-=1
    with pytest.raises(ValueError):
        module.check_slot_months(case)


def test_rank_blend_separates_model_rows_from_pressure_only_output_rows():
    case=slot_case()
    case['rows']+=7
    with pytest.raises(ValueError):
        module.check_slot_months(case)
    assert module.check_slot_months(case,allow_pressure_only=True)==7
    case['rows']=4799
    with pytest.raises(ValueError):
        module.check_slot_months(case,allow_pressure_only=True)


def year_case():
    case=slot_case()
    months=case.pop('slot_model_audit')
    months[0].update(history_kind='year_prefix',snapshot_cutoff='2024-01-01 00:00:00',
                     latest_origin='2023-12-28 15:00:00',latest_endpoint='2023-12-29 15:00:00',
                     training_days=240,slot_training_sections=[240]*16,training_rows=1152000)
    case['year_model_audit']=months
    return case


def test_valid_dated_prefix_audit():
    assert module.check_year_months(year_case())==0


@pytest.mark.parametrize('mutation',['future_model','future_endpoint'])
def test_year_model_rejects_future_parameter_evidence(mutation):
    case=year_case()
    month=case['year_model_audit'][0]
    if mutation=='future_model':
        month['snapshot_cutoff']='2025-01-01 00:00:00'
    else:
        month['latest_endpoint']=month['snapshot_cutoff']
    with pytest.raises(ValueError):
        module.check_year_months(case)
