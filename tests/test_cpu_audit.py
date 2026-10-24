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
