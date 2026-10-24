"""Check runtime-gate failures, annual coverage and public metric extraction."""

import importlib.util
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest


spec=importlib.util.spec_from_file_location('cpu_scope',Path(__file__).resolve().parents[1]/'scripts/run_cpu_scope_diagnostics.py')
module=importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


def test_transient_retries_are_capped_and_preserve_operation():
    attempts=[]
    waits=[]
    def operation():
        attempts.append(1)
        if len(attempts)<=7:
            raise ConnectionError('connection reset')
        return 'finished'
    result=module.retry_call(operation,lambda error:True,lambda *args:None,sleep=waits.append)
    assert result=='finished' and len(attempts)==8
    assert waits==[2,4,8,16,30,30,30]


@pytest.mark.parametrize('error',[MemoryError(),RuntimeError('HTTP 500 server error: out of memory'),
                                RuntimeError('memory limit exceeded')])
def test_resource_exhaustion_does_not_enter_transient_loop(error):
    def operation():
        raise error
    with pytest.raises(type(error)):
        module.retry_call(operation,lambda item:True,lambda *args:pytest.fail('Unexpected retry'))


def test_metric_capture_supports_the_official_log_and_attribute_forms():
    def logged(**kwargs):
        print('ic_mean=0.01 ic_ir=0.2 sharpe_ratio=3 turnover=0.4 max_drawdown=0.15')
        return SimpleNamespace()
    metrics=module.official_metrics(logged,None)
    assert metrics==dict(ic_mean=.01,ic_ir=.2,sharpe_ratio=3.,turnover=.4,max_drawdown=.15)
    assert module.official_metrics(lambda **kwargs:SimpleNamespace(**metrics),None)==metrics
    with pytest.raises(ValueError):
        module.official_metrics(lambda **kwargs:SimpleNamespace(ic_mean=np.nan),None)


def test_annual_scope_rejects_boundary_and_monthly_evidence_changes():
    frame=pd.DataFrame(dict(date=pd.to_datetime(['2024-01-02 09:45']),instrument=['A'],factor=[.1]))
    reference=dict(rows=1,start='2024-01-01 00:00:00',end='2024-12-31 23:59:59',cpu_model_audit=[{'cutoff':'2024-01-01'}])
    module.validate_year(frame,reference,reference['cpu_model_audit'])
    with pytest.raises(ValueError,match='monthly fitting'):
        module.validate_year(frame,reference,[])
    changed=frame.copy()
    changed['date']=pd.Timestamp('2025-01-02 09:45')
    with pytest.raises(ValueError,match='coverage'):
        module.validate_year(changed,reference,reference['cpu_model_audit'])
