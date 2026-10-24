"""Prevent inconsistent full-range or bootstrap summaries being accepted."""

from copy import deepcopy
import importlib.util
from pathlib import Path
import sys

import pytest


sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
spec=importlib.util.spec_from_file_location('scope_import',Path(__file__).resolve().parents[1]/'scripts/import_cpu_scope_diagnostics.py')
module=importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


def records():
    audit=[dict(cutoff='2024-01-01 00:00:00',training_rows=0,training_days=0,prediction_rows=63360,trained=False)]
    metric=dict(ic_mean=.01,ic_ir=.2,sharpe_ratio=3.,turnover=.4,max_drawdown=.15)
    reference=dict(case_id='M002-Y2024',start='2024-01-01 00:00:00',end='2024-01-31 23:59:59',rows=63360,sections=352,
                   metrics=metric,cpu_model_audit=audit)
    plan=dict(experiment='M002',notebook_sha256='abc',annual_reference_cases=[reference],
              start=reference['start'],end=reference['end'],official_ic_tolerance=1e-5,
              settings=dict(block_trading_days=[5,20],bootstrap_samples=2000,seed=20261023))
    case=dict(**reference,experiment='M002',notebook_sha256='abc',monthly_audit_equal=True,
              metric_differences_from_annual={key:0. for key in metric},ic_within_tolerance=True,
              all_metrics_within_1e_8=True,raw_inference_by_block_days={str(block):dict(days=20,
                bootstrap_block_trading_days=block,bootstrap_samples=2000,bootstrap_seed=20261023,
                mean_daily_rank_ic=.01,bootstrap_ci95=[-.01,.03]) for block in (5,20)})
    state=dict(status='complete',completed=[case],full_request_rows=63360,full_request_sections=352,
               full_request_compute_seconds=10.,factor_return_rss_mb=5.,process_peak_rss_mb=7.,cpu_model_audit=audit)
    return state,plan


def test_valid_partition_and_two_block_lengths():
    state,plan=records()
    module.validate_records(state,plan)


@pytest.mark.parametrize('kind',['rows','difference','flag','bootstrap','missing','fit','profile','memory'])
def test_rejects_inconsistent_aggregate_evidence(kind):
    state,plan=deepcopy(records())
    case=state['completed'][0]
    if kind=='rows':
        state['full_request_rows']=3
    elif kind=='difference':
        case['metric_differences_from_annual']['ic_mean']=.1
    elif kind=='flag':
        case['all_metrics_within_1e_8']=False
    elif kind=='bootstrap':
        case['raw_inference_by_block_days']['20']['days']=19
    elif kind=='missing':
        state['completed']=[]
    elif kind=='fit':
        state['cpu_model_audit'][0]['cutoff']='2025-01-01 00:00:00'
    elif kind=='profile':
        del state['full_request_compute_seconds']
    else:
        state['process_peak_rss_mb']=1.
    with pytest.raises(ValueError):
        module.validate_records(state,plan)
