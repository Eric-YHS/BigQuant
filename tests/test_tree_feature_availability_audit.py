import importlib.util
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location('tree_feature_audit',ROOT/'scripts/audit_tree_feature_availability.py')
AUDIT = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(AUDIT)


def test_embedded_sql_matches_actual_shared_training_query():
    spec = AUDIT.embedded_spec(ROOT/'notebooks/candidates/M031/factor.ipynb')
    location = ROOT/'experiments/zr_v2_v3_ens/code'
    sys.path.insert(0,str(location))
    try:
        module = importlib.import_module('panel3')
        assert spec['sql'] == module.slot_sql3('__BAR__')
    finally:
        sys.path.pop(0)
    assert "NOT IN ('1130','1500')" in spec['sql']
    assert len(spec['actual_features']) == 135
    assert 'abuy_l5' not in spec['actual_features']


def test_original_factory_catalogue_has_exactly_one_excluded_feature():
    module_spec = importlib.util.spec_from_file_location('shared_feat_test',ROOT/'experiments/zr_v2_v3_ens/code/feat.py')
    factory = importlib.util.module_from_spec(module_spec)
    module_spec.loader.exec_module(factory)
    class SyntheticPanel:
        S = pd.DataFrame(columns=['ofi','im50','cl0'])
        def mat(self,column,dtype=np.float32):
            return (2+np.arange(96*3).reshape(96,3)/100).astype(dtype)
    with np.errstate(all='ignore'):
        names = list(factory.base_series(SyntheticPanel()))
    actual = AUDIT.embedded_spec(ROOT/'notebooks/candidates/M031/factor.ipynb')['actual_features']
    assert len(names) == 136
    assert [k for k in names if k not in actual] == ['abuy_l5']
    assert [k for k in names if k != 'abuy_l5'] == actual


def test_storage_precision_matches_training_keep64():
    frame = pd.DataFrame({'a':[1.234567891],'obi1':[1.234567891],
                          'buy_l5':[1.234567891],'am4':[1.234567891]})
    converted = AUDIT.normalize_training_storage(frame)
    assert converted.a.dtype == np.float64
    assert converted.buy_l5.dtype == np.float64
    assert converted.am4.dtype == np.float64
    assert converted.obi1.dtype == np.float32
    assert frame.obi1.dtype == np.float64


def test_threshold_is_strict_and_prefix_uses_its_own_denominator():
    months = [dict(start='2023-01-01',present_rows=10,feature_names=['x','abuy_l5'],
                   finite_counts={'x':9,'abuy_l5':10}),
              dict(start='2024-01-01',present_rows=90,feature_names=['x','abuy_l5'],
                   finite_counts={'x':90,'abuy_l5':0})]
    result = AUDIT.summarize(months,['x'])
    assert result['2024']['selected_feature_names'] == ['abuy_l5']
    assert result['2024']['finite_rates']['x'] == .9
    assert result['all_panel']['selected_feature_names'] == ['x']
    assert result['all_panel']['finite_rates']['x'] == .99
    assert not result['2024']['selected_order_matches_actual']


@pytest.mark.parametrize('timestamp_unit',['ns','us','ms'])
def test_observed_presence_mask_counts_missing_and_future_names_correctly(timestamp_unit):
    spec = AUDIT.embedded_spec(ROOT/'notebooks/candidates/M031/factor.ipynb')
    grid = pd.to_datetime(['2021-01-04 '+s[:2]+':'+s[2:] for s in AUDIT.SLOTS])
    frame = pd.DataFrame([(d,d.normalize(),i,1.) for d in grid for i in ['A','B']],
                         columns=['slot','td','instrument','c'])
    frame = frame.drop(frame.index[-1]).reset_index(drop=True)
    frame['slot'] = frame.slot.dt.as_unit(timestamp_unit)
    frame['td'] = frame.td.dt.as_unit(timestamp_unit)
    frame.loc[0,'c'] = np.nan
    factory = lambda panel:{'x':panel.mat('c')}
    out = AUDIT.count_window(frame,'2021-01-01','2021-01-31',spec,factory,'2021-01-01')
    assert out['present_rows'] == 31
    assert out['finite_counts']['x'] == 30
    assert out['sections'] == 16
    with pytest.raises(ValueError,match='Duplicate'):
        AUDIT.count_window(pd.concat([frame,frame.iloc[:1]]),'2021-01-01','2021-01-31',spec,factory,'2021-01-01')
    with pytest.raises(ValueError,match='16-slot grid'):
        AUDIT.count_window(frame[frame.slot != grid[-1]],'2021-01-01','2021-01-31',spec,factory,'2021-01-01')


def test_grid_diagnostic_distinguishes_unit_difference_from_missing_timestamps():
    grid = pd.DatetimeIndex(pd.to_datetime(['2021-01-04 09:45','2021-01-04 10:00']))
    observed = grid.as_unit('us')
    result = AUDIT.grid_diagnostic(observed,grid)
    assert not result['raw_equals']
    assert result['normalized_equals']
    assert result['missing_count'] == result['extra_count'] == 0
    broken = AUDIT.grid_diagnostic(observed[:1],grid)
    assert not broken['normalized_equals']
    assert broken['missing_count'] == 1
    assert broken['missing_sample'] == ['2021-01-04 10:00:00']


def test_partial_month_warmup_boundaries_and_restricted_range():
    assert list(AUDIT.monthly_windows('2021-01-20','2021-02-03')) == [
        (pd.Timestamp('2021-01-20'),pd.Timestamp('2021-01-31')),
        (pd.Timestamp('2021-02-01'),pd.Timestamp('2021-02-03'))]
    with pytest.raises(ValueError,match='original'):
        AUDIT.run({'bar1m':'authorized'},'unused','unused','unused',start='2022-01-01')


def test_recoverable_query_retries_past_eight_failures_with_capped_wait(monkeypatch):
    calls,waits = [],[]
    class Response:
        def df(self):
            return pd.DataFrame({'x':[1]})
    def query(*args,**kwargs):
        calls.append(1)
        if len(calls) <= 10:
            raise RuntimeError('HTTP status 503 upstream unavailable')
        return Response()
    monkeypatch.setattr(AUDIT.time,'sleep',waits.append)
    result = AUDIT.query_with_retry(query,'sql',['first','last'])
    assert len(calls) == 11
    assert len(waits) == 10
    assert waits == [1,2,4,8,16,30,30,30,30,30]
    assert result.x.tolist() == [1]
    with pytest.raises(RuntimeError,match='permission'):
        AUDIT.query_with_retry(lambda *a,**k: (_ for _ in ()).throw(RuntimeError('permission denied')),'sql',[])


@pytest.mark.parametrize('error',[TimeoutError(''),ConnectionError(''),RuntimeError('HTTP status 408'),
    RuntimeError('HTTP status 409'),RuntimeError('HTTP status 425'),RuntimeError('HTTP status 429'),
    RuntimeError('upstream server error 599'),RuntimeError('interrupted stream')])
def test_transient_failure_classification(error):
    assert AUDIT.recoverable(error)


@pytest.mark.parametrize('message',['authentication failed HTTP 503','not found','syntax error',
                                   'invalid argument','HTTP status 401','unrecognized column'])
def test_deterministic_failure_classification(message):
    assert not AUDIT.recoverable(RuntimeError(message))


def test_cache_queries_each_month_once_and_clips_exact_warmup():
    calls = []
    class Response:
        def __init__(self,frame):
            self.frame = frame
        def df(self):
            return self.frame
    def query(sql,filters,compression):
        first,last = pd.to_datetime(filters['date'])
        calls.append((first,last))
        assert first.day == 1
        assert last.day == last.days_in_month
        days = pd.date_range(first.normalize(),last.normalize(),freq='D')
        return Response(pd.DataFrame({'td':days,'synthetic_value':np.arange(len(days))}))
    cache = {}
    for first,last in AUDIT.monthly_windows('2021-01-01','2021-12-31'):
        frame,count = AUDIT.window_frame(cache,query,'sql',first,last,'2021-01-01')
        assert count == 1
        assert frame.td.min() == max(pd.Timestamp('2021-01-01'),first-pd.Timedelta(days=60))
        assert frame.td.max() == last
        assert not frame.td.duplicated().any()
        assert len(cache) <= 4
        assert sum(len(f) for f in cache.values()) <= 92
    assert len(calls) == 12
    # On process restart, only its first pending month needs history queries.
    cache = {}
    _,count = AUDIT.window_frame(cache,query,'sql',pd.Timestamp('2021-07-01'),pd.Timestamp('2021-07-31'),'2021-01-01')
    assert count == 3
    _,count = AUDIT.window_frame(cache,query,'sql',pd.Timestamp('2021-08-01'),pd.Timestamp('2021-08-31'),'2021-01-01')
    assert count == 1
