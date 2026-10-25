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


def test_observed_presence_mask_counts_missing_and_future_names_correctly():
    spec = AUDIT.embedded_spec(ROOT/'notebooks/candidates/M031/factor.ipynb')
    grid = pd.to_datetime(['2021-01-04 '+s[:2]+':'+s[2:] for s in AUDIT.SLOTS])
    frame = pd.DataFrame([(d,d.normalize(),i,1.) for d in grid for i in ['A','B']],
                         columns=['slot','td','instrument','c'])
    frame = frame.drop(frame.index[-1]).reset_index(drop=True)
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


def test_partial_month_warmup_boundaries_and_restricted_range():
    assert list(AUDIT.monthly_windows('2021-01-20','2021-02-03')) == [
        (pd.Timestamp('2021-01-20'),pd.Timestamp('2021-01-31')),
        (pd.Timestamp('2021-02-01'),pd.Timestamp('2021-02-03'))]
    with pytest.raises(ValueError,match='original'):
        AUDIT.run({'bar1m':'authorized'},'unused','unused','unused',start='2022-01-01')
