import ast
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
LOADER = importlib.util.spec_from_file_location('fragment_trainer',ROOT/'scripts/train_zr_fragment_sealed.py')
FRAGMENT = importlib.util.module_from_spec(LOADER)
LOADER.loader.exec_module(FRAGMENT)


def test_fragmentation_is_additional_information_when_full_window_avg_size_equal():
    # Both windows have amount/deal count=100; different recent trade count
    # distinguishes concentrated large prints from many smaller recent prints.
    result = FRAGMENT.fragmentation_feature([1,4],[200,200],[10,10],[1000,1000])
    np.testing.assert_allclose(result,np.log([.5,2.]),rtol=1e-7)
    assert result[0] < 0 < result[1]


def test_log_formula_avoids_overflow_and_rejects_all_nonpositive_or_invalid_inputs():
    result = FRAGMENT.fragmentation_feature([1e300,0,-1,np.nan,1,1],
                                          [1e300,1,1,1,np.inf,1],
                                          [1e300,1,1,1,1,0],
                                          [1e300,1,1,1,1,1])
    assert result[0] == 0
    assert np.isnan(result[1:]).all()
    assert result.dtype == np.float32
    assert FRAGMENT.fragmentation_feature(2.,4.,4.,8.).item() == 0.


def test_factory_preserves_original_arrays_and_matches_training_inference_formula():
    source = {'dn_l5':np.array([[2.,4.]]),'a_l5':np.array([[100.,100.]]),
              'dn':np.array([[10.,10.]]),'a':np.array([[1000.,1000.]])}
    original = np.array([[7.,9.]],dtype=np.float32)
    panel = SimpleNamespace(S=pd.DataFrame(columns=source),mat=lambda name,dtype:source[name].astype(dtype))
    result = FRAGMENT.fragment_feature_factory(panel,lambda _:dict(original=original))
    assert result['original'] is original
    np.testing.assert_array_equal(result['frag_l5'],FRAGMENT.fragmentation_feature(*[source[k] for k in FRAGMENT.REQUIRED_FIELDS]))
    with pytest.raises(ValueError,match='collides'):
        FRAGMENT.fragment_feature_factory(panel,lambda _:dict(frag_l5=original))
    with pytest.raises(ValueError,match='Missing'):
        FRAGMENT.fragment_feature_factory(SimpleNamespace(S=pd.DataFrame()),lambda _:dict(original=original))


def test_feature_names_append_once_without_availability_filter():
    original = [f'f{i}' for i in range(73)]
    result = FRAGMENT.fixed_fragment_names(original)
    assert result[:-1] == original
    assert result[-1] == 'frag_l5'
    assert len(result) == 74
    with pytest.raises(ValueError,match='73'):
        FRAGMENT.fixed_fragment_names(result)


def test_counts_use_raw_presence_and_requested_month_only():
    feature = np.array([[1.,np.nan],[np.nan,1.],[np.nan,1.]])
    present = np.array([[1,0],[1,1],[0,1]],dtype=bool)
    counts = FRAGMENT.fragmentation_availability(feature,present,[1,2])
    assert counts['present_rows'] == 3
    assert counts['finite_rows'] == 2
    assert counts['finite_rate'] == pytest.approx(2/3)


def test_actual_strict_sql_has_all_fields_and_labt_causal_window():
    nb = json.loads((ROOT/'notebooks/candidates/M031/factor.ipynb').read_text(encoding='utf-8'))
    source = '\n'.join(''.join(c['source']) for c in nb['cells'] if c['cell_type']=='code')
    main = next(n for n in ast.parse(source).body if isinstance(n,ast.FunctionDef) and n.name=='tree_components_main')
    assignment = {n.targets[0].id:n.value for n in main.body if isinstance(n,ast.Assign) and isinstance(n.targets[0],ast.Name)}
    sql = ast.literal_eval(assignment['SLOT_SQL'])
    assert "sum(dn) FILTER (WHERE date > labt - INTERVAL '5 minutes') AS dn_l5" in sql
    assert "sum(a) FILTER (WHERE date > labt - INTERVAL '5 minutes') AS a_l5" in sql
    assert 'sum(v) AS v, sum(a) AS a, sum(dn) AS dn' in sql
    assert "NOT IN ('1130','1500')" in sql
    assert 'dn_l5' not in ast.literal_eval(assignment['FEATURES'])


def test_extension_keeps_mature_label_risk_and_fixed_model_paths_parameterized():
    baseline = (ROOT/'scripts/train_zr_v2_sealed.py').read_text(encoding='utf-8')
    source = FRAGMENT.fragment_run_source(baseline)
    ast.parse(source)
    assert 'x[:, 73]' not in source
    assert 'shape=(total, 74)' not in source
    assert 'shape=(total, feature_count+1)' in source
    assert 'x[:, feature_count] = rr % 16' in source
    assert "pooled_linear(x, arrays['y'], x[:, feature_count], mask, feature_count)" in source
    assert "prefix_mask(arrays['origins'], arrays['endpoints'], cutoff)" in source
    assert 'risk = lag_exposures(exposure, days)' in source
    assert 'lgb.train(output[\'params\'], training, num_boost_round=120)' in source
    assert 'fragment_feature_factory(panel, factory.base_series)' in source
    assert 'feature_validity=state[\'feature_validity\']' in source


def test_later_slot_changes_do_not_affect_earlier_fragment_features():
    values = [np.array([[1.,2.],[3.,4.]]) for _ in range(4)]
    before = FRAGMENT.fragmentation_feature(*values)
    values[0][1] *= 100
    after = FRAGMENT.fragmentation_feature(*values)
    np.testing.assert_array_equal(before[0],after[0])


def test_actual_derived_matrix_loop_keeps_all_73_baseline_inputs_bitwise_identical():
    baseline_path = ROOT/'scripts/train_zr_v2_sealed.py'
    loader = importlib.util.spec_from_file_location('baseline_matrix_test',baseline_path)
    baseline = importlib.util.module_from_spec(loader)
    loader.loader.exec_module(baseline)
    source = FRAGMENT.fragment_run_source(baseline_path.read_text(encoding='utf-8'))
    nodes = ast.walk(ast.parse(source))
    loop = next(n for n in nodes if isinstance(n,ast.For) and ast.unparse(n.target)=='(k, name)')
    rng = np.random.default_rng(13)
    names = [f'f{i}' for i in range(73)]
    matrices = {name:rng.normal(size=(4,5)).astype(np.float32) for name in names}
    matrices[names[0]][0,0] = np.nan
    matrices['frag_l5'] = rng.normal(size=(4,5)).astype(np.float32)
    rr,nn = np.nonzero(np.ones((4,5),dtype=bool))
    expected = np.column_stack([np.nan_to_num(baseline.zscore(matrices[name]))[rr,nn] for name in names]).astype(np.float32)
    scope = dict(np=np,names=names+['frag_l5'],features=matrices,rr=rr,nn=nn,
                 x=np.empty((len(rr),75),dtype=np.float32),zscore=baseline.zscore)
    exec(compile(ast.Module(body=[loop],type_ignores=[]),'actual fragment matrix loop','exec'),scope)
    np.testing.assert_array_equal(scope['x'][:,:73],expected)
    np.testing.assert_array_equal(scope['x'][:,73],np.nan_to_num(baseline.zscore(matrices['frag_l5']))[rr,nn].astype(np.float32))
