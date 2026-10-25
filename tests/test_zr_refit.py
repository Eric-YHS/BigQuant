"""Check routing, mature activation and shared-feature refit construction."""

import ast
import hashlib
import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from gifp_factor.zr_refit import (blend_refit_components, predict_refit_components,
                                refit_main, refit_zscore_by_date, fragmentation_feature, normalize_refit_storage)


ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def builder(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT/'scripts'))
    spec = importlib.util.spec_from_file_location('refit_builder_tested', ROOT/'scripts/build_zr_refit_candidates.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def synthetic_model(features):
    return dict(linear={name: [float(i+1)]*16 for i, name in enumerate(features)},
                trees=[dict(feat=[0], thr=[1.], left=[-1], right=[-2], leaf=[-.5, .8]),
                       dict(feat=[], thr=[], left=[], right=[], leaf=[.1])])


def test_refit_routes_the_original_73_columns_from_a_reordered_full_matrix():
    features = ['a', 'b']
    full_features = ['unused', 'b', 'a']
    x = np.array([[999., 4., .9, 0.], [-999., -2., 1., 7.], [0., 0., 1.1, 15.]])
    linear, tree = predict_refit_components(x, full_features, features, synthetic_model(features))
    np.testing.assert_allclose(linear, [.9+2*4, 1.-2*2, 1.1])
    np.testing.assert_allclose(tree, [-.4, -.4, .9])
    x[:, 0] *= -10000
    after = predict_refit_components(x, full_features, features, synthetic_model(features))
    np.testing.assert_array_equal(linear, after[0])
    np.testing.assert_array_equal(tree, after[1])


def test_refit_handles_a_tree_using_the_appended_slot_index():
    model = synthetic_model(['a'])
    model['trees'] = [dict(feat=[1], thr=[7.], left=[-1], right=[-2], leaf=[-1., 1.])]
    _, predicted = predict_refit_components(np.array([[2., 0.], [2., 7.], [2., 8.], [2., 15.]]), ['a'], ['a'], model)
    np.testing.assert_array_equal(predicted, [-1., -1., 1., 1.])


def test_refit_routes_after_the_same_final_float32_quantization_as_training():
    # This value crosses a float64 split only after the training-cache float32 cast.
    value = .100000001
    quantized = float(np.float32(value))
    threshold = (value+quantized)/2
    model = synthetic_model(['a'])
    model['trees'] = [dict(feat=[0],thr=[threshold],left=[-1],right=[-2],leaf=[-1.,1.])]
    _, predicted = predict_refit_components(np.array([[value,0.]]),['a'],['a'],model)
    assert quantized > threshold > value
    np.testing.assert_array_equal(predicted,[1.])


def components():
    dates = pd.to_datetime(['2024-01-31 10:00']*4+['2024-02-01 10:00']*4+['2024-02-01 10:15']*4)
    base = pd.DataFrame({'date': dates, 'instrument': ['A', 'B', 'C', 'D']*3,
                         'factor': [0., 1., 2., 3.]*3})
    tree = base[['date', 'instrument']].copy()
    for name in ['lin', 'gb', 'clf5', 'clf12', 'clf25', 'book']:
        tree['c_'+name] = np.tile([1., -1., 2., 0.], 3)
    tree['c_v2lin'] = np.tile([-1., 2., 0., 1.], 3)
    tree['c_v2gb'] = np.tile([0., 1., 2., -1.], 3)
    tree = tree.iloc[4:].reset_index(drop=True)
    return base, tree


def test_original_three_child_structure_and_early_model_fallback():
    base, tree = components()
    result = blend_refit_components(base, tree)
    base_z = refit_zscore_by_date(base.factor, base.date)
    np.testing.assert_allclose(result.factor.iloc[:4], base_z[:4])
    full = sum(weight*tree['c_'+name] for name, weight in
               {'lin':.5, 'gb':1., 'clf5':1., 'clf12':1., 'clf25':1., 'book':.5}.items())
    expected = base_z[4:]+refit_zscore_by_date(full, tree.date)
    expected += 1.5*refit_zscore_by_date(tree.c_v2lin+tree.c_v2gb, tree.date)
    np.testing.assert_allclose(result.factor.iloc[4:], expected)
    assert list(result.columns) == ['date', 'instrument', 'factor']


def test_future_component_perturbation_does_not_change_earlier_sections():
    base, tree = components()
    before = blend_refit_components(base, tree)
    tree.loc[tree.date.eq(pd.Timestamp('2024-02-01 10:15')), ['c_v2lin', 'c_v2gb']] *= -1000
    after = blend_refit_components(base, tree)
    pd.testing.assert_frame_equal(before.iloc[:8], after.iloc[:8])


def test_request_wrapper_uses_full_first_day_and_inclusive_date_only_end():
    base, tree = components()
    calls = []
    def provider(frame):
        def read(mapping, start, end):
            calls.append((mapping, start))
            return frame
        return read
    result = refit_main(provider(base), provider(tree), {'bar1m':'authorized'},
                        '2024-02-01 10:00', '2024-02-01')
    assert len(result) == 8
    assert calls == [({'bar1m':'authorized'}, pd.Timestamp('2024-02-01'))]*2


def parameter_fixture(builder):
    original = json.loads((ROOT/'team_factors/zr_v2_linear_gbdt/factor.ipynb').read_text(encoding='utf-8'))
    text = '\n'.join(''.join(cell['source']) for cell in original['cells'] if cell['cell_type']=='code')
    features = builder.assignments(text, 'main')['FEATURES']
    strict = ROOT/'notebooks/candidates/M031/factor.ipynb'
    model = dict(status='complete', features=features, component_weights={'lin':1., 'gb':1.},
        num_boost_round=120, linear_ridge=50., params={'objective':'regression'},
        provenance=dict(sources={'strict':{'sha256':builder.sha(strict)}},
            activation='seal_year_February_1', exposure_lag_market_days=2,
            label_endpoint_condition='origin < seal_Jan1 and endpoint < seal_Jan1'), seals=[])
    for year in [2024, 2025, 2026]:
        record = synthetic_model(features)
        record.update(seal=year, cutoff=f'{year}-01-01 00:00:00', available_from=f'{year}-02-01 00:00:00',
            training_rows=1600, slot_training_rows=[100]*16, latest_origin=f'{year-1}-12-28 15:00:00',
            latest_endpoint=f'{year-1}-12-29 15:00:00', latest_risk_source=f'{year-1}-12-26 00:00:00',
            tree_export_max_absolute_difference=0.)
        model['seals'].append(record)
    return model


@pytest.mark.parametrize('corruption', ['status', 'year_end_label', 'risk_date', 'missing_seal', 'wrong_activation'])
def test_builder_rejects_incomplete_or_immature_parameter_artifacts(builder, tmp_path, corruption):
    model = parameter_fixture(builder)
    if corruption == 'status':
        model['status'] = 'training'
    elif corruption == 'year_end_label':
        model['seals'][0]['latest_endpoint'] = '2024-01-02 15:00:00'
    elif corruption == 'risk_date':
        model['seals'][0]['latest_risk_source'] = '2023-12-28 00:00:00'
    elif corruption == 'missing_seal':
        model['seals'].pop()
    else:
        model['seals'][0]['available_from'] = '2024-01-01 00:00:00'
    path = tmp_path/'models.json'
    path.write_text(json.dumps(model), encoding='utf-8')
    with pytest.raises(ValueError):
        builder.validate_parameters(path, builder.sha(path), 'l2', model['features'],
                                    builder.sha(ROOT/'notebooks/candidates/M031/factor.ipynb'))


def test_generated_entry_is_self_contained_and_shares_full_feature_query(builder, tmp_path, monkeypatch):
    model = parameter_fixture(builder)
    path = tmp_path/'models.json'
    path.write_text(json.dumps(model), encoding='utf-8')
    captured = {}
    def capture(identity, title, source, metadata):
        captured.update(identity=identity, source=source, metadata=metadata)
    monkeypatch.setattr(builder, 'write_notebook', capture)
    builder.build(path, builder.sha(path), 'l2')
    assert captured['identity'] == 'M041'
    namespace = {'__name__':'synthetic_refit_loader'}
    exec(compile(captured['source'], '<M041 synthetic>', 'exec'), namespace)
    assert callable(namespace['main']) and callable(namespace['refit_components_main'])
    assert captured['source'].count('B = base_series(P)') == 1
    source = builder.function(captured['source'], 'refit_components_main')
    assert "predict_refit_components(refit_X, refit_feature_names, refit['features'], refit_models[int(sy)])" in source
    assert "'c_v2lin', 'c_v2gb'" in source
    assert "'c_v2lin','c_v2gb'" in source
    assert captured['metadata']['child_weights'] == {'full_v3':1., 'M008':1., 'refit_v2':1.5}
    # Execute the actual inherited seal-selection loop across both year boundaries.
    start = source.index('        row_seal = np.full(')
    end = source.index('        F = ', start)
    selection = '\n'.join(line[8:] for line in source[start:end].splitlines())
    from types import SimpleNamespace
    slots = pd.to_datetime(['2024-01-31', '2024-02-01', '2025-01-31', '2025-02-01'])
    context = dict(np=np, pd=pd, row_year=slots.year, P=SimpleNamespace(slots=slots), SEALS=[2024,2025,2026])
    exec(selection, context)
    np.testing.assert_array_equal(context['row_seal'], [-1,2024,2024,2025])


def test_new_fragment_input_does_not_change_original_full_feature_matrix():
    full = np.array([[9., 1., 0.], [-9., 2., 15.]])
    before = full.copy()
    features = ['a', 'frag_l5']
    model = synthetic_model(features)
    model['trees'] = [dict(feat=[1], thr=[.5], left=[-1], right=[-2], leaf=[-2., 3.])]
    linear, tree = predict_refit_components(full, ['unused', 'a'], features, model,
                                            {'frag_l5': np.array([.1, .9])})
    np.testing.assert_allclose(linear, [1.2, 3.8])
    np.testing.assert_array_equal(tree, [-2., 3.])
    np.testing.assert_array_equal(full, before)


def test_fragment_inference_is_identical_to_the_frozen_training_factory(builder):
    spec = importlib.util.spec_from_file_location('fragment_trainer_for_parity', ROOT/'scripts/train_zr_fragment_sealed.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    inputs = [np.array([2., 4., 0., np.inf, 1e300]), np.array([5., 10., 4., 5., 1e-300]),
              np.array([8., 8., 3., 6., 1e-300]), np.array([20., 20., 10., 11., 1e300])]
    actual = fragmentation_feature(*inputs)
    np.testing.assert_array_equal(actual, module.fragmentation_feature(*inputs))
    assert actual.dtype == np.float32 and np.isnan(actual[2:4]).all()


def test_fragment_candidate_uses_original_classifiers_and_separate_74th_input(builder, tmp_path, monkeypatch):
    model = parameter_fixture(builder)
    model['features'].append('frag_l5')
    model['provenance']['feature_formula'] = 'log(dn_l5)-log(a_l5)-log(dn)+log(a); positive finite inputs'
    model['feature_validity'] = [{} for _ in range(60)]
    for record in model['seals']:
        record['linear']['frag_l5'] = [.1]*16
    path = tmp_path/'fragment.json'
    path.write_text(json.dumps(model), encoding='utf-8')
    captured = {}
    monkeypatch.setattr(builder, 'write_notebook', lambda identity, title, source, metadata:
                        captured.update(identity=identity, source=source, metadata=metadata))
    builder.build(path, builder.sha(path), 'fragment_l2')
    assert captured['identity'] == 'M043' and captured['metadata']['refit_feature_count'] == 74
    assert "X = np.empty((len(rr), len(FEATURES) + 1))" in captured['source']
    assert "refit_panel.S = normalize_refit_storage(P.S)" in captured['source']
    assert "refit_B['frag_l5'] = fragmentation_feature(" in captured['source']
    assert captured['source'].count('B = base_series(P)') == 1


def test_refit_precision_matches_training_storage_without_modifying_raw_full_tree_panel():
    spec = importlib.util.spec_from_file_location('audit_precision_parity', ROOT/'scripts/audit_tree_feature_availability.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    raw = pd.DataFrame({'obi5':[.123456789123], 'dn_l5':[.123456789123],
                         'a_l5':[.123456789123], 'c':[.123456789123], 'v':[.123456789123]})
    original = raw.copy()
    normalized = normalize_refit_storage(raw)
    pd.testing.assert_frame_equal(normalized, module.normalize_training_storage(raw))
    pd.testing.assert_frame_equal(raw, original)
    assert normalized.dn_l5.dtype == np.float32 and normalized.a_l5.dtype == np.float64


@pytest.mark.parametrize('corruption', [None, 'grade_count', 'group_policy', 'dropped_rows'])
def test_rank_candidate_binds_graded_groups_and_preserves_shared_inference(builder, tmp_path, monkeypatch, corruption):
    model = parameter_fixture(builder)
    causal = model['provenance']
    model['provenance'] = dict(causal_training=causal, algorithm_change={'objective':'rank_xendcg'},
        relevance_levels=7,minimum_group_size=30,group_key='feature origin timestamp',
        ranking_label='floor(7*(average_rank(y)-0.5)/group_size), clipped to 0..6')
    model['params'] = {'objective':'rank_xendcg'}
    for record in model['seals']:
        record['ranking_audit'] = dict(training_rows=1600,group_count=16,min_group_size=100,max_group_size=100,
            dropped_groups=0,dropped_rows=0,tied_groups=0,relevance_counts=[200,200,200,200,200,200,400],
            relevance_levels=7,minimum_group_size=30)
    if corruption == 'grade_count':
        model['seals'][0]['ranking_audit']['relevance_counts'][-1] -= 1
    elif corruption == 'group_policy':
        model['provenance']['minimum_group_size'] = 10
    elif corruption == 'dropped_rows':
        model['seals'][0]['ranking_audit']['dropped_rows'] = 1
    path = tmp_path/'rank.json'
    path.write_text(json.dumps(model),encoding='utf-8')
    captured = {}
    monkeypatch.setattr(builder,'write_notebook',lambda identity,title,source,metadata:
                        captured.update(identity=identity,source=source,metadata=metadata))
    if corruption:
        with pytest.raises(ValueError,match='Rank refit'):
            builder.build(path,builder.sha(path),'rank')
    else:
        builder.build(path,builder.sha(path),'rank')
        assert captured['identity']=='M044'
        assert captured['metadata']['algorithm']=='rank'
        assert captured['metadata']['refit_feature_count']==73
        assert captured['metadata']['child_weights']=={'full_v3':1.,'M008':1.,'refit_v2':1.5}
