"""Exercise maturity boundaries and market-only labels for the new v2 refit."""

import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest


ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location('zr_v2_sealed_tested', ROOT/'scripts/train_zr_v2_sealed.py')
TRAIN = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(TRAIN)


def test_year_end_label_that_matures_in_january_is_excluded_from_year_seal():
    origin = pd.to_datetime(['2023-12-28 10:00', '2023-12-29 10:00', '2024-01-02 10:00'])
    endpoint = pd.to_datetime(['2023-12-29 10:00', '2024-01-02 10:00', '2024-01-03 10:00'])
    np.testing.assert_array_equal(TRAIN.prefix_mask(origin, endpoint, '2024-01-01'), [True, False, False])


def test_endpoint_cutoff_is_strict_and_invalid_or_reversed_labels_cannot_train():
    origin = pd.to_datetime(['2023-12-29', '2023-12-29', '2023-12-29', '2023-12-29'])
    endpoint = pd.to_datetime(['2024-01-01', '2023-12-29', '2023-12-28', None])
    assert not TRAIN.prefix_mask(origin, endpoint, '2024-01-01').any()


def market_slots():
    times = ['09:45', '10:00', '10:15', '10:30', '10:45', '11:00', '11:15', '11:30',
             '13:15', '13:30', '13:45', '14:00', '14:15', '14:30', '14:45', '15:00']
    return pd.to_datetime([f'{day} {time}' for day in ['2023-12-29', '2024-01-02', '2024-01-03'] for time in times])


def test_adjusted_next_day_label_crosses_holiday_and_preserves_exact_slot_alignment():
    slots = market_slots()
    prices = pd.DataFrame({'slot': slots, 'instrument': 'A',
        'close': np.repeat([100., 51., 52.], 16), 'adjust_factor': np.repeat([1., 2., 2.], 16)})
    labels, endpoints = TRAIN.adjusted_next_slot_labels(prices, slots, ['A'])
    np.testing.assert_allclose(labels[:16, 0], .02)
    np.testing.assert_allclose(labels[16:32, 0], 104/102-1.)
    assert pd.Timestamp(endpoints[7]) == pd.Timestamp('2024-01-02 11:30')
    assert np.isnan(labels[32:]).all()
    # A missing endpoint remains missing rather than finding a later price.
    missing, _ = TRAIN.adjusted_next_slot_labels(prices.drop(index=23), slots, ['A'])
    assert np.isnan(missing[7, 0])
    assert np.isfinite(missing[6, 0])


def test_later_market_prices_cannot_change_already_matured_labels():
    slots = market_slots()
    prices = pd.DataFrame({'slot': slots, 'instrument': 'A', 'close': np.arange(100., 148.), 'adjust_factor': 1.})
    before, endpoints = TRAIN.adjusted_next_slot_labels(prices, slots, ['A'])
    prices.loc[prices.slot >= '2024-01-03', 'close'] *= 50
    after, _ = TRAIN.adjusted_next_slot_labels(prices, slots, ['A'])
    np.testing.assert_array_equal(before[:16], after[:16])
    assert TRAIN.prefix_mask(slots, endpoints, '2024-01-03').sum() == 16


def test_two_market_day_risk_lag_and_future_risk_rejection():
    days = pd.to_datetime(['2023-12-28', '2023-12-29', '2024-01-02', '2024-01-03'])
    exposures = pd.DataFrame({'date': days, 'instrument': 'A', 'industry_level1_code': 'I',
                             **{name: 1. for name in TRAIN.STYLES}})
    lagged = TRAIN.lag_exposures(exposures, days)
    assert lagged.iloc[0].risk_source_date == pd.Timestamp('2023-12-28')
    assert lagged.iloc[0].origin_day == pd.Timestamp('2024-01-02')
    same_day = lagged.iloc[:1].copy()
    same_day['risk_source_date'] = same_day.origin_day
    with pytest.raises(ValueError, match='before the feature origin'):
        TRAIN.residual_targets(np.array([.01]), ['A'], same_day, '2024-01-02 10:00')


def test_future_training_rows_cannot_change_a_prefix_linear_model():
    rng = np.random.default_rng(143)
    x = rng.normal(size=(16*35*2, 3)).astype(np.float32)
    slots = np.tile(np.repeat(np.arange(16), 35), 2)
    origins = pd.to_datetime(['2023-12-27 10:00']*(16*35)+['2024-01-02 10:00']*(16*35))
    endpoints = pd.to_datetime(['2023-12-28 10:00']*(16*35)+['2024-01-03 10:00']*(16*35))
    mask = TRAIN.prefix_mask(origins, endpoints, '2024-01-01')
    y = x[:, 0]*.5-x[:, 1]*.2
    before, counts = TRAIN.pooled_linear(x, y, slots, mask, 3)
    x[~mask] *= 1000
    y[~mask] *= -10000
    after, _ = TRAIN.pooled_linear(x, y, slots, mask, 3)
    np.testing.assert_array_equal(before, after)
    assert counts == [35]*16


def test_feature_schema_is_the_original_frozen_73_names():
    names = TRAIN.fixed_feature_names(ROOT/'team_factors/zr_v2_linear_gbdt/factor.ipynb')
    assert len(names) == 73 and 'dev_l5' in names and 'ret_l1' in names


def test_tree_export_reproduces_single_leaf_and_numeric_routes():
    trees = [TRAIN.flatten({'leaf_value': .1}), TRAIN.flatten({'split_feature': 0, 'threshold': 1.,
        'decision_type': '<=', 'left_child': {'leaf_value': -.4}, 'right_child': {'leaf_value': .3}})]
    np.testing.assert_allclose(TRAIN.predict_trees(np.array([[0.], [1.], [2.]]), trees), [-.3, -.3, .4])


def test_real_lightgbm_export_preserves_boundary_routes_and_predictions():
    lgb = pytest.importorskip('lightgbm')
    rng = np.random.default_rng(91)
    x = rng.normal(size=(160, 3)).astype(np.float32)
    y = np.where(x[:, 0] < 0, x[:, 1]**2, -x[:, 2])
    model = lgb.train(dict(objective='regression', num_threads=1, verbose=-1,
                          num_leaves=5, min_data_in_leaf=5, seed=7), lgb.Dataset(x, y), num_boost_round=4)
    trees = [TRAIN.flatten(tree['tree_structure']) for tree in model.dump_model()['tree_info']]
    # Include exact exported thresholds to exercise the <= routing convention.
    boundary = x[:4].astype(np.float64)
    boundary[0, trees[0]['feat'][0]] = trees[0]['thr'][0]
    points = np.vstack([x, boundary])
    np.testing.assert_allclose(TRAIN.predict_trees(points, trees), model.predict(points, raw_score=True), atol=1e-10)
