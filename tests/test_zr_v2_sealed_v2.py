"""Regression coverage for the clipped-target correction; no market data."""

import ast
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def load(name,path):
    spec = importlib.util.spec_from_file_location(name,path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


TRAIN = load('corrected_v2_target',ROOT/'scripts/train_zr_v2_sealed_v2.py')
OLD = load('old_v2_target',ROOT/'scripts/train_zr_v2_sealed.py')
RLIB = load('original_residual_target',ROOT/'experiments/zr_v2_v3_ens/code/rlib.py')


def original_normalized_target(returns):
    target = np.clip(RLIB.Panel.zscore(returns),-3.,3.).astype(np.float32)
    node = ast.parse((ROOT/'experiments/zr_v2_v3_ens/code/rlib.py').read_text(encoding='utf-8'))
    panel = next(n for n in node.body if isinstance(n,ast.ClassDef) and n.name=='Panel')
    residual = next(n for n in panel.body if isinstance(n,ast.FunctionDef) and n.name=='resid_many')
    # Execute the original actual standardization loop, not a mirrored formula.
    outer = next(n for n in residual.body if isinstance(n,ast.For))
    loop = next(n for n in outer.body if isinstance(n,ast.For))
    value = target[None].astype(np.float64)
    scope = dict(np=np,Z=value,ok=np.isfinite(value),clip=3.)
    exec(compile(ast.Module(body=[loop],type_ignores=[]),'original target normalization','exec'),scope)
    return scope['Z'][0].astype(np.float32)


def test_target_matches_actual_original_loop_with_extremes_and_missing_values():
    rng = np.random.default_rng(13)
    returns = rng.normal(size=(16,100))
    returns[:,99] = 1e8
    returns[1:5,0] = np.nan
    actual = TRAIN.standardized_target(returns)
    expected = original_normalized_target(returns)
    np.testing.assert_array_equal(actual,expected)
    assert actual.dtype==np.float32
    assert np.nanmax(actual) <= 3.
    assert np.nanmin(actual) >= -3.
    assert np.isnan(actual[1:5,0]).all()


def test_regression_catches_original_new_trainer_unclipped_outlier():
    returns = np.r_[np.linspace(-.01,.01,99),1e8]
    previous = OLD.zscore(np.clip(OLD.zscore(returns),-3.,3.))
    assert previous.max() > 9.
    assert TRAIN.standardized_target(returns).max() == 3.


def test_residual_projection_uses_corrected_target_without_changing_risk_policy():
    rng = np.random.default_rng(5)
    n = 100
    returns = rng.normal(size=n)
    returns[-1] = 1e8
    risk = pd.DataFrame({'instrument':[str(i) for i in range(n)],
        'origin_day':pd.Timestamp('2023-12-29'),'risk_source_date':pd.Timestamp('2023-12-27'),
        'industry_level1_code':'I',**{name:rng.normal(size=n) for name in TRAIN.STYLES}})
    target = TRAIN.standardized_target(returns).astype(float)
    controls = np.column_stack([risk[TRAIN.STYLES].to_numpy(dtype=float),np.ones(n)])
    weights = np.linalg.solve(controls.T@controls+1e-6*np.eye(controls.shape[1]),controls.T@target)
    expected = (target-controls@weights).astype(np.float32)
    actual = TRAIN.residual_targets(returns,risk.instrument.to_numpy(),risk,'2023-12-29 10:00')
    np.testing.assert_array_equal(actual,expected)
    assert np.max(np.abs(actual-OLD.residual_targets(returns,risk.instrument.to_numpy(),risk,'2023-12-29 10:00'))) > 1.


def test_other_training_functions_parameters_and_dimensions_are_unchanged():
    old = ast.parse((ROOT/'scripts/train_zr_v2_sealed.py').read_text(encoding='utf-8'))
    new = ast.parse((ROOT/'scripts/train_zr_v2_sealed_v2.py').read_text(encoding='utf-8'))
    old_functions = {n.name:ast.dump(n) for n in old.body if isinstance(n,ast.FunctionDef)}
    new_functions = {n.name:ast.dump(n) for n in new.body if isinstance(n,ast.FunctionDef)}
    for name,value in old_functions.items():
        if name not in ['run','residual_targets']:
            assert new_functions[name] == value
    assert TRAIN.PARAMS == OLD.PARAMS
    assert TRAIN.SEALS == OLD.SEALS
    source = (ROOT/'scripts/train_zr_v2_sealed_v2.py').read_text(encoding='utf-8')
    assert 'x[:, 73] = rr % 16' in source
    assert "pooled_linear(x, arrays['y'], x[:, 73], mask, 73)" in source
    assert "shape=(total, 74)" in source
    assert 'target = standardized_target(returns)' in source
