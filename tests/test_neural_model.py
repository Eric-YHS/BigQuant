"""Actual CPU training, export equivalence, causal batches and invalid inputs."""

from copy import deepcopy
import importlib.util
from pathlib import Path
import numpy as np
import pytest

from gifp_factor import neural_model as helper

ROOT = Path(__file__).resolve().parents[1]


def trainer_module():
    pytest.importorskip('torch')
    spec=importlib.util.spec_from_file_location('neural_trainer_test', ROOT/'scripts/train_zr_neural.py')
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    return module


def test_actual_neural_training_export_and_request_slices():
    module=trainer_module()
    generator=np.random.default_rng(13)
    x=np.c_[generator.normal(size=(1200, 5)), np.arange(1200)%16].astype(np.float32)
    y=(np.tanh(x[:, 0]*x[:, 1])+x[:, 2]*.3).astype(np.float32)
    settings=dict(module.PARAMS, epochs=3, batch_size=128)
    model=module.fit_network(x, y, np.arange(1000), helper, feature_count=5, params=settings)
    assert model['export_max_absolute_difference'] < 1e-5
    assert model['epochs'][-1]['training_mse'] < model['epochs'][0]['training_mse']
    prediction=helper.predict_neural(x, model, 5)
    np.testing.assert_allclose(prediction[1100:], helper.predict_neural(x[1100:], model, 5, batch_size=23), rtol=0, atol=1e-12)
    changed=x.copy();changed[1000:, :5] += 300
    np.testing.assert_allclose(prediction[:1000], helper.predict_neural(changed, model, 5)[:1000], rtol=0, atol=1e-12)
    assert np.std(prediction)>0.01
    corrupted=deepcopy(model);corrupted['weights']['w1'][0].pop()
    with pytest.raises((ValueError, TypeError)):
        helper.predict_neural(x, corrupted, 5)


@pytest.mark.parametrize('slot', [-1, 16, .5, np.nan, np.inf])
def test_invalid_slot_and_nonfinite_values_rejected(slot):
    with pytest.raises(ValueError):helper.neural_inputs(np.array([[1., 2., slot]]), 2)


def test_neural_inputs_preserve_features_and_slot_identity():
    result=helper.neural_inputs(np.array([[2., -3., 4.]]), 2)
    np.testing.assert_array_equal(result[0, :2], [2., -3.])
    assert result[0, 2+4]==1 and result[0, 2:].sum()==1
