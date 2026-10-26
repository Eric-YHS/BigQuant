"""Portable inference for a small dated tabular neural return model."""

import numpy as np


def neural_inputs(values, feature_count):
    values = np.asarray(values, dtype=np.float32)
    if values.ndim != 2 or values.shape[1] != feature_count + 1:
        raise ValueError('Expected ordered features followed by the sampling slot')
    if not np.isfinite(values).all():
        raise ValueError('Neural model inputs must be finite')
    slots = values[:, -1]
    if ((slots < 0) | (slots >= 16) | (slots != np.floor(slots))).any():
        raise ValueError('Sampling slot must be an integer from 0 to 15')
    return np.concatenate((values[:, :feature_count], np.eye(16, dtype=np.float32)[slots.astype(int)]), axis=1)


def validate_neural_weights(model, feature_count):
    expected_architecture = dict(features=feature_count, slots=16, hidden=[64, 32], activation='tanh')
    if model.get('architecture') != expected_architecture:
        raise ValueError('Unexpected neural architecture')
    expected = dict(w1=(feature_count+16, 64), b1=(64,), w2=(64, 32), b2=(32,), w3=(32, 1), b3=(1,))
    if set(model.get('weights', {})) != set(expected):
        raise ValueError('Incomplete neural layer export')
    weights = {name: np.asarray(model['weights'][name], dtype=np.float32) for name in expected}
    if any(weights[name].shape != shape or not np.isfinite(weights[name]).all() for name, shape in expected.items()):
        raise ValueError('Invalid neural layer dimensions or values')
    return weights


def predict_neural(values, model, feature_count, batch_size=32768):
    if not isinstance(batch_size, int) or isinstance(batch_size, bool) or batch_size <= 0:
        raise ValueError('Batch size must be a positive integer')
    weights = validate_neural_weights(model, feature_count)
    values = np.asarray(values, dtype=np.float32)
    if values.ndim != 2 or values.shape[1] != feature_count+1:
        raise ValueError('Expected the registered feature matrix')
    weights = {name: value.astype(np.float64) for name, value in weights.items()}
    result = np.empty(len(values), dtype=np.float64)
    for first in range(0, len(values), batch_size):
        part = neural_inputs(values[first:first+batch_size], feature_count).astype(np.float64)
        hidden1 = np.tanh(part @ weights['w1'] + weights['b1'])
        hidden2 = np.tanh(hidden1 @ weights['w2'] + weights['b2'])
        result[first:first+len(part)] = (hidden2 @ weights['w3'] + weights['b3']).ravel()
    if not np.isfinite(result).all():
        raise ValueError('Neural prediction contains invalid values')
    return result
