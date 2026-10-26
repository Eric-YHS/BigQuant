"""Actual correlation-loss training and independent section-statistic checks."""

import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from gifp_factor import neural_model as helper

ROOT=Path(__file__).resolve().parents[1]


def module():
    pytest.importorskip('torch')
    spec=importlib.util.spec_from_file_location('neural_correlation_training_test',ROOT/'scripts/train_zr_neural_ic.py')
    value=importlib.util.module_from_spec(spec);spec.loader.exec_module(value);return value


def test_loss_matches_independent_correlations_and_has_finite_gradients():
    m=module();import torch
    prediction=torch.tensor([1.,4.,2.,3.,-2.,-1.],requires_grad=True)
    target=torch.tensor([2.,3.,4.,1.,-1.,-2.])
    groups=torch.tensor([0,0,0,1,1,1])
    loss=m.correlation_loss(prediction,target,groups,2)
    expected=1-np.mean([np.corrcoef(prediction.detach().numpy()[a:b],target.numpy()[a:b])[0,1] for a,b in [(0,3),(3,6)]])
    assert abs(loss.item()-expected)<1e-6
    loss.backward();assert torch.isfinite(prediction.grad).all()


def test_actual_correlation_training_and_portable_export():
    m=module();random=np.random.default_rng(4)
    x=np.c_[random.normal(size=(1600,5)),np.repeat(np.arange(16),100)].astype(np.float32)
    y=(np.tanh(x[:,0])+x[:,2]*.4+random.normal(scale=.2,size=len(x))).astype(np.float32)
    origins=np.repeat(pd.date_range('2023-01-03 09:45',periods=16,freq='15min').values,100)
    params=dict(m.PARAMS,epochs=3)
    model=m.fit_network(x,y,np.arange(len(x)),helper,feature_count=5,params=params,origins=origins)
    assert model['epochs'][-1]['training_loss']<model['epochs'][0]['training_loss']
    assert model['export_max_absolute_difference']<1e-5
    assert np.std(helper.predict_neural(x,model,5))>.01


def test_constant_cross_section_target_is_rejected():
    m=module();import torch
    with pytest.raises(ValueError,match='nonconstant'):
        m.correlation_loss(torch.ones(4),torch.ones(4),torch.zeros(4,dtype=torch.int64),1)
