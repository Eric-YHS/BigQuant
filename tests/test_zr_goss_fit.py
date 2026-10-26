"""Actual GOSS regression/classification fits preserve portable raw inference."""

import importlib.util
from pathlib import Path

import numpy as np
import pytest

ROOT=Path(__file__).resolve().parents[1]


def load(name,path):
    spec=importlib.util.spec_from_file_location(name,ROOT/'scripts'/path)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module);return module


@pytest.mark.parametrize('objective',['regression','binary'])
def test_actual_goss_fits_nontrivial_trees_and_reproduces_raw_scores(objective):
    pytest.importorskip('lightgbm')
    trainer=load('goss_actual_fit_test','train_zr_goss.py')
    causal=load('goss_actual_causal_export_test','train_zr_v2_sealed_v2.py')
    random=np.random.default_rng(9)
    x=random.normal(size=(2200,6)).astype(np.float32)
    y=(x[:,0]*x[:,1]+np.sin(x[:,2])).astype(np.float32)
    if objective=='binary':y=(y>0).astype(np.float32)
    params=dict(trainer.PARAMS,objective=objective,num_threads=1,min_data_in_leaf=15)
    assert params['data_sample_strategy']=='goss' and params['bagging_fraction']==1 and params['bagging_freq']==0
    trees,error=trainer.fit_head(x,y,np.arange(2000),params,causal)
    assert len(trees)==120 and error<1e-8
    assert sum(bool(tree['feat']) for tree in trees)>100
    assert np.std(causal.predict_trees(x,trees))>.01
