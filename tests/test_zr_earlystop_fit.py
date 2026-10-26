"""Actual holdout selection, final refit export and label-boundary tests."""

import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT=Path(__file__).resolve().parents[1]


def load(name,path):
    spec=importlib.util.spec_from_file_location(name,ROOT/'scripts'/path)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module);return module


@pytest.mark.parametrize('objective',['regression','binary'])
def test_actual_mature_holdout_selection_and_final_refit_export(objective):
    pytest.importorskip('lightgbm')
    m=load('earlystop_actual_fit_test','train_zr_earlystop.py')
    causal=load('earlystop_causal_export_test','train_zr_v2_sealed_v2.py')
    random=np.random.default_rng(7)
    origins=np.repeat(pd.date_range('2023-05-01',periods=80,freq='B').values,25)
    endpoints=origins+np.timedelta64(1,'D')
    x=random.normal(size=(len(origins),6)).astype(np.float32)
    y=(x[:,0]*x[:,1]+np.sin(x[:,2])+random.normal(scale=.2,size=len(x))).astype(np.float32)
    if objective=='binary':y=(y>0).astype(np.float32)
    trees,error,audit=m.fit_head(x,y,np.arange(len(x)),dict(m.PARAMS,objective=objective,num_threads=1,min_data_in_leaf=15),
        causal,origins=origins,endpoints=endpoints,cutoff='2024-01-01')
    assert error<1e-8 and len(trees)==audit['selected_rounds'] and 1<=len(trees)<=240
    assert pd.Timestamp(audit['latest_training_endpoint'])<pd.Timestamp(audit['validation_start'])
    assert pd.Timestamp(audit['earliest_validation_origin'])>=pd.Timestamp(audit['validation_start'])
    assert np.std(causal.predict_trees(x,trees))>.01
    changed=endpoints.copy();changed[-1]=np.datetime64('2024-01-02')
    with pytest.raises(ValueError,match='mature annual'):
        m.fit_head(x,y,np.arange(len(x)),dict(m.PARAMS,objective=objective),causal,
            origins=origins,endpoints=changed,cutoff='2024-01-01')
