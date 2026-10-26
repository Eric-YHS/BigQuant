"""Actual complete model-head export and precise mature-window boundaries."""

import importlib.util
from pathlib import Path
import numpy as np
import pytest

ROOT=Path(__file__).resolve().parents[1]
def load(name,path):
    spec=importlib.util.spec_from_file_location(name,ROOT/'scripts'/path)
    value=importlib.util.module_from_spec(spec);spec.loader.exec_module(value);return value


def test_window_requires_mature_endpoints_and_precise_trailing_start():
    module=load('full135_training_test','train_zr_full135.py')
    origins=np.array(['2021-12-31T10:00','2022-01-04T10:00','2023-12-29T10:00','2023-12-29T10:15'],dtype='datetime64[ns]')
    endpoints=np.array(['2022-01-04T10:00','2022-01-05T10:00','2024-01-02T10:00','2023-12-30T10:15'],dtype='datetime64[ns]')
    risk=origins.astype('datetime64[D]')-np.timedelta64(2,'D')
    mask,_,_=module.mature_window(origins,endpoints,risk,2024,'24months')
    np.testing.assert_array_equal(mask,[False,True,False,True])
    mask,_,_=module.mature_window(origins,endpoints,risk,2024,'all_history')
    np.testing.assert_array_equal(mask,[True,True,False,True])
    with pytest.raises(ValueError,match='noncausal'):
        module.mature_window(origins,endpoints,origins,2024,'all_history')


@pytest.mark.parametrize('objective',['regression','binary'])
def test_actual_lightgbm_head_raw_export(objective):
    pytest.importorskip('lightgbm')
    module=load('full135_fit_test','train_zr_full135.py')
    causal=load('full135_causal_fit_test','train_zr_v2_sealed_v2.py')
    generator=np.random.default_rng(4)
    x=generator.normal(size=(1800,6)).astype(np.float32)
    y=(x[:,0]*x[:,1]+np.sin(x[:,2])).astype(np.float32)
    if objective=='binary':y=(y>0).astype(np.float32)
    trees,difference=module.fit_head(x,y,np.arange(1600),dict(module.PARAMS,objective=objective,
        num_threads=1,min_data_in_leaf=15),causal)
    assert len(trees)==120 and difference<1e-8
    assert sum(bool(tree['feat']) for tree in trees)>100
    result=causal.predict_trees(x,trees)
    assert np.std(result)>.01
