import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]


def load(name,path):
    spec = importlib.util.spec_from_file_location(name,path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


RANK = load('rank_sealed_test',ROOT/'scripts/train_zr_rank_sealed.py')
TRAIN = load('rank_baseline_test',ROOT/'scripts/train_zr_v2_sealed_v2.py')


def test_group_sizes_and_equal_frequency_levels_use_contiguous_origins():
    origins = pd.to_datetime(['2023-12-27 10:00']*35+['2023-12-27 10:15']*42)
    targets = np.r_[np.arange(35),np.arange(42)]
    indices,labels,groups,audit = RANK.grouped_relevance(origins,targets,np.ones(len(targets),bool))
    np.testing.assert_array_equal(indices,np.arange(77))
    np.testing.assert_array_equal(groups,[35,42])
    np.testing.assert_array_equal(np.bincount(labels,minlength=7),[11]*7)
    assert audit['dropped_groups']==0
    assert groups.sum()==len(labels)


def test_average_ties_are_deterministic_and_remain_tied():
    origins = pd.to_datetime(['2023-12-27 10:00']*35)
    targets = np.r_[np.zeros(20),np.ones(15)]
    _,first,_,audit = RANK.grouped_relevance(origins,targets,np.ones(35,bool))
    assert np.unique(first[:20]).size==1
    assert np.unique(first[20:]).size==1
    assert first[0] < first[-1]
    permutation = np.random.default_rng(4).permutation(35)
    _,second,_,_ = RANK.grouped_relevance(origins,targets[permutation],np.ones(35,bool))
    np.testing.assert_array_equal(second,first[permutation])
    _,constant,_,_ = RANK.grouped_relevance(origins,np.ones(35),np.ones(35,bool))
    np.testing.assert_array_equal(constant,np.full(35,3))
    assert audit['tied_groups']==1


def test_incomplete_180_or_30_name_groups_kept_smaller_groups_audited():
    origins = pd.to_datetime(['2023-12-27 10:00']*180+['2023-12-27 10:15']*30+['2023-12-27 10:30']*29)
    indices,labels,groups,audit = RANK.grouped_relevance(origins,np.arange(239),np.ones(239,bool))
    np.testing.assert_array_equal(groups,[180,30])
    assert len(indices)==210
    assert audit['dropped_rows']==29 and audit['dropped_groups']==1
    assert labels.min()==0 and labels.max()==6


def test_mature_prefix_labels_ignore_all_future_values_and_year_end_endpoints():
    origins = pd.to_datetime(['2023-12-27 10:00']*35+['2023-12-29 10:00']*35+['2024-01-02 10:00']*35)
    endpoints = pd.to_datetime(['2023-12-28 10:00']*35+['2024-01-02 10:00']*35+['2024-01-03 10:00']*35)
    mask = TRAIN.prefix_mask(origins,endpoints,'2024-01-01')
    targets = np.arange(105,dtype=float)
    before = RANK.grouped_relevance(origins,targets,mask)
    targets[~mask] = np.nan
    after = RANK.grouped_relevance(origins,targets,mask)
    for a,b in zip(before[:3],after[:3]):
        np.testing.assert_array_equal(a,b)
    np.testing.assert_array_equal(before[2],[35])


def test_discontiguous_origin_groups_rejected_and_no_all_sample_ranking():
    origins = pd.to_datetime(['2023-12-27 10:00']*30+['2023-12-27 10:15']*30+['2023-12-27 10:00']*30)
    with pytest.raises(ValueError,match='contiguous'):
        RANK.grouped_relevance(origins,np.arange(90),np.ones(90,bool))


def test_real_lightgbm_rank_group_training_and_exported_raw_predictions():
    lgb = pytest.importorskip('lightgbm')
    rng = np.random.default_rng(71)
    x = rng.normal(size=(140,4)).astype(np.float32)
    origins = pd.to_datetime(['2023-12-27 10:00']*35+['2023-12-27 10:15']*35+
                             ['2023-12-28 10:00']*35+['2023-12-28 10:15']*35)
    indices,labels,groups,_ = RANK.grouped_relevance(origins,x[:,0]-x[:,1],np.ones(140,bool))
    dataset = lgb.Dataset(x[indices],labels,group=groups)
    model = lgb.train(dict(TRAIN.PARAMS,**RANK.ALGORITHM,num_threads=1,min_data_in_leaf=5),
                      dataset,num_boost_round=4)
    trees = [TRAIN.flatten(t['tree_structure']) for t in model.dump_model()['tree_info']]
    np.testing.assert_allclose(TRAIN.predict_trees(x,trees),model.predict(x,raw_score=True),atol=1e-10)
    assert np.std(model.predict(x,raw_score=True))>0
    assert RANK.ALGORITHM=={'objective':'rank_xendcg'}
