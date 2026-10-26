"""Causal keyed stacking, exact parent fallback and actual portable tree export."""

import ast
from copy import deepcopy
import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from gifp_factor.meta_stack import meta_stack_inputs,meta_stack_blend


ROOT=Path(__file__).resolve().parents[1]


def module(monkeypatch,name):
    monkeypatch.syspath_prepend(str(ROOT/'scripts'));spec=importlib.util.spec_from_file_location(name,ROOT/'scripts'/(name+'.py'))
    result=importlib.util.module_from_spec(spec);spec.loader.exec_module(result);return result


def data(days=('2024-02-01',)):
    random=np.random.default_rng(64);n=40
    base=pd.DataFrame(dict(date=pd.to_datetime(np.repeat(days,n))+pd.Timedelta(hours=10),instrument=np.tile(['S%02d'%i for i in range(n)],len(days)),factor=random.normal(size=n*len(days))))
    components=base[['date','instrument']].copy()
    for name in ['lin','gb','clf5','clf12','clf25','book']:components['c_'+name]=np.tile(np.linspace(-1,1,n),len(days))
    return base,components


def model(m):
    seals=[]
    for year,threshold in [(2024,-.3),(2025,.3),(2026,.7)]:
        seals.append(dict(seal=year,cutoff=f'{year}-01-01 00:00:00',available_from=f'{year}-02-01 00:00:00',window_start=m.DESIGN['training_start'],
            training_rows=(year-2022)*100,earliest_origin='2022-02-07 09:45:00',latest_origin=f'{year-1}-12-27 15:00:00',latest_endpoint=f'{year-1}-12-28 15:00:00',latest_risk_source=f'{year-1}-12-25 00:00:00',
            training_row_key_sha256='a'*64,trees=[dict(feat=[0],thr=[threshold],left=[-1],right=[-2],leaf=[-.2,.5])],tree_count=1,tree_export_max_absolute_difference=0.))
    return dict(plan_id='test',status='complete',features=m.FEATURES,params=m.PARAMS,design=m.DESIGN,provenance={},
        input_audit=dict(joined_rows=1000,finite_rows=1000,missing_rows=0,selected_row_key_sha256='a'*64),seals=seals)


def test_full_current_section_base_normalization_precedes_keyed_label_subset(monkeypatch):
    trainer=module(monkeypatch,'train_zr_meta_stack');base,components=data()
    inputs=meta_stack_inputs(base,components)
    expected=base.factor.to_numpy().copy()
    for _ in range(2):expected=np.clip((expected-expected.mean())/expected.std(ddof=1),-3,3)
    np.testing.assert_array_equal(inputs.base_z.to_numpy(),expected.astype(np.float32))
    assert all(inputs[k].dtype==np.float32 for k in trainer.FEATURES)
    chosen=np.array([5,1,17]);arrays=dict(origins=base.date.to_numpy()[chosen],instrument=base.instrument.to_numpy()[chosen])
    rows,x,valid=trainer.aligned_inputs(arrays,inputs.sample(frac=1,random_state=7))
    np.testing.assert_array_equal(x[:,-1],expected.astype(np.float32)[chosen]);assert valid.all() and rows.tolist()==[0,1,2]


def test_exact_origin_instrument_join_future_endpoint_and_pre_oos_exclusion(monkeypatch):
    trainer=module(monkeypatch,'train_zr_meta_stack');full=module(monkeypatch,'train_zr_full135')
    origins=np.array(['2022-01-31T10:00','2022-02-07T10:00','2023-12-29T10:00','2023-12-29T10:15'],dtype='datetime64[ns]')
    arrays=dict(origins=origins,instrument=np.array(['A','B','C','D']),endpoints=np.array(['2022-02-01T10:00','2022-02-08T10:00','2024-01-02T10:00','2023-12-30T10:15'],dtype='datetime64[ns]'),risk_dates=origins.astype('datetime64[D]')-np.timedelta64(2,'D'))
    inputs=pd.DataFrame(dict(date=origins[::-1],instrument=arrays['instrument'][::-1]))
    for i,name in enumerate(trainer.FEATURES):inputs[name]=np.arange(4,dtype=np.float32)+i
    rows,x,valid=trainer.aligned_inputs(arrays,inputs)
    assert rows.tolist()==[1,2,3] and x[:,0].tolist()==[2.,1.,0.]
    selected,_=trainer.mature_meta_mask(arrays,rows,valid,2024,full)
    np.testing.assert_array_equal(selected,[True,False,True])
    with pytest.raises(ValueError,match='unique'):trainer.aligned_inputs(arrays,pd.concat([inputs,inputs.iloc[:1]]))


def test_activation_carries_prior_model_through_january_and_fallback_is_exact(monkeypatch):
    trainer=module(monkeypatch,'train_zr_meta_stack');learned=model(trainer)
    days=['2023-12-29','2024-01-31','2024-02-01','2025-01-31','2025-02-03','2026-02-03']
    base,components=data(days);fallback=base.assign(factor=np.cos(np.arange(len(base))/3))
    actual=meta_stack_blend(base,components,fallback,learned)
    np.testing.assert_array_equal(actual.factor[:80],fallback.factor[:80])
    np.testing.assert_array_equal(actual.factor[80:120],actual.factor[120:160])
    assert not np.array_equal(actual.factor[120:160],actual.factor[160:200])
    components.loc[85,'c_gb']=np.nan
    missing=meta_stack_blend(base,components,fallback,learned)
    assert missing.factor.iloc[85]==fallback.factor.iloc[85]
    for record in learned['seals']:record['trees']=[dict(feat=[],thr=[],left=[],right=[],leaf=[.1])]
    pd.testing.assert_frame_equal(meta_stack_blend(base,components,fallback,learned),fallback)


def test_actual_lightgbm_export_matches_actual_helper_evaluator(monkeypatch):
    pytest.importorskip('lightgbm');trainer=module(monkeypatch,'train_zr_meta_stack');causal=module(monkeypatch,'train_zr_v2_sealed_v2')
    random=np.random.default_rng(7);x=random.normal(size=(2400,7)).astype(np.float32);y=(x[:,0]*x[:,1]+np.sin(x[:,2])).astype(np.float32)
    trees,error=trainer.fit_head(x,y,causal,dict(trainer.PARAMS,min_data_in_leaf=20,num_threads=1));assert len(trees)==120 and error<=1e-8
    base,components=data();features=meta_stack_inputs(base,components);learned=model(trainer)
    learned['seals'][0]['trees']=trees
    actual=meta_stack_blend(base,components,base.copy(),learned)
    prediction=causal.predict_trees(features[trainer.FEATURES].to_numpy(dtype=np.float32),trees)
    for _ in range(2):prediction=np.clip((prediction-prediction.mean())/prediction.std(ddof=1),-3,3)
    np.testing.assert_allclose(actual.factor,prediction,atol=1e-12)


def test_importer_maturity_and_architecture_gates(monkeypatch):
    importer=module(monkeypatch,'import_zr_meta_stack');trainer=module(monkeypatch,'train_zr_meta_stack');learned=model(trainer)
    assert len(importer.validate_model(learned))==3
    for key,value in [('latest_endpoint','2024-01-01'),('available_from','2023-01-01'),('tree_export_max_absolute_difference',1e-6)]:
        changed=deepcopy(learned);changed['seals'][0][key]=value
        with pytest.raises(ValueError):importer.validate_model(changed)
    changed=deepcopy(learned);changed['seals'][0]['trees'][0]['feat']=[7]
    with pytest.raises(ValueError,match='invalid feature'):importer.validate_model(changed)


def test_complete_parent_helper_model_and_main_source_proof(monkeypatch):
    builder=module(monkeypatch,'build_meta_stack_candidate');trainer=module(monkeypatch,'train_zr_meta_stack')
    from build_zr_full135 import notebook_code
    parent,_=notebook_code(ROOT/'notebooks/candidates/M055/factor.ipynb');helper=(ROOT/'src/gifp_factor/meta_stack.py').read_text(encoding='utf-8')
    learned=model(trainer);candidate=builder.candidate_source(parent,learned,helper)
    assert builder.source_proof(parent,candidate,learned,helper)['complete_parent_source_equal']
    assert candidate.startswith(parent)
    namespace={};exec(compile(candidate,'complete-meta-entry','exec'),namespace)
    base,components=data();calls=[]
    def provider(frame,name):
        def get(mapping,first,last):calls.append((name,first,last));return frame.loc[frame.date.between(first,last)].copy()
        return get
    namespace['_base_main']=provider(base,'base');namespace['tree_components_main']=provider(components,'components')
    expected=meta_stack_blend(base,components,namespace['blend_components'](base,components,namespace['BLEND_SPEC']),learned)
    pd.testing.assert_frame_equal(namespace['main']({'bar1m':'synthetic'},'2024-02-01 10:00','2024-02-01'),expected)
    assert len(calls)==2 and all(call[1]==pd.Timestamp('2024-02-01') for call in calls)
    with pytest.raises(ValueError):builder.source_proof(parent,candidate+'\n#changed',learned,helper)
