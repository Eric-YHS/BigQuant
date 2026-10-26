"""Independent runtime and causal-isolation audit for seven-input meta stacking."""

from copy import deepcopy
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
sys.path.insert(0,str(ROOT/'scripts'))
from gifp_factor.meta_stack import meta_stack_inputs,meta_stack_blend
import train_zr_meta_stack as training
import train_zr_v2_sealed_v2 as causal


def frames():
    rng=np.random.default_rng(731)
    days=pd.to_datetime(['2024-01-31 10:00','2024-02-01 10:00','2024-02-02 10:00',
        '2025-01-31 10:00','2025-02-03 10:00','2026-02-02 10:00'])
    base=pd.DataFrame(dict(date=np.repeat(days,40),instrument=np.tile([f'synthetic_{n:02d}' for n in range(40)],len(days)),factor=rng.normal(size=240)))
    components=base[['date','instrument']].copy()
    for name in training.FEATURES[:-1]:components[name]=rng.normal(size=len(base))
    fallback=base.assign(factor=np.linspace(-1.25,1.75,len(base)))
    return base,components,fallback


def model(trees):
    return dict(features=training.FEATURES,seals=[dict(seal=y,available_from=f'{y}-02-01 00:00:00',trees=deepcopy(trees)) for y in [2024,2025,2026]])


def test_actual_portable_meta_helper_matches_lightgbm_raw_predictions():
    lgb=pytest.importorskip('lightgbm')
    base,components,fallback=frames();inputs=meta_stack_inputs(base,components)
    x=inputs[training.FEATURES].to_numpy(dtype=np.float32)
    y=(.6*x[:,0]-.4*x[:,1]*x[:,2]+.25*x[:,-1]).astype(np.float32)
    fitted=lgb.train(dict(training.PARAMS,num_threads=1,min_data_in_leaf=5,num_leaves=7),
        lgb.Dataset(x,y),num_boost_round=12)
    trees=[causal.flatten(t['tree_structure']) for t in fitted.dump_model()['tree_info']]
    actual=meta_stack_blend(base,components,fallback,model(trees))
    raw=fitted.predict(x,raw_score=True)
    expected=fallback.sort_values(['date','instrument']).reset_index(drop=True)
    for date in inputs.date.unique():
        keep=inputs.date.eq(date).to_numpy()
        if date<pd.Timestamp('2024-02-01'):continue
        values=raw[keep].copy()
        for _ in range(2):values=np.clip((values-values.mean())/values.std(ddof=1),-3,3)
        expected.loc[keep,'factor']=values
    pd.testing.assert_frame_equal(actual[['date','instrument']],expected[['date','instrument']])
    np.testing.assert_allclose(actual.factor,expected.factor,atol=1e-12,rtol=0)


def test_meta_preserves_fallback_and_past_output_under_future_perturbations():
    base,components,fallback=frames()
    trees=[dict(feat=[0],thr=[0.],left=[-1],right=[-2],leaf=[-.3,.7])]
    baseline=meta_stack_blend(base,components,fallback,model(trees))
    prior=base.date.lt(pd.Timestamp('2024-02-01'))
    np.testing.assert_array_equal(baseline.factor[prior],fallback.factor[prior])
    changed=components.copy();changed.loc[changed.date.ge('2025-02-01'),training.FEATURES[:-1]]*=100
    future_model=model(trees)
    for record in future_model['seals'][1:]:record['trees'][0]['leaf']=[4.,-9.]
    perturbed=meta_stack_blend(base,changed,fallback,future_model)
    past=base.date.lt(pd.Timestamp('2025-02-01'))
    np.testing.assert_array_equal(baseline.factor[past],perturbed.factor[past])
    missing=components.drop(index=40)
    result=meta_stack_blend(base,missing,fallback,model(trees))
    assert result.loc[40,'factor']==fallback.loc[40,'factor']
    constant=meta_stack_blend(base,components,fallback,model([dict(feat=[],thr=[],left=[],right=[],leaf=[.3])]))
    np.testing.assert_array_equal(constant.factor,fallback.factor)


def test_label_row_alignment_keeps_full_pit_normalizer_before_subset_join():
    base,components,_=frames();inputs=meta_stack_inputs(base,components)
    selected=np.array([41,43,46,83,87])
    arrays=dict(origins=base.date.to_numpy()[selected],instrument=base.instrument.to_numpy()[selected])
    rows,x,valid=training.aligned_inputs(arrays,inputs)
    assert rows.tolist()==list(range(len(selected))) and valid.all()
    expected=inputs[training.FEATURES].to_numpy(dtype=np.float32)[selected]
    np.testing.assert_array_equal(x,expected)
    incomplete=meta_stack_inputs(base.iloc[selected].copy(),components)
    assert not np.array_equal(incomplete.base_z.to_numpy(),inputs.base_z.to_numpy()[selected])
