"""Training and inference use the same causal cross-sectional queue transform."""

import numpy as np
import pandas as pd
import pytest

from gifp_factor.queue_model_features import FEATURES,standardize_queue_inputs


def test_two_pass_transform_matches_independent_numpy_and_request_suffix():
    random=np.random.default_rng(5)
    frame=pd.DataFrame(dict(date=np.repeat(pd.date_range('2024-01-02 09:45',periods=4,freq='15min'),35),
        instrument_id=np.tile(np.arange(35),4)))
    for key in FEATURES:frame[key]=random.normal(size=len(frame))
    frame.loc[3,FEATURES]=np.nan;frame.loc[10,FEATURES]=100
    actual=standardize_queue_inputs(frame.sample(frac=1,random_state=3))
    for _,part in frame.groupby('date'):
        x=part[FEATURES].to_numpy()
        for step in range(2):
            x=(x-np.nanmean(x,axis=0))/np.nanstd(x,axis=0)
            if step==0:x=np.clip(x,-3,3)
        np.testing.assert_allclose(actual.loc[actual.date.eq(part.date.iloc[0]),FEATURES],
            np.nan_to_num(x).astype(np.float32),rtol=0,atol=1e-6)
    suffix=frame.loc[frame.date.ge('2024-01-02 10:15')]
    pd.testing.assert_frame_equal(actual.loc[actual.date.ge('2024-01-02 10:15')].reset_index(drop=True),
        standardize_queue_inputs(suffix))


def test_constant_missing_and_duplicate_input_handling():
    frame=pd.DataFrame(dict(date=pd.to_datetime(['2024-01-02 09:45']*3),instrument_id=[1,2,3]))
    for key in FEATURES:frame[key]=[1.,1.,np.nan]
    assert standardize_queue_inputs(frame)[FEATURES].eq(0).all().all()
    with pytest.raises(ValueError,match='unique'):
        standardize_queue_inputs(pd.concat([frame,frame.iloc[:1]]))
