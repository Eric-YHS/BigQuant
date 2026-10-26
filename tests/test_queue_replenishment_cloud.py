"""Vectorized feature calculation matches an independent event reference."""

import numpy as np
import pandas as pd
import pytest

from gifp_factor import queue_replenishment as reference
from gifp_factor import queue_replenishment_cloud as vectorized


@pytest.mark.parametrize('seed',[3,19,42])
def test_realistic_quote_changes_invalid_depth_gaps_and_session_boundaries(seed):
    random=np.random.default_rng(seed)
    dates=pd.date_range('2024-01-02 09:29',periods=335,freq='min')
    frames=[]
    for identity in [7,23,41]:
        bid=10+np.cumsum(random.choice([0.,0.,0.,0.,.01,-.01],len(dates)))
        frame=pd.DataFrame(dict(date=dates,instrument_id=identity,bid_price1=bid,ask_price1=bid+.01,
            bid_volume1=random.integers(0,300,len(dates)).astype(float),
            ask_volume1=random.integers(0,300,len(dates)).astype(float)))
        frame.loc[31,'bid_volume1']=np.nan;frame.loc[63,'ask_price1']=np.inf
        frame.loc[78,'bid_price1']=0;frame.loc[81,'bid_volume1']=-1
        frame.loc[120:122,['bid_volume1','ask_volume1']]=0
        frames.append(frame.drop(index=[35,36,76,124]).sample(frac=1,random_state=seed))
    raw=pd.concat(frames,ignore_index=True)
    expected=reference.compute_reference(raw,'2024-01-02','2024-01-02')
    actual=vectorized.compute_vectorized(raw,'2024-01-02','2024-01-02')
    pd.testing.assert_frame_equal(expected,actual,check_exact=False,rtol=0,atol=1e-15)
    vectorized.validate_features(actual)
    # Later-minute perturbations cannot alter the earlier sections.
    changed=raw.copy();changed.loc[changed.date.gt('2024-01-02 10:30'),'bid_volume1']+=10000
    repeat=vectorized.compute_vectorized(changed,'2024-01-02','2024-01-02')
    pd.testing.assert_frame_equal(actual.loc[actual.date.le('2024-01-02 10:30')],
        repeat.loc[repeat.date.le('2024-01-02 10:30')])


def test_empty_valid_triples_and_duplicate_minutes():
    frame=pd.DataFrame(dict(date=pd.date_range('2024-01-02 09:31',periods=15,freq='min'),instrument_id=9,
        bid_price1=10.,ask_price1=10.01,bid_volume1=0.,ask_volume1=0.))
    actual=vectorized.compute_vectorized(frame,'2024-01-02','2024-01-02')
    pd.testing.assert_frame_equal(reference.compute_reference(frame,'2024-01-02','2024-01-02'),actual)
    assert actual[reference.FEATURES].isna().all().all()
    with pytest.raises(ValueError,match='Duplicate source'):
        vectorized.compute_vectorized(pd.concat([frame,frame.iloc[:1]]),'2024-01-02','2024-01-02')
