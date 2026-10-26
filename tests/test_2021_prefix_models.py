import ast
import json
from pathlib import Path
from types import SimpleNamespace
import sys

import numpy as np
import pandas as pd
import pytest

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'scripts'))
import train_zr_2021_prefix as training
import build_zr_2021_prefix as builder
from test_early_seal_build import environment


def test_prefix_training_excludes_unmature_labels_and_future_origins():
    origins=np.array(['2021-04-29T10:00','2021-04-30T10:00','2021-05-03T10:00'],dtype='datetime64[ns]')
    ends=np.array(['2021-04-30T10:00','2021-05-03T10:00','2021-05-04T10:00'],dtype='datetime64[ns]')
    risk=origins.astype('datetime64[D]')-np.timedelta64(2,'D')
    mask,start,cutoff=training.mature_window(origins,ends,risk,202105,'all_history')
    np.testing.assert_array_equal(mask,[True,False,False])
    assert cutoff==pd.Timestamp('2021-05-01') and training.activation_for_seal(202105)==pd.Timestamp('2021-06-01')
    with pytest.raises(ValueError,match='noncausal'):
        training.mature_window(origins,ends,origins,202105,'all_history')


def test_2021_heads_preserve_all_actual_later_predictions_and_activate_causally():
    source,_=builder.notebook_code(ROOT/'notebooks/candidates/M055/factor.ipynb')
    features=builder.parent_features(source)
    tree=dict(feat=[0],thr=[.1],left=[-1],right=[-2],leaf=[-.2,.3])
    model=dict(features=features,seals=[dict(seal=code,linear={k:[.001]*16 for k in features},
        trees={h:[tree]*120 for h in ['gb','clf5','clf12','clf25']}) for code in [202105,202107,202110]])
    changed=builder.replace_source(source,model)
    dates=['2021-05-31','2021-06-01','2021-08-02','2021-11-01','2022-02-01','2024-02-01','2025-02-03','2026-02-02']
    slots=pd.DatetimeIndex([pd.Timestamp(d)+pd.Timedelta(minutes=585+15*k) for d in dates for k in range(16)])
    p=SimpleNamespace(T=len(slots),N=7,slots=slots.values)
    rng=np.random.default_rng(44);z={k:rng.normal(size=(p.T,p.N)) for k in features}
    inputs=dict(P=p,Z=z,Z_EARLY={k:v.astype(np.float32) for k,v in z.items()},present=np.ones((p.T,p.N),bool),
        slow_book=rng.normal(size=(p.T,p.N)),slot_idx=np.tile(np.arange(16),len(dates)))
    old=environment(source,inputs);new=environment(changed,inputs)
    np.testing.assert_array_equal(old['F'][64:],new['F'][64:])
    assert np.isnan(new['F'][:16]).all() and np.isfinite(new['F'][16:64]).all()
    np.testing.assert_array_equal(new['row_seal'][::16],[-1,202105,202107,202110,2022,2024,2025,2026])
    for name in ['LINEAR','GBDT']:
        assert {k:v for k,v in new[name].items() if k[0]<100000}==old[name]
