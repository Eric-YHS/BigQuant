"""Synthetic keyed-cache and mature-window checks for full135 retraining."""

import importlib.util
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest


ROOT=Path(__file__).resolve().parents[1]


def load(name,filename):
    spec=importlib.util.spec_from_file_location(name,ROOT/'scripts'/filename)
    result=importlib.util.module_from_spec(spec);spec.loader.exec_module(result)
    return result


@pytest.fixture
def modules():
    return (load('full135_cache_tested','build_zr_full135_cache.py'),
            load('full135_causal_tested','train_zr_v2_sealed_v2.py'),
            load('full135_audit_tested','audit_tree_feature_availability.py'))


def test_key_hash_binds_timestamp_and_instrument_order_and_rejects_duplicates(modules):
    cache,*_=modules
    origins=np.array(['2024-02-01T09:45','2024-02-01T09:45'],dtype='datetime64[ns]')
    first=cache.keyed_hash(origins,np.array([1,2],dtype=np.int64))
    assert first!=cache.keyed_hash(origins,np.array([2,1],dtype=np.int64))
    with pytest.raises(ValueError,match='Duplicate'):
        cache.keyed_hash(origins,np.array([1,1]))


def test_pool_mask_checks_timestamp_coverage_duplicates_and_membership(modules):
    cache,*_=modules
    grid=pd.to_datetime(['2024-02-01 09:45','2024-02-01 10:00'])
    pool=pd.DataFrame(dict(date=[grid[0],grid[1]],instrument=['A','B']))
    actual=cache.pool_mask(pool,grid,['A','B'],np.array([0,1]))
    np.testing.assert_array_equal(actual,[[True,False],[False,True]])
    for invalid in [pool.iloc[:1],pd.concat([pool,pool.iloc[:1]],ignore_index=True)]:
        with pytest.raises(ValueError):cache.pool_mask(invalid,grid,['A','B'],np.array([0,1]))


def test_classifier_tails_are_per_origin_use_residual_target_and_keep_upper_tie_priority(modules):
    cache,*_=modules
    values=np.array([[-2.,-1.,0.,1.,2.],[7.,7.,7.,7.,np.nan]])
    result=cache.tail_classes(values)
    for classes in result.values():
        assert classes[0,0]==0 and classes[0,-1]==1
        assert classes[1,:4].tolist()==[1.,1.,1.,1.]
        assert np.isnan(classes[1,4])
        assert classes.dtype==np.float32


def test_instrument_mapping_rejects_aliases_and_missing_ids(modules):
    cache,*_=modules
    good=pd.DataFrame(dict(instrument=['A','A','B'],instrument_id=[2,2,3]))
    np.testing.assert_array_equal(cache.instrument_identifiers(good,['B','A']),[3,2])
    for invalid in [good.assign(instrument_id=[2,4,3]),good.assign(instrument_id=[2,2,2]),good.drop(columns='instrument_id')]:
        with pytest.raises(ValueError):cache.instrument_identifiers(invalid,['A','B'])


def test_short_month_build_preserves_explicit_keys_pit_target_and_canonical_features(modules):
    cache,causal,audit=modules
    spec=audit.embedded_spec(ROOT/'notebooks/candidates/M036/factor.ipynb')
    days=pd.bdate_range('2024-01-15','2024-02-02')
    grid=pd.DatetimeIndex([day+pd.Timedelta(hours=int(hm[:2]),minutes=int(hm[2:])) for day in days[:-1] for hm in audit.SLOTS])
    stocks=np.array(['S'+str(i).zfill(2) for i in range(32)])
    frame=pd.DataFrame(dict(slot=np.repeat(grid,32),instrument=np.tile(stocks,len(grid)),instrument_id=np.tile(np.arange(32),len(grid))))
    frame['td']=frame.slot.dt.normalize();frame['c']=100.+np.tile(np.arange(32),len(grid))+.01*np.repeat(np.arange(len(grid)),32)
    synthetic_audit=SimpleNamespace(SLOTS=audit.SLOTS,normalize_training_storage=audit.normalize_training_storage,
        window_frame=lambda *args:(frame.copy(),1))
    factory=SimpleNamespace(base_series=lambda panel:{name:panel.mat('c',np.float64).astype(np.float32)+i
        for i,name in enumerate(spec['actual_features'])})
    target_grid=grid[grid.normalize()==pd.Timestamp('2024-02-01')]
    pool=pd.DataFrame(dict(date=np.repeat(target_grid,31),instrument=np.tile(stocks[:31],16)))
    label_grid=pd.DatetimeIndex([day+pd.Timedelta(hours=int(hm[:2]),minutes=int(hm[2:])) for day in days[-2:] for hm in audit.SLOTS])
    prices=pd.DataFrame(dict(slot=np.repeat(label_grid,32),instrument=np.tile(stocks,len(label_grid))))
    stock=np.tile(np.arange(32),len(label_grid));next_day=np.repeat(label_grid.normalize()>pd.Timestamp('2024-02-01'),32)
    prices['close']=100.+stock+next_day*(stock**2*.001-stock*.01);prices['adjust_factor']=1.
    risk=pd.DataFrame(dict(instrument=stocks,origin_day=pd.Timestamp('2024-02-01'),risk_source_date=pd.Timestamp('2024-01-30'),industry_level1_code='I'))
    for name in causal.STYLES:risk[name]=0.
    plan=dict(start='2021-01-01',datasources=dict(bar1m='authorized',instruments='cpt_gifp_2026_instruments'))
    def read(sql,*bounds):return pool.copy() if sql.startswith('SELECT date,instrument') else prices.copy()
    values,quality=cache.build_month(pd.Timestamp('2024-02-01'),pd.Timestamp('2024-02-01'),plan,synthetic_audit,
        causal,factory,spec,days,{pd.Timestamp('2024-02-01'):risk},{},read,None)
    assert values['x'].shape==(16*31,136) and values['x'].dtype==np.float32
    assert values['instrument_id'].max()==30 and 'S31' not in values['instrument']
    assert quality['raw_present_rows']==16*32 and quality['pit_present_rows']==16*31
    assert quality['row_key_sha256']==cache.keyed_hash(values['origins'],values['instrument_id'])
    np.testing.assert_array_equal(values['x'][:,-1],np.repeat(np.arange(16),31))
    # The excluded symbol still participates in feature normalization, matching native raw-universe inference.
    first_feature=causal.zscore(np.arange(32,dtype=float)[None])[0,:31].astype(np.float32)
    np.testing.assert_allclose(values['x'][:31,0],first_feature,rtol=0,atol=1e-6)
    assert (values['risk_dates']<values['origins'].astype('datetime64[D]')).all()
    assert (values['endpoints']>values['origins']).all()
    for pct in [5,12,25]:
        assert np.isfinite(values['cls'+str(pct)]).any()
