"""Hand-calculated queue recovery, SQL/reference parity and causal boundaries."""

from pathlib import Path
import importlib.util
import sys

import duckdb
import numpy as np
import pandas as pd
import pytest

from gifp_factor.queue_replenishment import (FEATURES,QUALITY,build_sql,compute_reference,
    validate_features,fetch_features,join_feature_rows)


def bars(start='2024-01-02 09:31',periods=15,bids=None,asks=None):
    return pd.DataFrame(dict(date=pd.date_range(start,periods=periods,freq='min'),instrument_id=[1]*periods,
        bid_price1=[10.]*periods,ask_price1=[10.01]*periods,
        bid_volume1=bids if bids is not None else [100.]*periods,
        ask_volume1=asks if asks is not None else [100.]*periods))


def sql(frame,start='2024-01-02',end='2024-01-02',minimum=8):
    with duckdb.connect() as connection:
        connection.register('bars',frame)
        return connection.execute(build_sql('bars',start,end,minimum)).df()


def parity(frame,start='2024-01-02',end='2024-01-02',minimum=8):
    actual=sql(frame,start,end,minimum)
    expected=compute_reference(frame,start,end,minimum)
    pd.testing.assert_frame_equal(actual,expected,check_dtype=False,check_exact=False,rtol=1e-12,atol=1e-12)
    return actual


@pytest.mark.parametrize('bid,ask,signed,strength',[
    ([100,50,100],[100,100,100],.25,.25),
    ([100,100,100],[100,50,100],-.25,.25),
    ([100,50,75],[100,100,100],.125,.125),
    ([100,50,1000],[100,100,100],.25,.25),
    ([100,50,100],[100,50,100],0.,.5),
    ([100,50,25],[100,100,100],0.,0.),
    ([100,150,200],[100,100,100],0.,0.),
    ([100,0,100],[0,0,0],1.,1.),
])
def test_three_point_recovery_caps_at_prior_loss_and_mirrors_sides(bid,ask,signed,strength):
    result=parity(bars(periods=3,bids=bid,asks=ask),minimum=1).iloc[0]
    assert result.signed_recovery15==pytest.approx(signed)
    assert result.recovery_strength15==pytest.approx(strength)
    assert result.quote_stable_fraction15==pytest.approx(1/3)


def test_identical_endpoint_obi_and_net_ofi_can_have_different_path_signal():
    recovery=parity(bars(periods=3,bids=[100,50,100]),minimum=1)
    flat=parity(bars(periods=3),minimum=1)
    assert recovery.signed_recovery15.iloc[0]>.0==flat.signed_recovery15.iloc[0]


def test_valid_price_changes_are_observed_zero_in_mean_and_stable_fraction():
    frame=bars(periods=4,bids=[100,50,100,50])
    frame.loc[3,'ask_price1']=10.02
    result=parity(frame,minimum=1).iloc[0]
    assert result.valid_triples==2 and result.quote_stable_triples==1
    assert result.signed_recovery15==pytest.approx(.25/2)
    assert result.quote_stable_fraction15==.25


@pytest.mark.parametrize('column,value',[
    ('bid_price1',np.nan),('ask_price1',np.inf),('bid_volume1',-1),('ask_volume1',np.nan),
    ('ask_price1',10.),('bid_price1',10.02)])
def test_invalid_middle_does_not_bridge_or_become_observed_zero(column,value):
    frame=bars(periods=4,bids=[100,50,100,50])
    frame.loc[1,column]=value
    result=parity(frame,minimum=1).iloc[0]
    assert result.source_minutes==4 and result.valid_triples==0
    assert pd.isna(result.signed_recovery15)


def test_eight_valid_triples_gate_is_separate_from_stability_count():
    frame=bars(periods=10)
    frame['bid_price1']=np.linspace(10.,10.009,10)
    result=parity(frame).iloc[0]
    assert result.valid_triples==8 and result.quote_stable_triples==0
    assert result[FEATURES].eq(0).all()
    missing=parity(frame.iloc[:-1]).iloc[0]
    assert missing.valid_triples==7 and missing[FEATURES].isna().all()


def test_missing_minute_lunch_and_overnight_are_reset():
    frame=pd.concat([bars('2024-01-02 11:28',2),bars('2024-01-02 13:01',2),bars('2024-01-03 09:31',2)])
    result=parity(frame,end='2024-01-03',minimum=1)
    assert result.valid_triples.eq(0).all() and result[FEATURES].isna().all().all()
    gap=bars(periods=4).drop(index=1)
    assert parity(gap,minimum=1).valid_triples.eq(0).all()


def test_slot_boundary_borrows_only_completed_prior_minutes_and_ignores_closing_bars():
    frame=pd.concat([bars('2024-01-02 09:44',3,bids=[100,50,100]),
                     bars('2024-01-02 11:16',15),bars('2024-01-02 14:46',15)])
    result=parity(frame,minimum=1)
    assert result.loc[result.date.eq(pd.Timestamp('2024-01-02 10:00')),'signed_recovery15'].iloc[0]==.25
    assert result.loc[result.date.dt.strftime('%H%M').isin(['1130','1500']),'source_minutes'].eq(14).all()
    frame.loc[frame.date.dt.strftime('%H%M').isin(['1130','1500']),['bid_price1','bid_volume1']]=[99999,9999999]
    pd.testing.assert_frame_equal(result,parity(frame,minimum=1))


def test_future_perturbation_and_intraday_suffix_preserve_past_values():
    frame=bars(periods=60,bids=np.resize([100.,50.,100.],60))
    original=parity(frame)
    changed=frame.copy();changed.loc[changed.date>pd.Timestamp('2024-01-02 10:00'),'bid_volume1']*=100
    after=parity(changed)
    pd.testing.assert_frame_equal(original.iloc[:2],after.iloc[:2])
    suffix=parity(frame,start='2024-01-02 10:00',end='2024-01-02 10:15')
    pd.testing.assert_frame_equal(suffix,original.loc[original.date.between('2024-01-02 10:00','2024-01-02 10:15')].reset_index(drop=True))


def test_month_chunk_with_sixty_day_warmup_matches_exact_month_and_future_is_irrelevant():
    frame=pd.concat([bars('2024-01-31 14:46',14),bars('2024-02-01 09:31',30,bids=np.resize([100.,20.,100.],30)),
                     bars('2024-02-29 14:46',14)])
    expanded=parity(frame,start='2023-12-03',end='2024-02-29')
    month=parity(frame,start='2024-02-01',end='2024-02-29')
    pd.testing.assert_frame_equal(month,expanded.loc[expanded.date.ge(pd.Timestamp('2024-02-01'))].reset_index(drop=True))
    changed=frame.copy();changed.loc[changed.date.ge(pd.Timestamp('2024-02-29')),'ask_volume1']=0
    earlier=parity(changed,start='2023-12-03',end='2024-02-29')
    pd.testing.assert_frame_equal(expanded.loc[expanded.date.lt(pd.Timestamp('2024-02-29'))],earlier.loc[earlier.date.lt(pd.Timestamp('2024-02-29'))])


def test_duplicate_minute_is_rejected_by_reference_and_queried_feature_validation():
    frame=pd.concat([bars(),bars().iloc[:1]])
    with pytest.raises(ValueError,match='Duplicate source'):compute_reference(frame,'2024-01-02','2024-01-02')
    with pytest.raises(ValueError,match='Duplicate source'):validate_features(sql(frame))


def test_cloud_mapping_and_strict_model_join_preserve_missing_inputs_and_row_order():
    frame=bars(periods=30)
    def query(statement,filters,compression):
        assert 'FROM stage_private_bars' in statement and compression is True
        assert filters['date'][0]=='2024-01-02 00:00:00'
        return type('Query',(),{'df':lambda self:sql(frame)})()
    features=fetch_features({'bar1m':'stage_private_bars'},'2024-01-02','2024-01-02',query=query)
    features.loc[0,FEATURES]=np.nan
    values=join_feature_rows(features.date.iloc[::-1],features.instrument_id.iloc[::-1],features)
    np.testing.assert_array_equal(values[0],[0.,0.,1.])
    assert np.isnan(values[1]).all()
    with pytest.raises(ValueError,match='lacks a requested'):
        join_feature_rows([pd.Timestamp('2024-01-02 10:15')],[1],features)
    with pytest.raises(ValueError,match='Duplicate queue'):
        join_feature_rows(features.date,features.instrument_id,pd.concat([features,features.iloc[:1]]))


def test_randomized_multi_instrument_sql_and_python_are_equivalent():
    rng=np.random.default_rng(7)
    frames=[]
    for identity in (1,2):
        frame=pd.concat([bars('2024-01-02 09:31',119),bars('2024-01-02 13:01',119)])
        frame['instrument_id']=identity
        frame['bid_volume1']=rng.integers(0,300,len(frame)).astype(float)
        frame['ask_volume1']=rng.integers(0,300,len(frame)).astype(float)
        frame.loc[frame.index[::13],'ask_price1']=10.02
        frame=frame.reset_index(drop=True)
        frame.loc[::17,'bid_volume1']=np.nan
        frames.append(frame)
    result=parity(pd.concat(frames))
    validate_features(result)
    assert len(result)==32


def test_cloud_month_cache_tracks_source_hash_and_reuses_completed_month_without_query(tmp_path,monkeypatch):
    import json
    scripts=Path(__file__).resolve().parents[1]/'scripts'
    monkeypatch.syspath_prepend(str(scripts))
    spec=importlib.util.spec_from_file_location('queue_cache_builder_tested',scripts/'build_queue_replenishment_features.py')
    builder=importlib.util.module_from_spec(spec);spec.loader.exec_module(builder)
    helper=scripts.parent/'src/gifp_factor/queue_replenishment.py'
    plan=dict(plan_id='synthetic-queue-cache',script_sha256=builder.sha(builder.__file__),
        helper=dict(path=str(helper),sha256=builder.sha(helper)),datasources={'bar1m':'bars'},
        start='2024-01-31',end='2024-02-01',cache_directory=str(tmp_path/'queue-cache'))
    plan_path=tmp_path/'plan.json';plan_path.write_text(json.dumps(plan),encoding='utf-8')
    frame=pd.concat([bars('2024-01-31 14:46',14),bars('2024-02-01 09:31',15)])
    calls=[]
    def query(statement,filters,compression):
        calls.append(statement)
        with duckdb.connect() as connection:
            connection.register('bars',frame)
            result=connection.execute(statement).df()
        return type('Query',(),{'df':lambda self:result})()
    monkeypatch.chdir(tmp_path)
    state=builder.run(plan_path,query=query)
    assert state['status']=='complete' and len(calls)==2
    assert [record['month'] for record in state['months']]==['202401','202402']
    assert sum(record['quality']['finite_feature_rows'] for record in state['months'])==2
    assert builder.run(plan_path,query=lambda *args,**kwargs:pytest.fail('completed cache re-queried'))==state
    plan['datasources']['bar1m']='changed_source';plan_path.write_text(json.dumps(plan),encoding='utf-8')
    with pytest.raises(ValueError,match='different source, formula or interval'):
        builder.run(plan_path,query=query)
