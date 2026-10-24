import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from gifp_factor.slot_model import (
    FEATURES,fit_slot_weights,mix_pressure,section_zscore,slot_training_pairs,strict_slot_sql,prepare_slot_features,
)


def sample():
    days = pd.bdate_range('2024-01-02',periods=6)
    features,prices = [],[]
    for day_index,day in enumerate(days):
        for name,signal in [('A',-1.),('B',0.),('C',1.)]:
            date = day+pd.Timedelta(hours=9,minutes=45)
            features.append(dict(date=date,instrument=name,signal=signal))
            prices.append(dict(date=date,instrument=name,price=100*np.exp(.02*day_index*signal)))
    return pd.DataFrame(features),pd.DataFrame(prices),days


def test_monthly_ridge_matches_cross_sectional_hand_calculation():
    features,prices,days = sample()
    weights,audit = fit_slot_weights(features,prices,days,'2024-02-01',columns=('signal',),min_names=3,min_days=5)
    y = section_zscore((np.exp(.02*np.array([-1.,0.,1.]))-1)[None,:])[0]
    expected = np.dot([-1.,0.,1.],y)/(2+50)
    assert weights[0,0]==pytest.approx(expected,rel=1e-6)
    assert audit['trained_slots']==[0]
    assert audit['training_rows']==15
    assert pd.Timestamp(audit['latest_endpoint'])<pd.Timestamp(audit['cutoff'])
    assert np.count_nonzero(weights[1:])==0


def test_future_labels_and_features_do_not_change_prior_month_fit():
    features,prices,days = sample()
    expected,audit = fit_slot_weights(features,prices,days,'2024-02-01',columns=('signal',),min_names=3,min_days=2)
    future = pd.DataFrame([dict(date=pd.Timestamp('2024-02-02 09:45'),instrument='A',signal=1e9)])
    future_prices = future[['date','instrument']].assign(price=1e12)
    actual,new_audit = fit_slot_weights(pd.concat([features,future]),pd.concat([prices,future_prices]),
        days.append(pd.DatetimeIndex(['2024-02-02'])),'2024-02-01',columns=('signal',),min_names=3,min_days=2)
    np.testing.assert_array_equal(actual,expected)
    assert audit==new_audit


def test_endpoint_is_next_market_day_and_cannot_skip_stock_gap():
    features,prices,days = sample()
    prices = prices.loc[~(prices.instrument.eq('A') & prices.date.dt.normalize().eq(days[1]))]
    pairs = slot_training_pairs(features,prices,days,'2024-02-01',min_names=2)
    assert not ((pairs.instrument=='A') & (pairs.date.dt.normalize()==days[0])).any()
    assert pairs.endpoint_date.dt.normalize().sub(pairs.date.dt.normalize()).dt.days.max()<=3


def test_matured_labels_only_and_warmup_before_minimum_days():
    features,prices,days = sample()
    cutoff = pd.Timestamp('2024-01-01')
    pairs = slot_training_pairs(features,prices,days,cutoff,min_names=2)
    assert pairs.empty
    weights,audit = fit_slot_weights(features,prices,days,'2024-02-01',columns=('signal',),min_names=3,min_days=6)
    assert not audit['trained']
    assert not weights.any()


def test_current_section_normalization_ignores_future_and_invalid_values():
    current = np.array([[1.,2.,3.,np.inf,np.nan],[7.,7.,7.,7.,7.]])
    expected = section_zscore(current)
    combined = section_zscore(np.vstack([current,[1e12,-1e12,0.,1.,4.]]))
    np.testing.assert_array_equal(expected,combined[:2])
    assert np.isfinite(expected).all()
    assert expected[0,3]==0 and expected[0,4]==0
    assert not expected[1].any()


def test_strict_closing_sources_and_last_available_window_anchor():
    sql = strict_slot_sql('authorized_bar')
    assert "BETWEEN '0931' AND '1129'" in sql
    assert "BETWEEN '1301' AND '1459'" in sql
    assert 'AS feature_end' in sql and "feature_end - INTERVAL '5 minutes'" in sql
    assert 'instrument_id' not in sql
    assert 'return' not in sql.lower()


def test_fixed_rank_mix_keeps_available_component_and_constant_zero():
    date = pd.Timestamp('2024-01-02 09:45')
    model = pd.DataFrame({'date':[date,date],'instrument':['A','B'],'factor':[2.,1.]})
    pressure = pd.DataFrame({'date':[date,date],'instrument':['A','C'],'factor':[1.,2.]})
    result = mix_pressure(model,pressure,.25).set_index('instrument').factor
    assert result['A']==pytest.approx(.125)
    assert result['B']==pytest.approx(-.25)
    assert result['C']==pytest.approx(.25)


def test_independent_notebook_has_causal_slot_parameters():
    root = Path(__file__).resolve().parents[1]
    for identity,weight in [('M003',0.),('M004',.25),('M005',0.),('M006',.25)]:
        notebook = json.loads((root/f'notebooks/candidates/{identity}/factor.ipynb').read_text(encoding='utf-8'))
        source = ''.join(notebook['cells'][1]['source'])
        namespace = {'__name__':'submission_loader'}
        exec(compile(source,identity,'exec'),namespace)
        assert namespace['PRESSURE_WEIGHT']==weight
        assert len(namespace['FEATURES'])==len(FEATURES)==48
        assert 'final_w_all' not in source
        assert "datasources['bar1m']" in source
        if identity in ('M005','M006'):
            assert "filters={'date':bounds}" in source


def minute_market():
    records=[]
    clocks=[*pd.date_range('2024-01-02 09:31',periods=30,freq='min'),
            *pd.date_range('2024-01-02 11:16',periods=15,freq='min'),
            *pd.date_range('2024-01-02 14:46',periods=15,freq='min')]
    for i,date in enumerate(clocks):
        for stock,name in enumerate(('A','B','C')):
            price=100+stock+i*.001*(stock+1)
            volume=10000+stock*1000
            row=dict(date=date,instrument=name,adjust_factor=1.,pre_close=100+stock,
                     open=price-.001,high=price+.02,low=price-.02,close=price,
                     volume=volume,amount=volume*price,deal_number=10+stock)
            for level in range(1,11):
                row[f'bid_price{level}']=price-.01*level
                row[f'ask_price{level}']=price+.01*level
                row[f'bid_volume{level}']=1000+stock*level*10
                row[f'ask_volume{level}']=1200-stock*level*5
                row[f'bid_num_orders{level}']=10+level
                row[f'ask_num_orders{level}']=12+level
            records.append(row)
    frame=pd.DataFrame(records)
    numeric=frame.select_dtypes('number').columns
    frame[numeric]=frame[numeric].astype(float)
    return frame


def aggregate_minutes(frame):
    import duckdb
    connection=duckdb.connect()
    connection.register('minute_source',frame)
    try:
        return connection.execute(strict_slot_sql('minute_source')).df()
    finally:
        connection.close()


def test_real_slot_sql_excludes_mutated_postnominal_closing_bars():
    frame=minute_market()
    expected=aggregate_minutes(frame).sort_values(['slot','instrument']).reset_index(drop=True)
    closing=frame.date.dt.strftime('%H%M').isin(['1130','1500'])
    for name in frame.select_dtypes('number'):
        frame.loc[closing,name]*=1000
    actual=aggregate_minutes(frame).sort_values(['slot','instrument']).reset_index(drop=True)
    pd.testing.assert_frame_equal(actual,expected)
    assert set(actual.slot.dt.strftime('%H%M'))=={'0945','1000','1130','1500'}


def test_team_feature_pipeline_is_unchanged_by_future_prices_and_quotes():
    frame=minute_market()
    expected=prepare_slot_features(aggregate_minutes(frame),pd.DatetimeIndex(['2024-01-02']))
    future=frame.date>pd.Timestamp('2024-01-02 09:45')
    for name in frame.select_dtypes('number'):
        frame.loc[future,name]*=1.3
    actual=prepare_slot_features(aggregate_minutes(frame),pd.DatetimeIndex(['2024-01-02']))
    pd.testing.assert_frame_equal(actual.loc[actual.date<='2024-01-02 09:45'].reset_index(drop=True),
                                  expected.loc[expected.date<='2024-01-02 09:45'].reset_index(drop=True))
    assert np.isfinite(actual[list(FEATURES)].to_numpy()).all()
