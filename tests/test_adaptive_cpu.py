"""Causal feature SQL, market-day labels and the actual trained model branch."""

import sys
import types

import duckdb
import numpy as np
import pandas as pd
import pytest

import gifp_factor.adaptive_cpu as cpu
from gifp_factor.baseline import SECTION_TIMES
from test_baseline import market
from test_round3 import entry


def small_market():
    bars, pool = market(days=('2024-01-30','2024-01-31','2024-02-01','2024-02-02'))
    bars['amount'] = 10000.
    bars['close'] = 10.
    bars['adjust_factor'] = 1.
    for i in range(4, 11):
        bars[f'bid_volume{i}'], bars[f'ask_volume{i}'] = 300, 100
    return bars, pool


def query_features(bars, pool, start='2024-01-30', end='2024-02-02'):
    with duckdb.connect() as con:
        con.register('bars', bars)
        con.register('pool', pool)
        return con.execute(cpu.feature_sql('bars','pool',start,end)).df()


def test_hand_computed_features_and_baseline_pressure():
    bars, pool = small_market()
    frame = query_features(bars, pool)
    np.testing.assert_allclose(frame.pressure1, 1/3)
    np.testing.assert_allclose(frame.pressure3, 1/3)
    np.testing.assert_allclose(frame.far_pressure, .5)
    np.testing.assert_allclose(frame.depth_curve, 1/6)
    np.testing.assert_allclose(frame.spread, .01/10.005)
    np.testing.assert_allclose(frame.cash, 10000.)
    assert frame.short_return.eq(0).all()
    assert frame.volatility.eq(0).all()
    ranked = cpu.rank_features(frame)
    assert ranked.slot.between(0,1).all()
    assert ranked.loc[ranked.date.dt.strftime('%H:%M').eq('13:15'), 'slot'].eq(8/15).all()


def test_feature_future_closing_and_lunch_boundaries():
    bars, pool = small_market()
    original = query_features(bars, pool)
    cutoff = pd.Timestamp('2024-01-31 10:00')
    bars.loc[bars.date>cutoff, ['bid_volume1','bid_volume10']] *= 100
    changed = query_features(bars, pool)
    pd.testing.assert_frame_equal(original.loc[original.date<=cutoff], changed.loc[changed.date<=cutoff])
    bars, pool = small_market()
    bars.loc[bars.date.dt.strftime('%H:%M').isin(['11:30','15:00']), 'bid_volume1'] = 10**12
    pd.testing.assert_frame_equal(original, query_features(bars,pool))
    bars.loc[bars.date.dt.hour<12, 'bid_volume1'] *= 100
    changed = query_features(bars,pool)
    pd.testing.assert_frame_equal(original.loc[original.date.dt.hour>=13], changed.loc[changed.date.dt.hour>=13])


def synthetic_features(days=26, names=180):
    calendar = pd.bdate_range('2024-01-02', periods=days)
    dates = pd.DatetimeIndex([pd.Timestamp(f'{day:%Y-%m-%d} {slot}')
                              for day in calendar for slot in SECTION_TIMES])
    frame = pd.DataFrame({'date': np.repeat(dates.to_numpy(), names),
                          'instrument': np.tile([f'{i:06d}.SZ' for i in range(names)], len(dates))})
    rng = np.random.default_rng(20261023)
    for column in cpu.FEATURE_COLUMNS:
        if column!='slot':
            frame[column] = rng.normal(size=len(frame))
    prices = frame[['date','instrument']].copy()
    day_number = prices.date.dt.normalize().map(pd.Series(np.arange(len(calendar)), index=calendar)).to_numpy()
    stock_number = np.tile(np.arange(names), len(dates))
    prices['price'] = 10*np.exp(day_number*(stock_number-names/2)/100000)
    return frame, prices, calendar


def test_market_day_endpoint_never_skips_stock_absence(monkeypatch):
    monkeypatch.setattr(cpu,'MIN_LABEL_NAMES',1)
    features, prices, calendar = synthetic_features(days=4, names=2)
    missing = prices.instrument.eq('000000.SZ') & prices.date.dt.normalize().eq(calendar[1])
    prices = prices.loc[~missing].copy()
    paired = cpu.training_pairs(features,prices,calendar,pd.Timestamp('2024-02-01'))
    assert not (paired.instrument.eq('000000.SZ') & paired.date.dt.normalize().eq(calendar[0])).any()
    assert (paired.endpoint_date.dt.normalize().map(dict(zip(calendar,np.arange(4))))
            -paired.date.dt.normalize().map(dict(zip(calendar,np.arange(4))))).eq(1).all()
    with pytest.raises(ValueError,match='start of a month'):
        cpu.training_pairs(features,prices,calendar,pd.Timestamp('2024-02-02'))


def test_price_query_uses_past_adjusted_prices_and_rejects_invalid():
    bars, _ = small_market()
    bars.loc[bars.date.eq(pd.Timestamp('2024-01-30 10:00')), 'adjust_factor'] = 2
    with duckdb.connect() as con:
        con.register('bars',bars)
        prices = con.execute(cpu.price_sql('bars','2024-01-30',pd.Timestamp('2024-02-01'))).df()
    assert prices.date.max()<pd.Timestamp('2024-02-01')
    assert prices.date.dt.strftime('%H:%M').isin(['11:30','15:00']).sum()==8
    assert prices.loc[prices.date.eq(pd.Timestamp('2024-01-30 10:00')),'price'].eq(20).all()


def test_actual_trained_branch_ignores_immature_prices_and_future_features():
    frame, prices, calendar = synthetic_features()
    cutoff = pd.Timestamp('2024-02-01')
    start,end = cutoff, pd.Timestamp('2024-02-02 23:59:59')
    expected,audit = cpu.fit_predict_month(frame,prices,calendar,cutoff,start,end)
    assert audit['trained'] and audit['training_rows']>=50000 and audit['training_days']>=20
    assert pd.Timestamp(audit['latest_endpoint'])<cutoff
    prices.loc[prices.date>=cutoff,'price'] *= 10000
    assert (frame.date>end).any()
    frame.loc[frame.date>end, ['pressure3','cash']] *= 10**8
    changed,other = cpu.fit_predict_month(frame,prices,calendar,cutoff,start,end)
    pd.testing.assert_frame_equal(expected,changed)
    assert other==audit
    # Even a prediction-period price change cannot affect that month's fitted model.
    assert set(expected.columns)=={'date','instrument','factor'}
    assert np.isfinite(expected.factor).all()
    prices.loc[prices.date<cutoff,'price'] = 100/prices.loc[prices.date<cutoff,'price']
    flipped,_ = cpu.fit_predict_month(frame,prices,calendar,cutoff,start,end)
    assert not flipped.factor.equals(expected.factor)


def test_fixed_model_blend_matches_current_component_ranks(monkeypatch):
    frame,prices,calendar=synthetic_features()
    cutoff=pd.Timestamp('2024-02-01')
    start,end=cutoff,pd.Timestamp('2024-02-02 23:59:59')
    pure,_=cpu.fit_predict_month(frame,prices,calendar,cutoff,start,end)
    monkeypatch.setattr(cpu,'MODEL_WEIGHT',.25)
    blend,_=cpu.fit_predict_month(frame,prices,calendar,cutoff,start,end)
    prediction=frame.loc[frame.date.between(start,end)].copy()
    base=-prediction.pressure3
    grouped=base.groupby(prediction.date)
    count=grouped.transform('count')
    rank=(grouped.rank(method='average')-(count+1)/2)/count
    np.testing.assert_allclose(blend.factor,.75*rank.to_numpy()+.25*pure.factor.to_numpy())


@pytest.mark.parametrize('name', ['M001','M002'])
def test_standalone_warmup_matches_package_and_stays_within_mapping(monkeypatch,name):
    bars,pool = small_market()
    calls=[]
    def query(sql,compression):
        assert compression is False and 'cpt_gifp_2026_return' not in sql
        assert 'cpt_gifp_2026_stock_bar1m' not in sql
        calls.append(sql)
        with duckdb.connect() as con:
            con.register('private_bars',bars)
            con.register('private_pool',pool)
            result=con.execute(sql).df()
        return types.SimpleNamespace(df=lambda:result)
    monkeypatch.setitem(sys.modules,'dai',types.SimpleNamespace(query=query))
    mapping={'bar1m':'private_bars','instruments':'private_pool'}
    result=entry(name)['main'](mapping,'2024-01-31 10:00','2024-02-02')
    expected=cpu.main(mapping,'2024-01-31 10:00','2024-02-02')
    pd.testing.assert_frame_equal(result,expected)
    np.testing.assert_allclose(result.factor,-1/3)
    # Starting mid-month has the same fit cutoff and result as a full-month request.
    partial=entry(name)['main'](mapping,'2024-02-02 10:00','2024-02-02 10:00')
    pd.testing.assert_frame_equal(partial,result.loc[result.date.eq(pd.Timestamp('2024-02-02 10:00'))].reset_index(drop=True))
    assert calls


def test_trained_standalone_entry_is_prefix_invariant(monkeypatch):
    import re

    features,prices,calendar=synthetic_features()
    audit_queries=[]
    def query(sql,compression):
        assert compression is False
        audit_queries.append(sql)
        if 'SELECT DISTINCT' in sql:
            cutoff=pd.Timestamp(re.search(r"date<TIMESTAMP '([^']+)'",sql)[1])
            result=pd.DataFrame({'trading_day':calendar[calendar<cutoff][-127:]})
        elif 'AS price' in sql:
            cutoff=pd.Timestamp(re.search(r"date<TIMESTAMP '([^']+)'",sql)[1])
            result=prices.loc[prices.date<cutoff].copy()
        else:
            end=pd.Timestamp(re.search(r"date<=TIMESTAMP '([^']+)'",sql)[1])
            result=features.loc[features.date<=end].copy()
        return types.SimpleNamespace(df=lambda:result)
    monkeypatch.setitem(sys.modules,'dai',types.SimpleNamespace(query=query))
    mapping={'bar1m':'private_bars','instruments':'private_pool'}
    loader=entry('M001')
    full=loader['main'](mapping,'2024-02-01','2024-02-02')
    assert not full.empty
    assert full.attrs['cpu_model_audit'][0]['trained']
    assert any('price' in sql for sql in audit_queries)
    # All price queries must end before February; no prediction-period label is read.
    for sql in audit_queries:
        if 'AS price' in sql:
            assert "date<TIMESTAMP '2024-02-01 00:00:00'" in sql
    prices.loc[prices.date>=pd.Timestamp('2024-02-01'),'price'] *= 10**8
    features.loc[features.date>pd.Timestamp('2024-02-01 10:00'),'cash'] *= 10**6
    partial=loader['main'](mapping,'2024-02-01 10:00','2024-02-01 10:00')
    pd.testing.assert_frame_equal(partial,full.loc[full.date.eq(pd.Timestamp('2024-02-01 10:00'))].reset_index(drop=True))
