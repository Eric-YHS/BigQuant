"""Hand-calculated same-clock histories, membership gaps and causal prefix checks."""

import hashlib
import json
from pathlib import Path
import sys
import types

import duckdb
import numpy as np
import pandas as pd
import pytest

from gifp_factor.liquidity_context import build_sql
from test_baseline import market


KINDS = ['spread_context_smooth3', 'amount_context_smooth3']


def fixture(count=6):
    days = pd.bdate_range('2024-01-02', periods=count)
    bars, pool = market(days=tuple(days.strftime('%Y-%m-%d')))
    bars['bid_price1'], bars['ask_price1'], bars['amount'] = 9.995, 10.005, 100.
    return bars, pool, days


def calculate(bars, pool, kind, start=None, end=None):
    start = start or pool.date.min().strftime('%Y-%m-%d')
    end = end or pool.date.max().strftime('%Y-%m-%d')
    with duckdb.connect() as connection:
        connection.register('bars', bars)
        connection.register('pool', pool)
        return connection.execute(build_sql('bars', 'pool', start, end, kind)).df()


@pytest.mark.parametrize('kind', KINDS)
def test_warmup_and_current_observation_excluded(kind):
    bars, pool, days = fixture()
    selected = bars.date.dt.normalize().eq(days[-1])
    if kind == KINDS[0]:
        bars.loc[selected, ['bid_price1', 'ask_price1']] = [9.9925, 10.0075]
    else:
        bars.loc[selected, 'amount'] = 150
    result = calculate(bars, pool, kind)
    np.testing.assert_allclose(result.loc[result.date.dt.normalize() < days[-1], 'factor'], 1 / 3)
    np.testing.assert_allclose(result.loc[result.date.dt.normalize() == days[-1], 'factor'], .5)


@pytest.mark.parametrize('amount,expected', [(0, 1 / 6), (10000, 2 / 3), (np.nan, 1 / 3)])
def test_conditioner_bounds_and_missing(amount, expected):
    bars, pool, days = fixture()
    bars.loc[bars.date.dt.normalize().eq(days[-1]), 'amount'] = amount
    result = calculate(bars, pool, KINDS[1])
    np.testing.assert_allclose(result.loc[result.date.dt.normalize() == days[-1], 'factor'], expected)


def test_zero_history_and_missing_pressure():
    bars, pool, _ = fixture()
    bars['amount'] = 0
    np.testing.assert_allclose(calculate(bars, pool, KINDS[1]).factor, 1 / 3)
    bars['bid_volume1'] = 0
    assert calculate(bars, pool, KINDS[1]).factor.isna().all()


def test_twenty_market_sessions_excludes_old_values():
    bars, pool, days = fixture(30)
    bars.loc[bars.date.dt.normalize() <= days[4], 'amount'] = 10000
    bars.loc[bars.date.dt.normalize().eq(days[-1]), 'amount'] = 150
    result = calculate(bars, pool, KINDS[1])
    np.testing.assert_allclose(result.loc[result.date.dt.normalize() == days[-1], 'factor'], .5)


def test_calendar_counts_market_sessions_across_membership_gap():
    bars, pool, days = fixture(30)
    # A leaves after five observations and returns after more than 20 market days.
    removed = pool.instrument.eq('000001.SZ') & pool.date.dt.normalize().between(days[5], days[-2])
    pool = pool.loc[~removed].copy()
    bars.loc[(bars.instrument == '000001.SZ') & (bars.date.dt.normalize() <= days[4]), 'amount'] = 10000
    bars.loc[bars.date.dt.normalize().eq(days[-1]), 'amount'] = 150
    result = calculate(bars, pool, KINDS[1])
    a = result.loc[result.instrument.eq('000001.SZ') & result.date.dt.normalize().eq(days[-1])]
    np.testing.assert_allclose(a.factor, 1 / 3)


@pytest.mark.parametrize('kind', KINDS)
def test_future_closing_and_partial_request(kind):
    bars, pool, days = fixture()
    original = calculate(bars, pool, kind)
    cutoff = days[-1] + pd.Timedelta(hours=10)
    bars.loc[bars.date > cutoff, ['bid_volume1', 'amount']] *= 20
    changed = calculate(bars, pool, kind)
    pd.testing.assert_frame_equal(original.loc[original.date <= cutoff], changed.loc[changed.date <= cutoff])
    bars, pool, days = fixture()
    closing = bars.date.dt.strftime('%H:%M').isin(['11:30', '15:00'])
    bars.loc[closing, ['bid_volume1', 'amount']] *= 20
    pd.testing.assert_frame_equal(original, calculate(bars, pool, kind))
    stamp = str(days[-1].date()) + ' 10:45'
    point = calculate(bars, pool, kind, stamp, stamp)
    pd.testing.assert_frame_equal(point, original.loc[original.date.eq(pd.Timestamp(stamp))].reset_index(drop=True))


@pytest.mark.parametrize('name,kind', zip(['F018', 'F019'], KINDS))
def test_standalone_month_partition_and_stage_mapping(monkeypatch, name, kind):
    bars, pool, days = fixture(30)
    bars.loc[bars.date.dt.normalize().eq(days[-1]), 'amount'] = 150
    def query(sql, compression):
        assert compression is False
        with duckdb.connect() as connection:
            connection.register('stage_bars', bars)
            connection.register('stage_pool', pool)
            result = connection.execute(sql).df()
        return types.SimpleNamespace(df=lambda: result)
    monkeypatch.setitem(sys.modules, 'dai', types.SimpleNamespace(query=query))
    root = Path(__file__).resolve().parents[1]
    nb = json.loads((root / f'notebooks/candidates/{name}/factor.ipynb').read_text(encoding='utf-8'))
    source = ''.join(nb['cells'][1]['source'])
    assert hashlib.sha256(source.encode()).hexdigest() == nb['metadata']['gifp']['source_sha256']
    namespace = {'__name__': 'competition_loader'}
    exec(compile(source, name, 'exec'), namespace)
    actual = namespace['main']({'bar1m': 'stage_bars', 'instruments': 'stage_pool'}, '2024-01-02', str(days[-1].date()))
    expected = calculate(bars, pool, kind)
    expected.factor *= -1
    pd.testing.assert_frame_equal(actual, expected, check_dtype=False)


@pytest.mark.parametrize('name,kind', zip(['F018', 'F019'], KINDS))
def test_literal_history_lookup_handles_long_market_closure(monkeypatch, name, kind):
    days = list(pd.bdate_range('2024-01-02', periods=6)) + list(pd.bdate_range('2024-05-06', periods=6))
    bars, pool = market(days=tuple(day.strftime('%Y-%m-%d') for day in days))
    bars['bid_price1'], bars['ask_price1'], bars['amount'] = 9.995, 10.005, 100.
    bars.loc[bars.date.dt.normalize().eq(days[-1]), 'amount'] = 150
    def query(sql, compression):
        with duckdb.connect() as connection:
            connection.register('bars', bars)
            connection.register('pool', pool)
            result = connection.execute(sql).df()
        return types.SimpleNamespace(df=lambda: result)
    monkeypatch.setitem(sys.modules, 'dai', types.SimpleNamespace(query=query))
    root = Path(__file__).resolve().parents[1]
    nb = json.loads((root / f'notebooks/candidates/{name}/factor.ipynb').read_text(encoding='utf-8'))
    namespace = {'__name__': 'competition_loader'}
    exec(compile(''.join(nb['cells'][1]['source']), name, 'exec'), namespace)
    actual = namespace['main']({'bar1m': 'bars', 'instruments': 'pool'}, '2024-01-02', str(days[-1].date()))
    expected = calculate(bars, pool, kind)
    expected.factor *= -1
    pd.testing.assert_frame_equal(actual, expected, check_dtype=False)
    stamp = str(days[-1].date()) + ' 10:45'
    point = namespace['main']({'bar1m': 'bars', 'instruments': 'pool'}, stamp, stamp)
    pd.testing.assert_frame_equal(point, actual.loc[actual.date.eq(pd.Timestamp(stamp))].reset_index(drop=True))
