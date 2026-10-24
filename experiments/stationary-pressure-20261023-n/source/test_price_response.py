"""Hand-calculated price response, observed-zero and causal boundary cases."""

import ast
import hashlib
import json
from pathlib import Path
import sys
import types

import duckdb
import numpy as np
import pandas as pd
import pytest

from gifp_factor.price_response import build_sql
from test_baseline import market


KINDS = ['impact_followed_flow_smooth3', 'stationary_quote_pressure_smooth3']


def calculate(bars, pool, kind, start='2024-01-02', end='2024-01-02', minimum=5):
    with duckdb.connect() as connection:
        connection.register('bars', bars)
        connection.register('pool', pool)
        return connection.execute(build_sql('bars', 'pool', start, end, kind, minimum)).df()


@pytest.mark.parametrize('bp,ap,b,a,weight', [
    (10.01, 10.02, 200, 100, 1.), (9.99, 10., 200, 100, 1.),
    (10., 10.01, 300, 100, 0.), (10.005, 10.008, 200, 100, 1 / 3),
    (10.01, 10.02, 10000, 100, 1.)])
def test_confirmed_movement_formula_and_clipped_flow(bp, ap, b, a, weight):
    bars, pool = market(instruments=('000001.SZ',))
    bars = bars.loc[bars.date <= pd.Timestamp('2024-01-02 09:32')].copy()
    bars.loc[bars.date.eq(pd.Timestamp('2024-01-02 09:32')),
             ['bid_price1', 'ask_price1', 'bid_volume1', 'ask_volume1']] = bp, ap, b, a
    actual = calculate(bars, pool, KINDS[0], minimum=1).factor.iloc[0]
    assert actual == pytest.approx(((bp + ap) / 20.01 - 1) * weight)


def test_disagreeing_flow_is_an_observed_zero():
    bars, pool = market(instruments=('000001.SZ',))
    bars = bars.loc[bars.date <= pd.Timestamp('2024-01-02 09:32')].copy()
    bars[['bid_price1', 'ask_price1', 'bid_volume1', 'ask_volume1']] = [10., 10.04, 100., 300.]
    bars.loc[bars.date.eq(pd.Timestamp('2024-01-02 09:32')), ['bid_price1', 'ask_price1']] = [10.02, 10.03]
    assert calculate(bars, pool, KINDS[0], minimum=1).factor.iloc[0] == 0


@pytest.mark.parametrize('kind', KINDS)
def test_nonfinite_quotes_are_missing(kind):
    bars, pool = market()
    bars['ask_price1'] = np.inf
    assert calculate(bars, pool, kind).factor.isna().all()


def test_stationary_pressure_zero_for_changed_quotes():
    bars, pool = market(instruments=('000001.SZ',))
    initial = calculate(bars, pool, KINDS[1])
    np.testing.assert_allclose(initial.factor, 1 / 3)
    bars = bars.loc[bars.date <= pd.Timestamp('2024-01-02 09:32')].copy()
    bars.loc[bars.date.eq(pd.Timestamp('2024-01-02 09:32')), ['bid_price1', 'ask_price1']] = [10.01, 10.02]
    assert calculate(bars, pool, KINDS[1], minimum=1).factor.iloc[0] == 0


@pytest.mark.parametrize('kind', KINDS)
def test_missing_and_lunch_or_overnight_are_not_bridged(kind):
    bars, pool = market(days=('2024-01-02', '2024-01-03'))
    sparse = bars.loc[bars.date.dt.strftime('%H:%M').isin(['09:31', '09:33', '11:29', '13:01'])].copy()
    result = calculate(sparse, pool, kind, end='2024-01-03', minimum=1)
    assert result.factor.isna().all()


@pytest.mark.parametrize('kind', KINDS)
def test_future_closing_mutations_and_partial_request(kind):
    bars, pool = market()
    original = calculate(bars, pool, kind)
    cutoff = pd.Timestamp('2024-01-02 10:00')
    bars.loc[bars.date > cutoff, 'bid_volume1'] *= 20
    after = calculate(bars, pool, kind)
    pd.testing.assert_frame_equal(original.loc[original.date <= cutoff], after.loc[after.date <= cutoff])
    bars, pool = market()
    bars.loc[bars.date.dt.strftime('%H:%M').isin(['11:30', '15:00']), 'bid_price1'] = 100000
    pd.testing.assert_frame_equal(original, calculate(bars, pool, kind))
    partial = calculate(bars, pool, kind, start='2024-01-02 10:45', end='2024-01-02 10:45')
    pd.testing.assert_frame_equal(partial, original.loc[original.date.eq(pd.Timestamp('2024-01-02 10:45'))].reset_index(drop=True))


@pytest.mark.parametrize('experiment,kind', zip(['F012', 'F013'], KINDS))
def test_standalone_and_stage_mapping(monkeypatch, experiment, kind):
    bars, pool = market()
    selected = bars.date.dt.minute.eq(40)
    bars.loc[selected, ['bid_price1', 'ask_price1']] += .01
    def query(sql, compression):
        assert compression is False
        with duckdb.connect() as connection:
            connection.register('stage_bars', bars)
            connection.register('stage_pool', pool)
            result = connection.execute(sql).df()
        return types.SimpleNamespace(df=lambda: result)
    monkeypatch.setitem(sys.modules, 'dai', types.SimpleNamespace(query=query))
    root = Path(__file__).resolve().parents[1]
    nb = json.loads((root / f'notebooks/candidates/{experiment}/factor.ipynb').read_text(encoding='utf-8'))
    source = ''.join(nb['cells'][1]['source'])
    assert hashlib.sha256(source.encode()).hexdigest() == nb['metadata']['gifp']['source_sha256']
    assert sum(isinstance(node, ast.FunctionDef) and node.name == 'main' for node in ast.parse(source).body) == 1
    namespace = {'__name__': 'competition_loader'}
    exec(compile(source, experiment, 'exec'), namespace)
    actual = namespace['main']({'bar1m': 'stage_bars', 'instruments': 'stage_pool'}, '2024-01-02', '2024-01-02')
    expected = calculate(bars, pool, kind)
    expected['factor'] *= -1
    pd.testing.assert_frame_equal(actual, expected, check_dtype=False)
