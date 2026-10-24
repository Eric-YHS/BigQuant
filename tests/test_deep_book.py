"""Hand-computed depth curves, missing deep queues and independent causal entries."""

import hashlib
import json
from pathlib import Path
import sys
import types

import duckdb
import numpy as np
import pandas as pd
import pytest

from gifp_factor.deep_book import build_sql
from test_baseline import market


KINDS = ['far_depth_smooth3', 'far_near_difference_smooth3']


def fixture():
    bars, pool = market()
    for i in range(4, 11):
        bars[f'bid_volume{i}'] = 300
        bars[f'ask_volume{i}'] = 100
    return bars, pool


def calculate(bars, pool, kind, start='2024-01-02', end='2024-01-02'):
    with duckdb.connect() as connection:
        connection.register('bars', bars)
        connection.register('pool', pool)
        return connection.execute(build_sql('bars', 'pool', start, end, kind)).df()


@pytest.mark.parametrize('kind,expected', [(KINDS[0], .5), (KINDS[1], .5 - 1 / 3)])
def test_hand_computed_deep_curve(kind, expected):
    bars, pool = fixture()
    np.testing.assert_allclose(calculate(bars, pool, kind).factor, expected)
    # Near and far curves coincide when every level has the same relative queues.
    for i in range(4, 11):
        bars[f'bid_volume{i}'] = 200
    result = calculate(bars, pool, kind)
    np.testing.assert_allclose(result.factor, 1 / 3 if kind == KINDS[0] else 0)


@pytest.mark.parametrize('kind', KINDS)
def test_missing_and_one_sided_deep_book(kind):
    bars, pool = fixture()
    for i in range(4, 11):
        bars[f'bid_volume{i}'] = 0
        bars[f'ask_volume{i}'] = 0
    assert calculate(bars, pool, kind).factor.isna().all()
    for i in range(4, 11):
        bars[f'ask_volume{i}'] = 100
    np.testing.assert_allclose(calculate(bars, pool, kind).factor, -1 if kind == KINDS[0] else -1 - 1 / 3)
    bars['bid_volume10'] = -1
    assert calculate(bars, pool, kind).factor.isna().all()


@pytest.mark.parametrize('kind', KINDS)
def test_future_closing_lunch_and_partial_time(kind):
    bars, pool = fixture()
    before = calculate(bars, pool, kind)
    bars.loc[bars.date > pd.Timestamp('2024-01-02 10:00'), 'bid_volume10'] *= 100
    after = calculate(bars, pool, kind)
    cutoff = pd.Timestamp('2024-01-02 10:00')
    pd.testing.assert_frame_equal(before.loc[before.date <= cutoff], after.loc[after.date <= cutoff])
    bars, pool = fixture()
    bars.loc[bars.date.dt.strftime('%H:%M').isin(['11:30', '15:00']), 'bid_volume10'] = 10**12
    pd.testing.assert_frame_equal(before, calculate(bars, pool, kind))
    bars.loc[bars.date.dt.hour < 12, 'bid_volume10'] *= 100
    changed = calculate(bars, pool, kind)
    pd.testing.assert_frame_equal(before.loc[before.date.dt.hour >= 13], changed.loc[changed.date.dt.hour >= 13])
    pd.testing.assert_frame_equal(calculate(bars, pool, kind, '2024-01-02 14:00', '2024-01-02 14:00'),
                                  changed.loc[changed.date.eq(pd.Timestamp('2024-01-02 14:00'))].reset_index(drop=True))


@pytest.mark.parametrize('name,kind,direction', [('F014', KINDS[0], -1), ('F015', KINDS[1], -1),
                                               ('F016', KINDS[0], 1), ('F017', KINDS[1], 1)])
def test_standalone_stage_mapping(monkeypatch, name, kind, direction):
    bars, pool = fixture()
    def query(sql, compression):
        assert compression is False
        with duckdb.connect() as connection:
            connection.register('current_stage', bars)
            connection.register('current_pool', pool)
            frame = connection.execute(sql).df()
        return types.SimpleNamespace(df=lambda: frame)
    monkeypatch.setitem(sys.modules, 'dai', types.SimpleNamespace(query=query))
    root = Path(__file__).resolve().parents[1]
    nb = json.loads((root / f'notebooks/candidates/{name}/factor.ipynb').read_text(encoding='utf-8'))
    source = ''.join(nb['cells'][1]['source'])
    assert hashlib.sha256(source.encode()).hexdigest() == nb['metadata']['gifp']['source_sha256']
    namespace = {'__name__': 'competition_loader'}
    exec(compile(source, name, 'exec'), namespace)
    actual = namespace['main']({'bar1m': 'current_stage', 'instruments': 'current_pool'}, '2024-01-02', '2024-01-02')
    expected = calculate(bars, pool, kind)
    expected.factor *= direction
    pd.testing.assert_frame_equal(actual, expected, check_dtype=False)
