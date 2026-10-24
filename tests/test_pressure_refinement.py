"""Compare the new embedded pressure state with the evaluated B005 reference."""

import json
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
import pytest

from test_baseline import market


def entry(identity):
    path=Path(__file__).resolve().parents[1]/f'notebooks/candidates/{identity}/factor.ipynb'
    namespace={'__name__':'factor_loader'}
    notebook=json.loads(path.read_text(encoding='utf-8'))
    exec(compile(''.join(notebook['cells'][1]['source']),identity,'exec'),namespace)
    return namespace


def pressure(namespace,bars,pool):
    function=namespace.get('_pressure_sql',namespace.get('build_sql'))
    with duckdb.connect() as connection:
        connection.register('bars',bars)
        connection.register('pool',pool)
        return connection.execute(function('bars','pool','2024-01-02','2024-01-02',
                                            'imbalance3_smooth3')).df()


@pytest.mark.parametrize('identity',['M011','M012','M013'])
def test_extended_state_matches_evaluated_ninety_minute_reference(identity):
    bars,pool=market()
    bars['bid_volume1']=100+(bars.date.dt.hour*60+bars.date.dt.minute)%113
    actual=pressure(entry(identity),bars,pool)
    expected=pressure(entry('B005'),bars,pool)
    pd.testing.assert_frame_equal(actual,expected)
    # Lunch resets the clock-based window instead of carrying the morning state.
    first_afternoon=actual.loc[actual.date.dt.strftime('%H:%M').eq('13:15')]
    afternoon_only=pressure(entry(identity),bars.loc[bars.date.dt.hour>=13],pool)
    pd.testing.assert_frame_equal(first_afternoon.reset_index(drop=True),
        afternoon_only.loc[afternoon_only.date.dt.strftime('%H:%M').eq('13:15')].reset_index(drop=True))


@pytest.mark.parametrize('identity',['M011','M012','M013'])
def test_extended_state_excludes_closing_bars_and_future_minutes(identity):
    bars,pool=market()
    expected=pressure(entry(identity),bars,pool)
    bars.loc[bars.date.dt.strftime('%H:%M').isin(['11:30','15:00']),'bid_volume1']=10**9
    pd.testing.assert_frame_equal(pressure(entry(identity),bars,pool),expected)
    cutoff=pd.Timestamp('2024-01-02 10:00')
    bars.loc[bars.date>cutoff,'ask_volume1']=10**9
    actual=pressure(entry(identity),bars,pool)
    pd.testing.assert_frame_equal(actual.loc[actual.date<=cutoff],expected.loc[expected.date<=cutoff])


def test_raw_model_weights_are_unchanged_in_pressure_control():
    original=entry('M008')
    revised=entry('M011')
    for cutoff in ('2022-06-01','2024-06-01','2025-06-01'):
        expected,audit=original['fit_slot_weights'](None,None,None,cutoff)
        actual,repeated=revised['fit_slot_weights'](None,None,None,cutoff)
        np.testing.assert_array_equal(actual,expected)
        assert repeated==audit
