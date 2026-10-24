"""Check the packaged blend against separately loaded immutable parents."""

import hashlib
import json

import pandas as pd

from gifp_factor.ensemble import combine_ranks
from test_deep_book import fixture
from test_round3 import ROOT, entry, install_query


def calculate(monkeypatch, bars, pool):
    install_query(monkeypatch, bars, pool)
    return entry('C004')['main']({'bar1m': 'private_bars', 'instruments': 'private_pool'},
                                 '2024-01-02', '2024-01-02')


def test_blend_matches_separate_frozen_parents(monkeypatch):
    bars, pool = fixture()
    names = bars.instrument.unique()
    bars.loc[bars.instrument.eq(names[0]), 'bid_volume1'] = 450
    bars.loc[bars.instrument.eq(names[1]), 'ask_volume10'] = 1400
    actual = calculate(monkeypatch, bars, pool)
    mapping = {'bar1m': 'private_bars', 'instruments': 'private_pool'}
    parents = {name: entry(name)['main'](mapping, '2024-01-02', '2024-01-02')
               for name in ('B004', 'F017')}
    expected = combine_ranks(parents, dict.fromkeys(parents, 1.))
    pd.testing.assert_frame_equal(actual, expected)
    metadata = json.loads((ROOT / 'notebooks/candidates/C004/factor.ipynb').read_text(encoding='utf-8'))['metadata']['gifp']
    for name in parents:
        assert metadata['component_notebook_sha256'][name] == hashlib.sha256(
            (ROOT / f'notebooks/candidates/{name}/factor.ipynb').read_bytes()).hexdigest()


def test_future_and_closing_changes_do_not_alter_past_predictions(monkeypatch):
    bars, pool = fixture()
    original = calculate(monkeypatch, bars, pool)
    bars.loc[bars.date > pd.Timestamp('2024-01-02 10:00'), 'bid_volume10'] *= 900
    changed = calculate(monkeypatch, bars, pool)
    cutoff = original.date <= pd.Timestamp('2024-01-02 10:00')
    pd.testing.assert_frame_equal(original.loc[cutoff], changed.loc[cutoff])
    bars, pool = fixture()
    bars.loc[bars.date.dt.strftime('%H:%M').isin(['11:30', '15:00']), 'ask_volume2'] = 10**12
    pd.testing.assert_frame_equal(original, calculate(monkeypatch, bars, pool))


def test_lunch_reset_and_partial_request(monkeypatch):
    bars, pool = fixture()
    original = calculate(monkeypatch, bars, pool)
    bars.loc[bars.date.dt.hour < 12, 'bid_volume1'] *= 100
    changed = calculate(monkeypatch, bars, pool)
    pd.testing.assert_frame_equal(original.loc[original.date.dt.hour >= 13],
                                  changed.loc[changed.date.dt.hour >= 13])
    mapping = {'bar1m': 'private_bars', 'instruments': 'private_pool'}
    partial = entry('C004')['main'](mapping, '2024-01-02 14:00', '2024-01-02 14:00')
    pd.testing.assert_frame_equal(partial, changed.loc[changed.date.eq(pd.Timestamp('2024-01-02 14:00'))].reset_index(drop=True))
