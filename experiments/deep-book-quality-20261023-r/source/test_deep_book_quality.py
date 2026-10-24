"""The audit distinguishes absent queues from inconsistent positive-queue quotes."""

import importlib.util
from pathlib import Path

import duckdb
import numpy as np

from test_deep_book import fixture


spec = importlib.util.spec_from_file_location('quality', Path(__file__).resolve().parents[1] / 'scripts/run_deep_book_quality.py')
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


def test_deep_price_volume_consistency_counts():
    bars, _ = fixture()
    for i in range(4, 11):
        bars[f'bid_price{i}'] = 10 - i * .01
        bars[f'ask_price{i}'] = 10.01 + i * .01
    # Three distinct inconsistent minute records, plus a legitimate empty level.
    bars.loc[0, 'bid_price4'] = 0
    bars.loc[1, 'ask_price5'] = np.nan
    bars.loc[2, 'bid_price6'] = 11
    bars.loc[3, ['ask_price7', 'ask_volume7']] = 0
    with duckdb.connect() as connection:
        connection.register('bars', bars)
        result = connection.execute(module.quality_sql('bars', 2024)).df().iloc[0]
    assert result.inconsistent_any == 3
    assert result.inconsistent_bid4 == 1 and result.inconsistent_ask5 == 1 and result.inconsistent_bid6 == 1
    assert result.inconsistent_ask7 == 0
