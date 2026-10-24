"""Clock-time inference preserves independent daily observations and sparse cells."""

import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from gifp_factor.statistics import inference


spec = importlib.util.spec_from_file_location('intraday', Path(__file__).resolve().parents[1] / 'scripts/run_intraday_diagnostics.py')
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


def test_clock_cells_and_insufficient_days_are_separate():
    days = pd.bdate_range('2024-01-02', periods=30)
    sections = pd.DataFrame([dict(date=day + pd.Timedelta(hours=h), rank_ic=value, names=200)
                             for h, value in [(10, .2), (11, -.1)] for day in days])
    settings = dict(block_trading_days=5, bootstrap_samples=200, seed=1)
    results = module.clock_time_inference(sections, ['10:00', '11:00', '13:00'], inference, settings)
    for result, expected in zip(results[:2], [.2, -.1]):
        assert result['days'] == 30 and result['status'] == 'estimated'
        assert result['inference']['mean_daily_rank_ic'] == pytest.approx(expected)
        np.testing.assert_allclose(result['inference']['bootstrap_ci95'], [expected, expected])
    assert results[2] == dict(time='13:00', days=0, min_names=None, status='insufficient_days')
    with pytest.raises(ValueError, match='unique'):
        module.clock_time_inference(pd.concat([sections, sections]), ['10:00'], inference, settings)
