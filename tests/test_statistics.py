import numpy as np
import pandas as pd
import pytest

from gifp_factor.statistics import daily_rank_ic, inference


def test_rank_ic_pairs_labels_by_stock_and_drops_constant_sections():
    dates = pd.to_datetime(["2024-01-02 09:45", "2024-01-02 10:00", "2024-01-02 10:15"])
    factor = pd.DataFrame([{"date": date, "instrument": str(i), "factor": i if j < 2 else 1}
                           for j, date in enumerate(dates) for i in range(5)])
    labels = pd.DataFrame([{"date": date, "instrument": str(i), "return_rate": i if j == 0 else -i}
                           for j, date in enumerate(dates) for i in range(5)]).sample(frac=1, random_state=2)
    sections, daily = daily_rank_ic(factor, labels, min_names=5, min_sections=2)
    np.testing.assert_allclose(sections.rank_ic, [1, -1])
    assert daily.iloc[0] == pytest.approx(0)
    assert daily_rank_ic(factor, labels, min_names=6, min_sections=1)[1].empty


def test_duplicate_labels_raise():
    frame = pd.DataFrame({"date": pd.to_datetime(["2024-01-02"]), "instrument": ["A"], "factor": [1.]})
    labels = pd.DataFrame({"date": pd.to_datetime(["2024-01-02"] * 2), "instrument": ["A"] * 2, "return_rate": [1., 2.]})
    with pytest.raises(pd.errors.MergeError):
        daily_rank_ic(frame, labels)


def test_constant_daily_series_has_zero_uncertainty():
    result = inference(np.full(100, .125))
    assert result["bootstrap_ci95"] == [.125, .125]
    assert result["hac5_standard_error"] == 0


def test_autocorrelation_increases_hac_uncertainty_and_bootstrap_is_reproducible():
    rng = np.random.default_rng(8)
    series = np.zeros(200)
    for i in range(1, len(series)):
        series[i] = .9 * series[i - 1] + rng.normal(scale=.02)
    result = inference(series)
    assert result["hac5_standard_error"] > result["iid_standard_error"]
    assert inference(series) == result
    with pytest.raises(ValueError):
        inference([1, 2, np.nan])
