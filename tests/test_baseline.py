"""Exercise the actual SQL on synthetic data; no competition data is used."""

import sys
import types

import duckdb
import numpy as np
import pandas as pd
import pytest

from gifp_factor.baseline import SECTION_TIMES, _bounds, build_sql, main, validate_factor


def market(days=("2024-01-02",), instruments=("000001.SZ", "600000.SH")):
    rows, pool = [], []
    for day in days:
        for instrument in instruments:
            for section in SECTION_TIMES:
                endpoint = pd.Timestamp(f"{day} {section}")
                pool.append({"date": endpoint, "instrument": instrument})
                for date in pd.date_range(endpoint - pd.Timedelta(minutes=14), endpoint, freq="min"):
                    rows.append({"date": date, "instrument": instrument,
                                 "bid_price1": 10.0, "ask_price1": 10.01,
                                 **{f"bid_volume{i}": 200 for i in range(1, 4)},
                                 **{f"ask_volume{i}": 100 for i in range(1, 4)}})
    return pd.DataFrame(rows), pd.DataFrame(pool)


def calculate(bars, pool, start="2024-01-02", end="2024-01-02", kind="imbalance3"):
    with duckdb.connect() as connection:
        connection.register("bars", bars)
        connection.register("pool", pool)
        return connection.execute(build_sql("bars", "pool", start, end, kind)).df()


def test_sql_sessions_pool_and_formula():
    bars, pool = market()
    junk = bars.iloc[[0]].copy()
    for stamp in ("09:25", "09:30", "12:00", "13:00", "15:01"):
        junk["date"] = pd.Timestamp(f"2024-01-02 {stamp}")
        junk["bid_volume1"] = 10**9
        bars = pd.concat([bars, junk], ignore_index=True)
    # A nonmember has a valid minute series but never enters the output.
    extra = bars.loc[bars.instrument == "000001.SZ"].copy()
    extra["instrument"] = "999999.SH"
    result = calculate(pd.concat([bars, extra]), pool)
    assert len(result) == 32
    np.testing.assert_allclose(result.factor, 1 / 3)
    coverage = validate_factor(result, pool, "2024-01-02", "2024-01-02")
    assert len(coverage) == 16 and coverage.missing_rate.eq(0).all()


def test_right_closed_buckets():
    bars, pool = market(instruments=("000001.SZ",))
    bars.loc[bars.date.eq(pd.Timestamp("2024-01-02 09:45")), "bid_volume1"] = 500
    result = calculate(bars, pool)
    # 09:45 remains in its own interval and cannot affect the next interval.
    assert result.factor.iloc[0] > 1 / 3
    assert result.factor.iloc[1] == pytest.approx(1 / 3)


@pytest.mark.parametrize("kind", ["imbalance3", "pressure_persistence", "depth_slope", "imbalance3_smooth3", "depth_slope_smooth3"])
def test_future_mutation_does_not_change_past(kind):
    bars, pool = market()
    original = calculate(bars, pool, kind=kind)
    cutoff = pd.Timestamp("2024-01-02 10:00")
    bars.loc[bars.date > cutoff, "bid_volume1"] = 1000000
    changed = calculate(bars, pool, kind=kind)
    pd.testing.assert_frame_equal(original.loc[original.date <= cutoff], changed.loc[changed.date <= cutoff])


def test_invalid_books_become_missing_instead_of_zero():
    bars, pool = market()
    first = (bars.instrument == "000001.SZ") & (bars.date <= pd.Timestamp("2024-01-02 09:45"))
    bars.loc[first, "bid_price1"] = 0
    result = calculate(bars, pool)
    assert result.factor.isna().sum() == 1
    with pytest.raises(ValueError, match="Missing rate"):
        validate_factor(result.dropna(), pool, "2024-01-02", "2024-01-02")


def test_whole_missing_section_is_detected():
    bars, pool = market()
    result = calculate(bars, pool)
    result = result.loc[result.date != pd.Timestamp("2024-01-02 13:15")]
    with pytest.raises(ValueError, match="Missing rate"):
        validate_factor(result, pool, "2024-01-02", "2024-01-02")


@pytest.mark.parametrize("bad", ["duplicate", "inf", "time", "nonmember", "extra_column"])
def test_output_contract_rejects_invalid_results(bad):
    bars, pool = market()
    result = calculate(bars, pool)
    if bad == "duplicate":
        result = pd.concat([result, result.iloc[[0]]], ignore_index=True)
    elif bad == "inf":
        result.loc[0, "factor"] = np.inf
    elif bad == "time":
        result.loc[0, "date"] += pd.Timedelta(seconds=1)
    elif bad == "nonmember":
        result.loc[0, "instrument"] = "INVALID.SH"
    else:
        result["unexpected"] = 1
    with pytest.raises(ValueError):
        validate_factor(result, pool, "2024-01-02", "2024-01-02")


def test_exact_40_percent_is_allowed():
    bars, pool = market(instruments=tuple(f"{i:06d}.SZ" for i in range(5)))
    result = calculate(bars, pool)
    kept = result.loc[~result.instrument.isin(["000000.SZ", "000001.SZ"])]
    coverage = validate_factor(kept, pool, "2024-01-02", "2024-01-02")
    np.testing.assert_allclose(coverage.missing_rate, 0.4)


def test_exact_start_still_reads_complete_window():
    bars, pool = market()
    full = calculate(bars, pool)
    clipped = calculate(bars, pool, "2024-01-02 10:00:00", "2024-01-02 10:00:00")
    pd.testing.assert_frame_equal(clipped, full.loc[full.date.eq(pd.Timestamp("2024-01-02 10:00"))].reset_index(drop=True))


def test_main_month_partition_and_injected_stage_table(monkeypatch):
    bars, pool = market(days=("2024-01-31", "2024-02-01"))
    queries = []
    def query(sql, compression):
        assert compression is False
        queries.append(sql)
        with duckdb.connect() as connection:
            connection.register("stage_private_bars", bars)
            connection.register("stage_pool", pool)
            result = connection.execute(sql).df()
        return types.SimpleNamespace(df=lambda: result)
    monkeypatch.setitem(sys.modules, "dai", types.SimpleNamespace(query=query))
    result = main({"bar1m": "stage_private_bars", "instruments": "stage_pool"}, "2024-01-31", "2024-02-01")
    assert len(queries) == 2 and len(result) == 64
    validate_factor(result, pool, "2024-01-31", "2024-02-01")


def test_dates_and_identifiers():
    assert _bounds("2024-01-02", "2024-01-02")[1].hour == 23
    assert _bounds("2024-01-02", "2024-01-02 10:00")[1].hour == 10
    with pytest.raises(ValueError):
        build_sql("bars; SELECT 1", "pool", "2024-01-02", "2024-01-02")
    with pytest.raises(ValueError):
        _bounds("2024-01-03", "2024-01-02")


def test_45minute_pressure_uses_past_observations_during_gap_and_expires():
    bars, pool = market(instruments=("000001.SZ",))
    # A two-bin book outage must be represented by past pressure, rather than zero.
    missing = (bars.date > pd.Timestamp("2024-01-02 10:15")) & (bars.date <= pd.Timestamp("2024-01-02 11:00"))
    bars.loc[missing, "bid_price1"] = 0
    result = calculate(bars, pool, kind="imbalance3_smooth3")
    assert result.loc[result.date.eq(pd.Timestamp("2024-01-02 10:45")), "factor"].iloc[0] == pytest.approx(1 / 3)
    assert result.loc[result.date.eq(pd.Timestamp("2024-01-02 11:00")), "factor"].isna().all()
    # If the afternoon opening has no book, the morning book is too old to enter.
    bars.loc[(bars.date > pd.Timestamp("2024-01-02 13:00")) & (bars.date <= pd.Timestamp("2024-01-02 13:15")), "bid_price1"] = 0
    result = calculate(bars, pool, kind="imbalance3_smooth3")
    assert result.loc[result.date.eq(pd.Timestamp("2024-01-02 13:15")), "factor"].isna().all()


def test_smoothed_exact_start_keeps_past_window():
    bars, pool = market()
    full = calculate(bars, pool, kind="imbalance3_smooth3")
    clipped = calculate(bars, pool, "2024-01-02 10:45", "2024-01-02 10:45", kind="imbalance3_smooth3")
    pd.testing.assert_frame_equal(clipped, full.loc[full.date.eq(pd.Timestamp("2024-01-02 10:45"))].reset_index(drop=True))


@pytest.mark.parametrize("kind", ["imbalance3", "imbalance3_smooth3", "depth_slope_smooth3"])
def test_late_closing_snapshots_cannot_change_factors(kind):
    bars, pool = market()
    baseline = calculate(bars, pool, kind=kind)
    closing = bars.date.dt.strftime("%H:%M").isin(["11:30", "15:00"])
    bars.loc[closing, "bid_volume1"] = 999999999
    changed = calculate(bars, pool, kind=kind)
    pd.testing.assert_frame_equal(baseline, changed)
    assert len(changed) == 32
