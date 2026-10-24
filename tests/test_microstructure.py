"""Check new financial formulas, missing-minute boundaries and standalone entries."""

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

from gifp_factor.microstructure import build_sql
from test_baseline import market


def fixture():
    bars, pool = market()
    for side in ("bid", "ask"):
        for i in (1, 2, 3):
            bars[f"{side}_num_orders{i}"] = 10
    return bars, pool


def calculate(bars, pool, kind, start="2024-01-02", end="2024-01-02", min_minutes=5):
    with duckdb.connect() as con:
        con.register("bars", bars)
        con.register("pool", pool)
        return con.execute(build_sql("bars", "pool", start, end, kind, min_minutes)).df()


@pytest.mark.parametrize("bp,ap,b,a,expected", [
    (10.01, 10.02, 200, 100, 1), (9.99, 10.00, 200, 100, -1),
    (10.00, 10.01, 300, 100, 2 / 7), (9.99, 10.02, 200, 100, -1 / 3),
    (10.005, 10.008, 200, 100, 1 / 3),
])
def test_price_conditioned_quote_flow_formula(bp, ap, b, a, expected):
    bars, pool = fixture()
    bars = bars.loc[(bars.instrument == "000001.SZ") & (bars.date <= pd.Timestamp("2024-01-02 09:32"))].copy()
    bars.loc[bars.date.eq(pd.Timestamp("2024-01-02 09:32")), ["bid_price1", "ask_price1", "bid_volume1", "ask_volume1"]] = [bp, ap, b, a]
    value = calculate(bars, pool, "quote_flow_smooth3", min_minutes=1).factor.iloc[0]
    assert value == pytest.approx(expected)


def test_order_count_removes_volume_imbalance_when_order_size_equal():
    bars, pool = fixture()
    first = calculate(bars, pool, "relative_order_size_smooth3")
    np.testing.assert_allclose(first.factor, 1 / 3)
    for i in (1, 2, 3):
        bars[f"bid_num_orders{i}"] *= 2
    equal_size = calculate(bars, pool, "relative_order_size_smooth3")
    np.testing.assert_allclose(equal_size.factor, 0)


def test_quote_flow_rejects_nonadjacent_and_cross_session_changes():
    bars, pool = fixture()
    before = calculate(bars, pool, "quote_flow_smooth3")
    bars.loc[bars.date.eq(pd.Timestamp("2024-01-02 11:29")), "bid_volume1"] *= 1000
    after = calculate(bars, pool, "quote_flow_smooth3")
    pd.testing.assert_frame_equal(before.loc[before.date.dt.hour >= 13], after.loc[after.date.dt.hour >= 13])
    # No adjacent observations remain, so flow is missing, rather than a bridged change.
    sparse = bars.loc[bars.date.dt.minute.isin([31, 33])]
    result = calculate(sparse, pool, "quote_flow_smooth3")
    assert result.factor.isna().all()


@pytest.mark.parametrize("kind", ["quote_flow_smooth3", "relative_order_size_smooth3"])
def test_future_closing_bars_and_exact_start(kind):
    bars, pool = fixture()
    before = calculate(bars, pool, kind)
    clipped = calculate(bars, pool, kind, "2024-01-02 10:45", "2024-01-02 10:45")
    pd.testing.assert_frame_equal(clipped, before.loc[before.date.eq(pd.Timestamp("2024-01-02 10:45"))].reset_index(drop=True))
    future = bars.date > pd.Timestamp("2024-01-02 10:00")
    bars.loc[future, "bid_volume1"] *= 100
    after = calculate(bars, pool, kind)
    pd.testing.assert_frame_equal(before.loc[before.date <= pd.Timestamp("2024-01-02 10:00")], after.loc[after.date <= pd.Timestamp("2024-01-02 10:00")])
    bars, pool = fixture()
    closing = bars.date.dt.strftime("%H:%M").isin(["11:30", "15:00"])
    bars.loc[closing, "bid_volume1"] = 10**12
    pd.testing.assert_frame_equal(before, calculate(bars, pool, kind))


def test_order_count_missing_is_not_a_fabricated_signal():
    bars, pool = fixture()
    bars["bid_num_orders1"] = 0
    assert calculate(bars, pool, "relative_order_size_smooth3").factor.isna().all()


@pytest.mark.parametrize("experiment,kind,direction", [
    ("F007", "quote_flow_smooth3", -1), ("F008", "relative_order_size_smooth3", 1),
    ("F011", "relative_order_size_smooth3", -1),
])
def test_independent_notebook_entry_and_stage_mapping(monkeypatch, experiment, kind, direction):
    bars, pool = fixture()
    bars.loc[bars.date.eq(pd.Timestamp("2024-01-02 09:45")), "bid_volume1"] *= 2
    def query(sql, compression):
        assert compression is False
        with duckdb.connect() as con:
            con.register("private_stage", bars)
            con.register("private_pool", pool)
            result = con.execute(sql).df()
        return types.SimpleNamespace(df=lambda: result)
    monkeypatch.setitem(sys.modules, "dai", types.SimpleNamespace(query=query))
    root = Path(__file__).resolve().parents[1]
    notebook = json.loads((root / f"notebooks/candidates/{experiment}/factor.ipynb").read_text(encoding="utf-8"))
    source = "".join(notebook["cells"][1]["source"])
    assert hashlib.sha256(source.encode()).hexdigest() == notebook["metadata"]["gifp"]["source_sha256"]
    assert len([node for node in ast.parse(source).body if isinstance(node, ast.FunctionDef) and node.name == "main"]) == 1
    namespace = {"__name__": "competition_loader"}
    exec(compile(source, str(experiment), "exec"), namespace)
    actual = namespace["main"]({"bar1m": "private_stage", "instruments": "private_pool"}, "2024-01-02", "2024-01-02")
    expected = calculate(bars, pool, kind)
    expected["factor"] *= direction
    pd.testing.assert_frame_equal(actual, expected, check_dtype=False)
