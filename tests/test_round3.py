import ast
import json
from pathlib import Path
import sys
import types

import duckdb
import numpy as np
import pandas as pd
import pytest

from gifp_factor.ensemble import combine_ranks
from test_microstructure import fixture


ROOT = Path(__file__).resolve().parents[1]


def entry(experiment):
    nb = json.loads((ROOT / f"notebooks/candidates/{experiment}/factor.ipynb").read_text(encoding="utf-8"))
    namespace = {"__name__": "competition_loader"}
    for cell in nb["cells"]:
        if cell["cell_type"] == "code":
            exec(compile("".join(cell["source"]), experiment, "exec"), namespace)
    return namespace


def frame(values, names=("A", "B", "C")):
    return pd.DataFrame({"date": pd.Timestamp("2024-01-02 10:00"), "instrument": names, "factor": values})


def test_equal_ranks_cancel_and_constant_component_is_centered():
    a, b = frame([1, 2, 3]), frame([3, 2, 1])
    np.testing.assert_allclose(combine_ranks({"a": a, "b": b}, {"a": 1, "b": 1}).factor, 0)
    constant = frame([7, 7, 7])
    np.testing.assert_allclose(combine_ranks({"a": constant}, {"a": 1}).factor, 0)


def test_available_component_weights_are_renormalized_without_zero_imputation():
    a, b = frame([1, 2, 3]), frame([3, 1], ("A", "C"))
    result = combine_ranks({"a": a, "b": b}, {"a": 1, "b": 1})
    np.testing.assert_allclose(result.factor, [-1 / 24, 0, 1 / 24])
    with pytest.raises(ValueError):
        combine_ranks({"a": a}, {"a": -1})
    with pytest.raises(ValueError):
        combine_ranks({"a": pd.concat([a, a])}, {"a": 1})


def install_query(monkeypatch, bars, pool):
    def query(sql, compression):
        assert compression is False
        with duckdb.connect() as con:
            con.register("private_bars", bars)
            con.register("private_pool", pool)
            result = con.execute(sql).df()
        return types.SimpleNamespace(df=lambda: result)
    monkeypatch.setitem(sys.modules, "dai", types.SimpleNamespace(query=query))


@pytest.mark.parametrize("name,components", [("C001", ["B004", "F007"]), ("C002", ["B004", "F011"]),
                                            ("C003", ["B004", "F007", "F011"])])
def test_standalone_blend_matches_immutable_component_definitions(monkeypatch, name, components):
    bars, pool = fixture()
    other = bars.instrument.eq("600000.SH")
    bars.loc[other, "bid_volume1"] = 100
    bars.loc[other, "bid_num_orders1"] = 30
    bars.loc[other & bars.date.eq(pd.Timestamp("2024-01-02 09:45")), "bid_volume1"] = 500
    install_query(monkeypatch, bars, pool)
    sources = {key: entry(key)["main"]({"bar1m": "private_bars", "instruments": "private_pool"}, "2024-01-02", "2024-01-02") for key in components}
    expected = combine_ranks(sources, dict.fromkeys(components, 1.))
    actual = entry(name)["main"]({"bar1m": "private_bars", "instruments": "private_pool"}, "2024-01-02", "2024-01-02")
    pd.testing.assert_frame_equal(actual, expected)
    assert actual.factor.abs().max() > 0
    # Component ranks at a timestamp depend only on information then available.
    bars.loc[bars.date > pd.Timestamp("2024-01-02 10:00"), "bid_volume1"] = 100000
    changed = entry(name)["main"]({"bar1m": "private_bars", "instruments": "private_pool"}, "2024-01-02", "2024-01-02")
    pd.testing.assert_frame_equal(actual.loc[actual.date <= pd.Timestamp("2024-01-02 10:00")],
                                  changed.loc[changed.date <= pd.Timestamp("2024-01-02 10:00")])


@pytest.mark.parametrize("name,parent,minutes", [("B005", "B004", 90), ("F009", "F007", 15), ("F010", "F007", 90)])
def test_window_ablation_changes_only_declared_time_range(name, parent, minutes):
    nb = json.loads((ROOT / f"notebooks/candidates/{name}/factor.ipynb").read_text(encoding="utf-8"))
    source = "".join(nb["cells"][1]["source"])
    assert len([n for n in ast.parse(source).body if isinstance(n, ast.FunctionDef) and n.name == "main"]) == 1
    candidate, original = entry(name), entry(parent)
    sql = candidate["build_sql"]("bars", "pool", "2024-01-02", "2024-01-02", candidate["FACTOR_KIND"])
    original_sql = original["build_sql"]("bars", "pool", "2024-01-02", "2024-01-02", original["FACTOR_KIND"])
    assert sql.replace(f"INTERVAL '{minutes - 15} minutes' PRECEDING", "INTERVAL '30 minutes' PRECEDING") == original_sql


@pytest.mark.parametrize("name", ["B005", "F009", "F010"])
def test_window_ablation_lunch_reset_and_past_only(monkeypatch, name):
    bars, pool = fixture()
    install_query(monkeypatch, bars, pool)
    original = entry(name)["main"]({"bar1m": "private_bars", "instruments": "private_pool"}, "2024-01-02", "2024-01-02")
    bars.loc[bars.date < pd.Timestamp("2024-01-02 12:00"), "bid_volume1"] = 500
    changed = entry(name)["main"]({"bar1m": "private_bars", "instruments": "private_pool"}, "2024-01-02", "2024-01-02")
    pd.testing.assert_frame_equal(original.loc[original.date.dt.hour >= 13], changed.loc[changed.date.dt.hour >= 13])
