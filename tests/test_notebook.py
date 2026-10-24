"""Check that the generated artifact preserves the tested entrypoint."""

import hashlib
from pathlib import Path

import nbformat
import duckdb
import numpy as np
import pytest
import sys
import types

from test_baseline import market


def test_standalone_notebook_matches_source():
    root = Path(__file__).resolve().parents[1]
    notebook = nbformat.read(root / "notebooks/baseline_sql.ipynb", as_version=4)
    nbformat.validate(notebook)
    code = (root / "src/gifp_factor/baseline.py").read_text(encoding="utf-8")
    assert notebook.cells[1].source == code
    assert notebook.metadata.gifp.source_sha256 == hashlib.sha256(code.encode()).hexdigest()
    namespace = {"__name__": "competition_loader"}
    for cell in notebook.cells:
        if cell.cell_type == "code":
            exec(compile(cell.source, "baseline_sql.ipynb", "exec"), namespace)
    assert callable(namespace["main"])


@pytest.mark.parametrize("experiment, expected", [("B002", -1 / 3), ("F002", 0), ("B003", -1 / 3), ("F005", 0), ("B004", -1 / 3), ("F006", 0)])
def test_candidate_entry_matches_research_direction(experiment, expected, monkeypatch):
    root = Path(__file__).resolve().parents[1]
    notebook = nbformat.read(root / f"notebooks/candidates/{experiment}/factor.ipynb", as_version=4)
    bars, pool = market()
    def query(sql, compression):
        with duckdb.connect() as connection:
            connection.register("test_bars", bars)
            connection.register("test_pool", pool)
            result = connection.execute(sql).df()
        return types.SimpleNamespace(df=lambda: result)
    monkeypatch.setitem(sys.modules, "dai", types.SimpleNamespace(query=query))
    namespace = {"__name__": "competition_loader"}
    for cell in notebook.cells:
        if cell.cell_type == "code":
            exec(compile(cell.source, "candidate.ipynb", "exec"), namespace)
    result = namespace["main"]({"bar1m": "test_bars", "instruments": "test_pool"}, "2024-01-02", "2024-01-02")
    np.testing.assert_allclose(result.factor, expected, atol=1e-15)
