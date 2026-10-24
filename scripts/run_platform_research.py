"""Run a small, fixed set of hypotheses inside the GIFP BigQuant environment.

Only dependency information, coverage totals and official evaluation metrics are printed.
"""

import hashlib
import json
import platform
import time
from pathlib import Path


def run():
    from bigmodule import M
    import numpy as np
    import pandas as pd

    notebook = json.loads(Path("baseline_sql.ipynb").read_text(encoding="utf-8"))
    source = notebook["cells"][1]["source"]
    source = "".join(source) if isinstance(source, list) else source
    namespace = {"__name__": "competition_loader"}
    exec(compile(source, "baseline_sql.ipynb", "exec"), namespace)
    dependencies = {"python": platform.python_version(), "pandas": pd.__version__, "numpy": np.__version__}
    print("DEPENDENCIES", json.dumps(dependencies), flush=True)
    # Dates are inside the interval demonstrated by the official demo_sql.
    start, end = "2024-01-01 00:00:00", "2024-02-29 23:59:59"
    for experiment, kind, direction in (
        ("B001", "imbalance3", 1),
        ("F001", "pressure_persistence", 1),
        ("F002", "depth_slope", 1),
        ("B002", "imbalance3", -1),
    ):
        print("EXPERIMENT_START", json.dumps({"id": experiment, "kind": kind, "direction": direction,
              "start": start, "end": end, "source_sha256": hashlib.sha256(source.encode()).hexdigest()}), flush=True)
        namespace["FACTOR_KIND"] = kind
        started = time.perf_counter()
        factor = namespace["main"]({"bar1m": "cpt_gifp_2026_stock_bar1m"}, start, end)
        factor["factor"] *= direction
        counts = factor.groupby("date", observed=True).size()
        print("FACTOR_SUMMARY", json.dumps({"rows": len(factor), "sections": len(counts),
              "min_rows_per_section": int(counts.min()), "compute_seconds": time.perf_counter() - started}), flush=True)
        evaluated = time.perf_counter()
        M.gifp_eval._latest(factor_data=factor, show=False)
        print("EXPERIMENT_END", json.dumps({"id": experiment, "eval_seconds": time.perf_counter() - evaluated}), flush=True)


if __name__ == "__main__":
    run()
