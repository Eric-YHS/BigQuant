"""Evaluate raw daily rank IC inside the authorized space; export annual aggregates."""

import hashlib
import json
import os
from pathlib import Path
import time
from datetime import datetime, timezone


def run():
    import dai
    import pandas as pd
    import psutil
    from factor_statistics import daily_rank_ic, inference
    from run_platform_validation import load_entry, recoverable
    from threadpoolctl import threadpool_limits

    settings = {"min_names": 180, "min_sections_per_day": 8, "block_trading_days": 5,
                "bootstrap_samples": 2000, "seed": 20261023}
    entries = {name: load_entry(Path(f"{name}.ipynb")) for name in ("B004", "F007")}
    result = {"status": "running", "plan_id": "rank-ic-20261023-f", "pid": os.getpid(),
              "process_created": psutil.Process().create_time(),
              "scope": "raw_spearman_ic_before_official_residualization",
              "label_usage": "retrospective_evaluation_only", "settings": settings,
              "notebook_sha256": {key: value[1] for key, value in entries.items()},
              "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
              "statistics_sha256": hashlib.sha256(Path("factor_statistics.py").read_bytes()).hexdigest(), "years": []}
    target = Path("rank_ic_diagnostics.json")
    def save():
        result["updated_at"] = datetime.now(timezone.utc).isoformat()
        target.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    def retry(function):
        attempt = 0
        while True:
            try:
                return function()
            except Exception as error:
                if not recoverable(error):
                    raise
                attempt += 1
                delay = min(30, 2 ** min(attempt, 5))
                print("TRANSIENT_RETRY", type(error).__name__, delay, flush=True)
                time.sleep(delay)
    save()
    try:
        with threadpool_limits(limits=1):
            for year in range(2021, 2026):
                start = f"{year}-01-01 00:00:00"
                end = f"{year}-12-30 23:59:59" if year == 2025 else f"{year}-12-31 23:59:59"
                result.update(current_case=f"LABELS-{year}", phase="labels")
                save()
                labels = retry(lambda: dai.query("SELECT date, instrument, return_rate FROM cpt_gifp_2026_return",
                                   filters={"date": [start, end]}, compression=False).df())
                labels["date"] = pd.to_datetime(labels.date)
                for name, (namespace, digest) in entries.items():
                    result.update(current_case=f"{name}-{year}", phase="factor")
                    save()
                    factor = retry(lambda: namespace["main"]({"bar1m": "cpt_gifp_2026_stock_bar1m"}, start, end))
                    sections, daily = daily_rank_ic(factor, labels, settings["min_names"], settings["min_sections_per_day"])
                    record = dict(year=year, experiment=name, sections=len(sections),
                                  min_names=int(sections.names.min()),
                                  daily_first=str(daily.index.min().date()), daily_last=str(daily.index.max().date()),
                                  inference=inference(daily, settings["block_trading_days"], settings["bootstrap_samples"], settings["seed"]))
                    result["years"].append(record)
                    save()
                    print("YEAR_COMPLETED", json.dumps(record), flush=True)
                    del factor, sections, daily
                del labels
        result["status"] = "complete"
        save()
    except Exception as error:
        result.update(status="failed", error_type=type(error).__name__, error=str(error))
        save()
        raise


if __name__ == "__main__":
    run()
