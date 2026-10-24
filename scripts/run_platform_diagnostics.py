"""Summarize candidate similarity inside BigQuant; export aggregate diagnostics."""

import hashlib
import json
from pathlib import Path


def run():
    import numpy as np
    import pandas as pd
    from threadpoolctl import threadpool_limits
    from run_platform_validation import load_entry

    entries = {key: load_entry(Path(f"{key}.ipynb")) for key in ("B004", "F006")}
    summary = {"scope": "raw_factor_cross_sectional_similarity", "notebook_sha256": {
        key: value[1] for key, value in entries.items()}, "years": []}
    with threadpool_limits(limits=1):
        for year in range(2021, 2026):
            end = f"{year}-12-30 23:59:59" if year == 2025 else f"{year}-12-31 23:59:59"
            frames = {key: value[0]["main"]({"bar1m": "cpt_gifp_2026_stock_bar1m"}, f"{year}-01-01", end)
                      .rename(columns={"factor": key}) for key, value in entries.items()}
            merged = frames["B004"].merge(frames["F006"], on=["date", "instrument"], validate="one_to_one")
            group = merged.groupby("date", observed=True)
            centered = merged[["B004", "F006"]] - group[["B004", "F006"]].transform("mean")
            work = pd.DataFrame({"date": merged["date"], "xy": centered.B004 * centered.F006,
                                 "xx": centered.B004 ** 2, "yy": centered.F006 ** 2})
            sums = work.groupby("date", observed=True).sum()
            correlation = (sums.xy / np.sqrt(sums.xx * sums.yy)).replace([np.inf, -np.inf], np.nan).dropna()
            counts = group.size()
            year_summary = {"year": year, "sections": int(len(counts)), "paired_rows": int(len(merged)),
                            "min_paired_rows": int(counts.min()), "correlation_sections": int(len(correlation)),
                            "pearson_mean": float(correlation.mean()), "pearson_median": float(correlation.median()),
                            "pearson_p10": float(correlation.quantile(.1)), "pearson_p90": float(correlation.quantile(.9)),
                            "section_missing_max": float(1 - counts.min() / 300)}
            summary["years"].append(year_summary)
            print("YEAR_COMPLETED", json.dumps(year_summary), flush=True)
            Path("candidate_diagnostics.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    summary["status"] = "complete"
    summary["script_sha256"] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    Path("candidate_diagnostics.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    run()
