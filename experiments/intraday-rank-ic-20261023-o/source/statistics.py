"""Daily inference for retrospective rank-IC diagnostics."""

import numpy as np
import pandas as pd


def daily_rank_ic(factor, labels, min_names=180, min_sections=8):
    merged = factor.merge(labels[["date", "instrument", "return_rate"]],
                          on=["date", "instrument"], validate="one_to_one")
    finite = np.isfinite(merged[["factor", "return_rate"]].to_numpy(dtype=float)).all(axis=1)
    merged = merged.loc[finite].copy()
    ranked = merged.groupby("date", observed=True)[["factor", "return_rate"]].rank(method="average")
    centered = ranked - ranked.groupby(merged.date, observed=True).transform("mean")
    work = pd.DataFrame({"date": merged.date, "xy": centered.factor * centered.return_rate,
                         "xx": centered.factor ** 2, "yy": centered.return_rate ** 2,
                         "names": 1})
    sections = work.groupby("date", observed=True).sum()
    sections["rank_ic"] = sections.xy / np.sqrt(sections.xx * sections.yy)
    sections = sections.loc[(sections.names >= min_names) & np.isfinite(sections.rank_ic), ["rank_ic", "names"]]
    grouped = sections.groupby(sections.index.normalize())
    daily = grouped.rank_ic.agg(["mean", "count"])
    return sections.reset_index(), daily.loc[daily["count"] >= min_sections, "mean"]


def inference(daily, block_length=5, samples=2000, seed=20261023):
    x = np.asarray(daily, dtype=float)
    if x.ndim != 1 or len(x) < 20 or not np.isfinite(x).all():
        raise ValueError("Expected at least 20 finite daily IC observations")
    if block_length < 1 or block_length > len(x) or samples < 100:
        raise ValueError("Invalid bootstrap settings")
    n, average = len(x), float(x.mean())
    centered = x - average
    results = {"days": n, "mean_daily_rank_ic": average, "std_daily_rank_ic": float(x.std(ddof=1)),
               "positive_day_fraction": float((x > 0).mean()),
               "iid_standard_error": float(x.std(ddof=1) / np.sqrt(n))}
    for lags in (5, 10):
        variance = float(centered @ centered / n)
        for lag in range(1, min(lags, n - 1) + 1):
            variance += 2 * (1 - lag / (lags + 1)) * float(centered[lag:] @ centered[:-lag] / n)
        error = float(np.sqrt(max(variance, 0) / n))
        results[f"hac{lags}_standard_error"] = error
        results[f"hac{lags}_ci95"] = [average - 1.96 * error, average + 1.96 * error]
    rng = np.random.default_rng(seed)
    starts = rng.integers(0, n, size=(samples, int(np.ceil(n / block_length))))
    indices = (starts[:, :, None] + np.arange(block_length)[None, None, :]) % n
    bootstrap = x[indices.reshape(samples, -1)[:, :n]].mean(axis=1)
    results.update(bootstrap_block_trading_days=block_length, bootstrap_samples=samples,
                   bootstrap_seed=seed, bootstrap_ci95=np.quantile(bootstrap, [.025, .975]).tolist())
    return results
