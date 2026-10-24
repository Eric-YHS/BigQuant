"""Fixed-weight contemporaneous rank combinations of causal component factors."""

import numpy as np
import pandas as pd

from .baseline import _bounds, _table, validate_factor, build_sql as _pressure_sql
from .microstructure import build_sql as _micro_sql


ENSEMBLE_WEIGHTS = {"B004": 1.0, "F007": 1.0, "F011": 1.0}


def combine_ranks(components, weights):
    if set(components) != set(weights) or not components:
        raise ValueError("Components must match the fixed weight specification")
    if any(not np.isfinite(weight) or weight <= 0 for weight in weights.values()):
        raise ValueError("Weights must be finite and positive")
    keys = ["date", "instrument"]
    aligned = None
    for name, frame in components.items():
        if frame.duplicated(keys).any():
            raise ValueError("Duplicate component key")
        if not np.isfinite(frame.factor.to_numpy(dtype=float)).all():
            raise ValueError("Component contains a nonfinite value")
        grouped = frame.groupby("date", observed=True).factor
        counts = grouped.transform("count")
        centered_rank = (grouped.rank(method="average") - (counts + 1) / 2) / counts
        ranked = frame[keys].copy()
        ranked[name] = centered_rank
        aligned = ranked if aligned is None else aligned.merge(ranked, on=keys, how="outer", validate="one_to_one")
    numerator = pd.Series(0., index=aligned.index)
    denominator = pd.Series(0., index=aligned.index)
    for name, weight in weights.items():
        present = aligned[name].notna()
        numerator += aligned[name].fillna(0) * weight
        denominator += present * weight
    aligned["factor"] = numerator / denominator
    return aligned.loc[denominator > 0, [*keys, "factor"]].sort_values(keys).reset_index(drop=True)


def _component(datasources, start_date, end_date, name):
    import dai

    specifications = {"B004": (_pressure_sql, "imbalance3_smooth3"),
                      "F007": (_micro_sql, "quote_flow_smooth3"),
                      "F011": (_micro_sql, "relative_order_size_smooth3")}
    if name not in specifications:
        raise ValueError("Unknown ensemble component")
    sql_builder, kind = specifications[name]
    start, end = _bounds(start_date, end_date)
    bar = _table(datasources["bar1m"])
    pool = _table(datasources.get("instruments", "cpt_gifp_2026_instruments"))
    factors, expected_parts = [], []
    cursor = start
    while cursor <= end:
        boundary = cursor.normalize().replace(day=1) + pd.offsets.MonthBegin(1)
        chunk_end = min(end, boundary - pd.Timedelta(microseconds=1))
        aligned = dai.query(sql_builder(bar, pool, cursor, chunk_end, kind, 5), compression=False).df()
        aligned["date"] = pd.to_datetime(aligned.date)
        if not aligned.empty:
            expected = aligned[["date", "instrument"]].copy()
            finite = np.isfinite(pd.to_numeric(aligned.factor, errors="coerce"))
            factor = aligned.loc[finite, ["date", "instrument", "factor"]].copy()
            factor["factor"] = -factor.factor.astype(float)
            validate_factor(factor, expected, cursor, chunk_end)
            factors.append(factor)
            expected_parts.append(expected)
        cursor = boundary
    if not factors:
        raise ValueError("No expected pool rows found")
    return pd.concat(factors, ignore_index=True), pd.concat(expected_parts, ignore_index=True)


def main(datasources, start_date, end_date):
    components, expected = {}, None
    for name in ENSEMBLE_WEIGHTS:
        components[name], pool = _component(datasources, start_date, end_date, name)
        if expected is not None and not expected.equals(pool):
            raise ValueError("Component queries returned different expected pools")
        expected = pool
    result = combine_ranks(components, ENSEMBLE_WEIGHTS)
    validate_factor(result, expected, start_date, end_date)
    return result
