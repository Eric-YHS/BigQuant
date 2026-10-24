"""Self-contained SQL baseline; embedded verbatim into the submission Notebook."""

import datetime as dt
import re

import numpy as np
import pandas as pd


SECTION_TIMES = (
    "09:45", "10:00", "10:15", "10:30", "10:45", "11:00", "11:15", "11:30",
    "13:15", "13:30", "13:45", "14:00", "14:15", "14:30", "14:45", "15:00",
)
FACTOR_KIND = "imbalance3"
MIN_VALID_MINUTES = 5


def _bounds(start_date, end_date):
    start, end = pd.Timestamp(start_date), pd.Timestamp(end_date)
    if pd.isna(start) or pd.isna(end) or start.tzinfo or end.tzinfo:
        raise ValueError("Dates must be finite, timezone-naive exchange timestamps")
    # Date-only end inputs include the entire requested day; datetime inputs are exact.
    date_only = isinstance(end_date, dt.date) and not isinstance(end_date, dt.datetime)
    if date_only or (isinstance(end_date, str) and re.fullmatch(r"\d{4}-\d{2}-\d{2}", end_date)):
        end += pd.Timedelta(days=1) - pd.Timedelta(microseconds=1)
    if start > end:
        raise ValueError("start_date is later than end_date")
    return start, end


def _table(name):
    # Identifiers originate from the platform mapping, never from arbitrary SQL text.
    if not isinstance(name, str) or not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*(\.[A-Za-z_][A-Za-z0-9_]*)*", name):
        raise ValueError("Unsupported datasource identifier")
    return name


def build_sql(bar_table, pool_table, start_date, end_date, kind="imbalance3", min_minutes=5):
    """Aggregate (t-15min,t] using source timestamps and align the full expected pool."""
    start, end = _bounds(start_date, end_date)
    bar_table, pool_table = _table(bar_table), _table(pool_table)
    if not isinstance(min_minutes, int) or not 1 <= min_minutes <= 15:
        raise ValueError("min_minutes must be between 1 and 15")
    expressions = {
        "imbalance3": "AVG(imbalance3)",
        "pressure_persistence": "AVG(imbalance3) * ABS(AVG(SIGN(imbalance3)))",
        "depth_slope": "AVG(imbalance1 - imbalance3)",
        "imbalance3_smooth3": "AVG(imbalance3)",
        "depth_slope_smooth3": "AVG(imbalance1 - imbalance3)",
    }
    if kind not in expressions:
        raise ValueError("Unknown factor kind")
    stamp = lambda t: t.strftime("%Y-%m-%d %H:%M:%S.%f")
    source_start = start.normalize()
    smooth = kind.endswith("_smooth3")
    pool_start = source_start if smooth else start
    # Full first day is read so a request beginning at 10:00 still sees 09:46..10:00.
    sql = f"""
WITH raw AS (
    SELECT date, instrument,
           CAST(bid_volume1 AS DOUBLE) AS b1,
           CAST(bid_volume2 AS DOUBLE) AS b2,
           CAST(bid_volume3 AS DOUBLE) AS b3,
           CAST(ask_volume1 AS DOUBLE) AS a1,
           CAST(ask_volume2 AS DOUBLE) AS a2,
           CAST(ask_volume3 AS DOUBLE) AS a3
    FROM {bar_table}
    WHERE date >= TIMESTAMP '{stamp(source_start)}'
      AND date <= TIMESTAMP '{stamp(end)}'
      AND ((strftime(date, '%H:%M:%S') > '09:30:00'
            AND strftime(date, '%H:%M:%S') <= '11:30:00')
        OR (strftime(date, '%H:%M:%S') > '13:00:00'
            AND strftime(date, '%H:%M:%S') <= '15:00:00'))
      AND bid_price1 > 0 AND ask_price1 >= bid_price1
      -- Closing Bars can include snapshots after their nominal information time.
      AND strftime(date, '%H:%M:%S') NOT IN ('11:30:00', '15:00:00')
), valid AS (
    SELECT date, instrument,
           (b1+b2+b3-a1-a2-a3) / NULLIF(b1+b2+b3+a1+a2+a3, 0) AS imbalance3,
           (b1-a1) / NULLIF(b1+a1, 0) AS imbalance1
    FROM raw
    WHERE b1 > 0 AND a1 > 0 AND b2 >= 0 AND b3 >= 0 AND a2 >= 0 AND a3 >= 0
), aggregated AS (
    SELECT time_bucket(INTERVAL '15 minutes', date - INTERVAL '1 microsecond')
               + INTERVAL '15 minutes' AS date,
           instrument, {expressions[kind]} AS factor
    FROM valid
    GROUP BY 1, 2
    HAVING COUNT(imbalance3) >= {min_minutes}
)
SELECT i.date, i.instrument, a.factor
FROM {pool_table} i
LEFT JOIN aggregated a ON i.date = a.date AND i.instrument = a.instrument
WHERE i.date >= TIMESTAMP '{stamp(pool_start)}'
  AND i.date <= TIMESTAMP '{stamp(end)}'
ORDER BY i.date, i.instrument
"""
    if smooth:
        # Compute on the complete grid so an absent current book is still a dated row.
        # Three 15-minute bins represent the most recent 45 minutes of book pressure.
        # Clock-time RANGE resets across lunch and overnight; it never borrows a future bin.
        sql = f"""
WITH aligned AS ({sql}), smoothed AS (
    SELECT date, instrument,
           AVG(factor) OVER (
               PARTITION BY instrument ORDER BY date
               RANGE BETWEEN INTERVAL '30 minutes' PRECEDING AND CURRENT ROW
           ) AS factor
    FROM aligned
)
SELECT date, instrument, factor FROM smoothed
WHERE date >= TIMESTAMP '{stamp(start)}' AND date <= TIMESTAMP '{stamp(end)}'
ORDER BY date, instrument
"""
    return sql


def validate_factor(factor, universe, start_date, end_date, max_missing=0.4):
    """Validate against the complete official pool, including entirely missing sections.

    Returns one coverage row per expected section. Raises on invalid output.
    """
    start, end = _bounds(start_date, end_date)
    if list(factor.columns) != ["date", "instrument", "factor"]:
        raise ValueError("Output columns must be date, instrument, factor in this order")
    if list(universe.columns) != ["date", "instrument"] or universe.empty:
        raise ValueError("Expected pool must contain date, instrument and be nonempty")
    if not 0 <= max_missing <= 1:
        raise ValueError("Invalid missing-rate threshold")
    for name, frame in (("factor", factor), ("pool", universe)):
        if not pd.api.types.is_datetime64_any_dtype(frame["date"]):
            raise ValueError(f"{name}: date must have datetime dtype")
        if frame["date"].dt.tz is not None:
            raise ValueError(f"{name}: expected timezone-naive exchange timestamps")
        if frame[["date", "instrument"]].isna().any().any():
            raise ValueError(f"{name}: null key")
        if not frame["instrument"].map(lambda v: isinstance(v, str) and bool(v)).all():
            raise ValueError(f"{name}: instrument must be a nonempty string")
        if frame.duplicated(["date", "instrument"]).any():
            raise ValueError(f"{name}: duplicate key")
        date = frame["date"]
        if ((date < start) | (date > end)).any():
            raise ValueError(f"{name}: timestamp outside requested range")
        if not date.dt.strftime("%H:%M").isin(SECTION_TIMES).all():
            raise ValueError(f"{name}: illegal sample time")
        if not date.eq(date.dt.floor("min")).all():
            raise ValueError(f"{name}: timestamps must be exact minutes")
    if not pd.api.types.is_numeric_dtype(factor["factor"]) or pd.api.types.is_bool_dtype(factor["factor"]):
        raise ValueError("factor must be numeric")
    if not np.isfinite(factor["factor"].to_numpy(dtype=float)).all():
        raise ValueError("factor contains nonfinite values")
    keys = ["date", "instrument"]
    if not factor.merge(universe, on=keys, how="left", indicator=True)["_merge"].eq("both").all():
        raise ValueError("Output contains instruments outside the historical pool")
    aligned = universe.merge(factor, on=keys, how="left", validate="one_to_one")
    coverage = aligned.groupby("date", observed=True)["factor"].agg(expected="size", present="count")
    coverage["missing_rate"] = 1 - coverage["present"] / coverage["expected"]
    if (coverage["missing_rate"] > max_missing + 1e-12).any():
        bad = coverage.loc[coverage["missing_rate"] > max_missing + 1e-12]
        raise ValueError(f"Missing rate exceeds {max_missing:.0%}:\n{bad.head(8)}")
    return coverage.reset_index()


def main(datasources, start_date, end_date):
    """Platform entry. DAI executes all minute-data operations inside BigQuant."""
    import dai

    start, end = _bounds(start_date, end_date)
    bar_table = _table(datasources["bar1m"])
    # Official demo uses this historical pool; allow an injected mapping if supplied.
    pool_table = _table(datasources.get("instruments", "cpt_gifp_2026_instruments"))
    parts = []
    # Monthly partitions return only 15-minute factors, with no cross-partition state.
    cursor = start
    while cursor <= end:
        boundary = cursor.normalize().replace(day=1) + pd.offsets.MonthBegin(1)
        chunk_end = min(end, boundary - pd.Timedelta(microseconds=1))
        sql = build_sql(bar_table, pool_table, cursor, chunk_end, FACTOR_KIND, MIN_VALID_MINUTES)
        # The current platform Arrow/Pandas path rejects uint16 dictionary indices.
        # SQL already reduces the result to 15-minute rows, so use plain strings here.
        aligned = dai.query(sql, compression=False).df()
        aligned["date"] = pd.to_datetime(aligned["date"], errors="raise")
        if not aligned.empty:
            expected = aligned[["date", "instrument"]].copy()
            finite = np.isfinite(pd.to_numeric(aligned["factor"], errors="coerce"))
            result = aligned.loc[finite, ["date", "instrument", "factor"]].copy()
            result["factor"] = result["factor"].astype(float)
            validate_factor(result, expected, cursor, chunk_end)
            parts.append(result)
        cursor = boundary
    if not parts:
        raise ValueError("No expected pool rows found: check dates, permissions and datasource mapping")
    return pd.concat(parts, ignore_index=True).sort_values(["date", "instrument"]).reset_index(drop=True)
