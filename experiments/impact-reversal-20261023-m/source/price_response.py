"""Fixed hypotheses linking contemporaneous quote pressure to price response."""

from .baseline import _bounds, _table


def build_sql(bar_table, pool_table, start_date, end_date, kind="impact_followed_flow_smooth3", min_minutes=5):
    start, end = _bounds(start_date, end_date)
    bar_table, pool_table = _table(bar_table), _table(pool_table)
    if not isinstance(min_minutes, int) or not 1 <= min_minutes <= 15:
        raise ValueError("min_minutes must be between 1 and 15")
    if kind not in ("impact_followed_flow_smooth3", "stationary_quote_pressure_smooth3"):
        raise ValueError("Unknown price-response kind")
    stamp = lambda value: value.strftime("%Y-%m-%d %H:%M:%S.%f")
    extra = ", " + ", ".join(f"CAST({side}_volume{i} AS DOUBLE) AS {side[0]}{i}"
                            for side in ("bid", "ask") for i in (2, 3)) if kind == "stationary_quote_pressure_smooth3" else ""
    validity = "b > 0 AND a > 0 AND isfinite(bp) AND isfinite(ap)"
    if extra:
        validity += " AND b2 >= 0 AND b3 >= 0 AND a2 >= 0 AND a3 >= 0"
    if kind == "impact_followed_flow_smooth3":
        expression = "CASE WHEN mid_return * quote_flow > 0 THEN mid_return * LEAST(ABS(quote_flow), 1.0) ELSE 0.0 END"
    else:
        expression = "CASE WHEN bp = previous_bp AND ap = previous_ap THEN (b+b2+b3-a-a2-a3) / NULLIF(b+b2+b3+a+a2+a3, 0) ELSE 0.0 END"
    return f"""
WITH raw AS (
    SELECT date, instrument, CAST(bid_price1 AS DOUBLE) AS bp, CAST(ask_price1 AS DOUBLE) AS ap,
           CAST(bid_volume1 AS DOUBLE) AS b, CAST(ask_volume1 AS DOUBLE) AS a {extra}
    FROM {bar_table}
    WHERE date >= TIMESTAMP '{stamp(start.normalize())}' AND date <= TIMESTAMP '{stamp(end)}'
      AND ((strftime(date, '%H:%M:%S') > '09:30:00' AND strftime(date, '%H:%M:%S') < '11:30:00')
        OR (strftime(date, '%H:%M:%S') > '13:00:00' AND strftime(date, '%H:%M:%S') < '15:00:00'))
      AND bid_price1 > 0 AND ask_price1 >= bid_price1
), valid AS (
    SELECT * FROM raw WHERE {validity}
), linked AS (
    SELECT *, LAG(date) OVER w AS previous_date,
              LAG(bp) OVER w AS previous_bp, LAG(ap) OVER w AS previous_ap,
              LAG(b) OVER w AS previous_b, LAG(a) OVER w AS previous_a
    FROM valid WINDOW w AS (PARTITION BY instrument ORDER BY date)
), response AS (
    SELECT *, (bp+ap) / (previous_bp+previous_ap) - 1.0 AS mid_return,
        ((CASE WHEN bp >= previous_bp THEN b ELSE 0 END)
         - (CASE WHEN bp <= previous_bp THEN previous_b ELSE 0 END)
         - (CASE WHEN ap <= previous_ap THEN a ELSE 0 END)
         + (CASE WHEN ap >= previous_ap THEN previous_a ELSE 0 END))
        / NULLIF((b+a+previous_b+previous_a)/2.0, 0) AS quote_flow
    FROM linked WHERE date - previous_date = INTERVAL '1 minute'
), signals AS (
    SELECT date, instrument, {expression} AS signal FROM response
), aggregated AS (
    SELECT time_bucket(INTERVAL '15 minutes', date - INTERVAL '1 microsecond')
               + INTERVAL '15 minutes' AS date,
           instrument, AVG(signal) AS factor
    FROM signals GROUP BY 1, 2 HAVING COUNT(signal) >= {min_minutes}
), aligned AS (
    SELECT i.date, i.instrument, a.factor
    FROM {pool_table} i LEFT JOIN aggregated a ON i.date = a.date AND i.instrument = a.instrument
    WHERE i.date >= TIMESTAMP '{stamp(start.normalize())}' AND i.date <= TIMESTAMP '{stamp(end)}'
), smoothed AS (
    SELECT date, instrument, AVG(factor) OVER (
        PARTITION BY instrument ORDER BY date
        RANGE BETWEEN INTERVAL '30 minutes' PRECEDING AND CURRENT ROW
    ) AS factor FROM aligned
)
SELECT date, instrument, factor FROM smoothed
WHERE date >= TIMESTAMP '{stamp(start)}' AND date <= TIMESTAMP '{stamp(end)}'
ORDER BY date, instrument
"""
