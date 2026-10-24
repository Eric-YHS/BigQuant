"""Price-conditioned quote flow and order-size factors on causal minute snapshots."""

from .baseline import _bounds, _table


def build_sql(bar_table, pool_table, start_date, end_date, kind="quote_flow_smooth3", min_minutes=5):
    start, end = _bounds(start_date, end_date)
    bar_table, pool_table = _table(bar_table), _table(pool_table)
    if not isinstance(min_minutes, int) or not 1 <= min_minutes <= 15:
        raise ValueError("min_minutes must be between 1 and 15")
    if kind not in ("quote_flow_smooth3", "relative_order_size_smooth3"):
        raise ValueError("Unknown microstructure factor kind")
    stamp = lambda t: t.strftime("%Y-%m-%d %H:%M:%S.%f")
    source_start = start.normalize()
    if kind == "quote_flow_smooth3":
        fields = """CAST(bid_price1 AS DOUBLE) AS bp, CAST(ask_price1 AS DOUBLE) AS ap,
                    CAST(bid_volume1 AS DOUBLE) AS b, CAST(ask_volume1 AS DOUBLE) AS a"""
        validity = "b > 0 AND a > 0"
        signals = """
linked AS (
    SELECT *, LAG(date) OVER w AS previous_date,
              LAG(bp) OVER w AS previous_bp, LAG(ap) OVER w AS previous_ap,
              LAG(b) OVER w AS previous_b, LAG(a) OVER w AS previous_a
    FROM valid
    WINDOW w AS (PARTITION BY instrument ORDER BY date)
), signals AS (
    SELECT date, instrument,
        ((CASE WHEN bp >= previous_bp THEN b ELSE 0 END)
         - (CASE WHEN bp <= previous_bp THEN previous_b ELSE 0 END)
         - (CASE WHEN ap <= previous_ap THEN a ELSE 0 END)
         + (CASE WHEN ap >= previous_ap THEN previous_a ELSE 0 END))
        / NULLIF((b + a + previous_b + previous_a) / 2.0, 0) AS signal
    FROM linked
    WHERE date - previous_date = INTERVAL '1 minute'
)"""
    else:
        names = [f"{side}_{field}{level}" for side in ("bid", "ask")
                 for field in ("volume", "num_orders") for level in (1, 2, 3)]
        fields = ", ".join(f"CAST({name} AS DOUBLE) AS {name}" for name in names)
        validity = " AND ".join(f"{name} {'>' if name.endswith('1') else '>='} 0" for name in names)
        total = lambda side, field: "(" + "+".join(f"{side}_{field}{i}" for i in (1, 2, 3)) + ")"
        bq, aq, bn, an = total("bid", "volume"), total("ask", "volume"), total("bid", "num_orders"), total("ask", "num_orders")
        signals = f"""
signals AS (
    SELECT date, instrument,
           ({bq} * {an} - {aq} * {bn})
           / NULLIF({bq} * {an} + {aq} * {bn}, 0) AS signal
    FROM valid
)"""
    return f"""
WITH raw AS (
    SELECT date, instrument, {fields}
    FROM {bar_table}
    WHERE date >= TIMESTAMP '{stamp(source_start)}'
      AND date <= TIMESTAMP '{stamp(end)}'
      AND ((strftime(date, '%H:%M:%S') > '09:30:00' AND strftime(date, '%H:%M:%S') < '11:30:00')
        OR (strftime(date, '%H:%M:%S') > '13:00:00' AND strftime(date, '%H:%M:%S') < '15:00:00'))
      AND bid_price1 > 0 AND ask_price1 >= bid_price1
), valid AS (
    SELECT * FROM raw WHERE {validity}
), {signals}, aggregated AS (
    SELECT time_bucket(INTERVAL '15 minutes', date - INTERVAL '1 microsecond')
               + INTERVAL '15 minutes' AS date,
           instrument, AVG(signal) AS factor
    FROM signals
    GROUP BY 1, 2
    HAVING COUNT(signal) >= {min_minutes}
), aligned AS (
    SELECT i.date, i.instrument, a.factor
    FROM {pool_table} i
    LEFT JOIN aggregated a ON i.date = a.date AND i.instrument = a.instrument
    WHERE i.date >= TIMESTAMP '{stamp(source_start)}' AND i.date <= TIMESTAMP '{stamp(end)}'
), smoothed AS (
    SELECT date, instrument, AVG(factor) OVER (
        PARTITION BY instrument ORDER BY date
        RANGE BETWEEN INTERVAL '30 minutes' PRECEDING AND CURRENT ROW
    ) AS factor
    FROM aligned
)
SELECT date, instrument, factor FROM smoothed
WHERE date >= TIMESTAMP '{stamp(start)}' AND date <= TIMESTAMP '{stamp(end)}'
ORDER BY date, instrument
"""
