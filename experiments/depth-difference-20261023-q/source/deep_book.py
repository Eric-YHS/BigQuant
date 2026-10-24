"""Depth-four-through-ten imbalance and its difference from near-touch pressure."""

from .baseline import _bounds, _table


def build_sql(bar_table, pool_table, start_date, end_date, kind='far_depth_smooth3', min_minutes=5):
    start, end = _bounds(start_date, end_date)
    bar_table, pool_table = _table(bar_table), _table(pool_table)
    if kind not in ('far_depth_smooth3', 'far_near_difference_smooth3'):
        raise ValueError('Unknown deep-book kind')
    if not isinstance(min_minutes, int) or not 1 <= min_minutes <= 15:
        raise ValueError('min_minutes must be between 1 and 15')
    stamp = lambda value: value.strftime('%Y-%m-%d %H:%M:%S.%f')
    fields = ', '.join(f'CAST({side}_volume{i} AS DOUBLE) AS {side[0]}{i}'
                       for side in ('bid', 'ask') for i in range(1, 11))
    conditions = ' AND '.join(f'{side}{i} {">" if i == 1 else ">="} 0'
                              for side in ('b', 'a') for i in range(1, 11))
    total = lambda side, levels: '(' + '+'.join(f'{side}{i}' for i in levels) + ')'
    near_b, near_a = total('b', range(1, 4)), total('a', range(1, 4))
    far_b, far_a = total('b', range(4, 11)), total('a', range(4, 11))
    far = f'({far_b}-{far_a})/NULLIF({far_b}+{far_a},0)'
    near = f'({near_b}-{near_a})/({near_b}+{near_a})'
    expression = far if kind == 'far_depth_smooth3' else f'({far})-({near})'
    return f"""
WITH raw AS (
    SELECT date, instrument, {fields}
    FROM {bar_table}
    WHERE date >= TIMESTAMP '{stamp(start.normalize())}' AND date <= TIMESTAMP '{stamp(end)}'
      AND ((strftime(date, '%H:%M:%S') > '09:30:00' AND strftime(date, '%H:%M:%S') < '11:30:00')
        OR (strftime(date, '%H:%M:%S') > '13:00:00' AND strftime(date, '%H:%M:%S') < '15:00:00'))
      AND bid_price1 > 0 AND ask_price1 >= bid_price1
      AND isfinite(CAST(bid_price1 AS DOUBLE)) AND isfinite(CAST(ask_price1 AS DOUBLE))
), signals AS (
    SELECT date, instrument, {expression} AS signal FROM raw WHERE {conditions}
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
