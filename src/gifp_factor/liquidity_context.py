"""Condition causal book pressure on past same-clock liquidity observations."""

from .baseline import _bounds, _table, validate_factor
import numpy as np
import pandas as pd


FACTOR_KIND = 'spread_context_smooth3'
MIN_VALID_MINUTES = 5


def build_sql(bar_table, pool_table, start_date, end_date, kind='spread_context_smooth3', min_minutes=5, history_start=None):
    start, end = _bounds(start_date, end_date)
    bar_table, pool_table = _table(bar_table), _table(pool_table)
    if kind not in ('spread_context_smooth3', 'amount_context_smooth3'):
        raise ValueError('Unknown liquidity-context kind')
    if not isinstance(min_minutes, int) or not 1 <= min_minutes <= 15:
        raise ValueError('min_minutes must be between 1 and 15')
    stamp = lambda value: value.strftime('%Y-%m-%d %H:%M:%S.%f')
    if history_start is not None:
        history_start = _bounds(history_start, history_start)[0].normalize()
        if history_start > start.normalize():
            raise ValueError('History must begin no later than the requested day')
    lower = f"TIMESTAMP '{stamp(history_start)}'" if history_start is not None else '(SELECT history_start FROM history_limit)'
    calendar_filter = f" AND date >= TIMESTAMP '{stamp(history_start)}'" if history_start is not None else ''
    fields = ', '.join(f'CAST({side}_volume{i} AS DOUBLE) AS {side[0]}{i}'
                       for side in ('bid', 'ask') for i in (1, 2, 3))
    extra = ', CAST(amount AS DOUBLE) AS cash' if kind == 'amount_context_smooth3' else ''
    observation = '(ap-bp)/((ap+bp)/2.0)' if kind == 'spread_context_smooth3' else 'CASE WHEN isfinite(cash) AND cash >= 0 THEN cash ELSE NULL END'
    return f"""
WITH calendar AS (
    SELECT trading_day, ROW_NUMBER() OVER (ORDER BY trading_day) AS trading_index
    FROM (SELECT DISTINCT CAST(date AS DATE) AS trading_day FROM {pool_table}
          WHERE date<=TIMESTAMP '{stamp(end)}' {calendar_filter})
), history_limit AS (
    SELECT MIN(trading_day) AS history_start FROM calendar
    WHERE trading_index >= (SELECT MIN(trading_index) FROM calendar
                            WHERE trading_day>=CAST(TIMESTAMP '{stamp(start)}' AS DATE))-20
), raw AS (
    SELECT date, instrument, CAST(bid_price1 AS DOUBLE) AS bp, CAST(ask_price1 AS DOUBLE) AS ap,
           {fields} {extra}
    FROM {bar_table}
    WHERE date >= {lower} AND date <= TIMESTAMP '{stamp(end)}'
      AND ((strftime(date,'%H:%M:%S')>'09:30:00' AND strftime(date,'%H:%M:%S')<'11:30:00')
        OR (strftime(date,'%H:%M:%S')>'13:00:00' AND strftime(date,'%H:%M:%S')<'15:00:00'))
      AND bid_price1>0 AND ask_price1>=bid_price1
      AND isfinite(CAST(bid_price1 AS DOUBLE)) AND isfinite(CAST(ask_price1 AS DOUBLE))
), valid AS (
    SELECT date, instrument,
           (b1+b2+b3-a1-a2-a3)/(b1+b2+b3+a1+a2+a3) AS imbalance,
           {observation} AS observation
    FROM raw WHERE b1>0 AND a1>0 AND b2>=0 AND b3>=0 AND a2>=0 AND a3>=0
), aggregated AS (
    SELECT time_bucket(INTERVAL '15 minutes', date - INTERVAL '1 microsecond')
               + INTERVAL '15 minutes' AS date,
           instrument, AVG(imbalance) AS factor,
           CASE WHEN COUNT(observation)>={min_minutes} THEN AVG(observation) ELSE NULL END AS conditioner
    FROM valid GROUP BY 1,2 HAVING COUNT(imbalance)>={min_minutes}
), aligned AS (
    SELECT i.date, i.instrument, a.factor, a.conditioner, c.trading_index
    FROM {pool_table} i LEFT JOIN aggregated a ON i.date=a.date AND i.instrument=a.instrument
    JOIN calendar c ON CAST(i.date AS DATE)=c.trading_day
    WHERE i.date>={lower} AND i.date<=TIMESTAMP '{stamp(end)}'
), states AS (
    SELECT *, AVG(factor) OVER pressure_window AS pressure,
              AVG(conditioner) OVER history_window AS past_conditioner,
              COUNT(conditioner) OVER history_window AS past_count
    FROM aligned
    WINDOW pressure_window AS (PARTITION BY instrument ORDER BY date
                               RANGE BETWEEN INTERVAL '30 minutes' PRECEDING AND CURRENT ROW),
           history_window AS (PARTITION BY instrument, strftime(date,'%H:%M') ORDER BY trading_index
                              RANGE BETWEEN 20 PRECEDING AND 1 PRECEDING)
)
SELECT date, instrument,
       pressure * CASE WHEN past_count>=5 AND past_conditioner>0 AND conditioner>=0
                       THEN LEAST(2.0, GREATEST(0.5, conditioner/past_conditioner)) ELSE 1.0 END AS factor
FROM states WHERE date>=TIMESTAMP '{stamp(start)}' AND date<=TIMESTAMP '{stamp(end)}'
ORDER BY date,instrument
"""


def main(datasources, start_date, end_date):
    import dai

    start, end = _bounds(start_date, end_date)
    bar = _table(datasources['bar1m'])
    pool = _table(datasources.get('instruments', 'cpt_gifp_2026_instruments'))
    parts = []
    cursor = start
    while cursor <= end:
        boundary = cursor.normalize().replace(day=1) + pd.offsets.MonthBegin(1)
        chunk_end = min(end, boundary - pd.Timedelta(microseconds=1))
        stamp = cursor.normalize().strftime('%Y-%m-%d %H:%M:%S.%f')
        history = dai.query(f"SELECT DISTINCT CAST(date AS DATE) AS trading_day FROM {pool} "
                            f"WHERE date < TIMESTAMP '{stamp}' ORDER BY trading_day DESC LIMIT 20",
                            compression=False).df()
        history_start = pd.to_datetime(history.trading_day).min() if not history.empty else cursor.normalize()
        aligned = dai.query(build_sql(bar, pool, cursor, chunk_end, FACTOR_KIND, MIN_VALID_MINUTES,
                                      history_start=history_start), compression=False).df()
        aligned['date'] = pd.to_datetime(aligned.date)
        if not aligned.empty:
            expected = aligned[['date', 'instrument']].copy()
            finite = np.isfinite(pd.to_numeric(aligned.factor, errors='coerce'))
            result = aligned.loc[finite, ['date', 'instrument', 'factor']].copy()
            result['factor'] = result.factor.astype(float)
            validate_factor(result, expected, cursor, chunk_end)
            parts.append(result)
        cursor = boundary
    if not parts:
        raise ValueError('No expected pool rows found')
    return pd.concat(parts, ignore_index=True).sort_values(["date", "instrument"]).reset_index(drop=True)
