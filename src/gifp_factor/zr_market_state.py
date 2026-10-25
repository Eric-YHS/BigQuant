"""Causal raw market-state inputs for a fixed conditional tree model."""

import re

import numpy as np
import pandas as pd


STATE_FIELDS = ['market_breadth_raw', 'market_return_raw']
STATE_TIMES = ['0945','1000','1015','1030','1045','1100','1115','1130',
               '1315','1330','1345','1400','1415','1430','1445','1500']


def market_state_sql(bar1m, instruments='cpt_gifp_2026_instruments'):
    for table in [bar1m, instruments]:
        if not isinstance(table, str) or not re.fullmatch(r'[A-Za-z_][A-Za-z0-9_.]*', table):
            raise ValueError('Invalid authorized market-state table identifier')
    return f"""WITH usable AS (
    SELECT date, instrument_id, CAST(date AS DATE) AS td,
           open AS o, close AS c
    FROM {bar1m}
    WHERE ((strftime(date,'%H%M') BETWEEN '0931' AND '1130')
        OR (strftime(date,'%H%M') BETWEEN '1301' AND '1500'))
      AND strftime(date,'%H%M') NOT IN ('1130','1500')
), first_window AS (
    SELECT td, instrument_id,
           arg_min(o, date) FILTER (WHERE o > 0 AND isfinite(o)) AS day_open
    FROM usable
    WHERE strftime(date,'%H%M') BETWEEN '0931' AND '0945'
    GROUP BY td, instrument_id
), last_available AS (
    SELECT td, instrument_id,
           time_bucket(INTERVAL '15 minutes', date - INTERVAL '1 microsecond')
               + INTERVAL '15 minutes' AS slot,
           arg_max(c, date) FILTER (WHERE c > 0 AND isfinite(c)) AS slot_close
    FROM usable
    GROUP BY td, instrument_id, slot
), returns_at_t AS (
    SELECT s.slot, p.instrument, ln(s.slot_close/o.day_open) AS r
    FROM last_available s
    JOIN first_window o USING (td, instrument_id)
    JOIN all_instruments i USING (instrument_id)
    JOIN {instruments} p ON p.date = s.slot AND p.instrument = i.instrument
    WHERE s.slot_close > 0 AND o.day_open > 0
)
SELECT slot AS date, count(*) AS valid_names,
       avg(CASE WHEN r > 0 THEN 1.0 ELSE 0.0 END) AS market_breadth_raw,
       avg(r) AS market_return_raw
FROM returns_at_t WHERE isfinite(r)
GROUP BY slot ORDER BY slot"""


def validate_market_states(frame, min_names=30):
    if set(frame) != {'date','valid_names',*STATE_FIELDS} or frame.empty:
        raise ValueError('Expected a nonempty market-state table with the fixed schema')
    result = frame[['date','valid_names',*STATE_FIELDS]].copy()
    result['date'] = pd.to_datetime(result.date).dt.as_unit('ns')
    if result.date.dt.tz is not None or result.date.isna().any() or result.date.duplicated().any():
        raise ValueError('Market-state timestamps must be unique naive market times')
    if (not result.date.dt.strftime('%H%M').isin(STATE_TIMES).all()
            or not result.date.dt.second.eq(0).all() or not result.date.dt.microsecond.eq(0).all()
            or not result.date.dt.nanosecond.eq(0).all()):
        raise ValueError('Market-state timestamps must be legal 15-minute sections')
    counts = result.valid_names.to_numpy()
    if (not np.issubdtype(counts.dtype, np.integer) or np.issubdtype(counts.dtype, np.bool_)
            or not ((counts >= min_names) & (counts <= 300)).all()):
        raise ValueError('Market-state pool requires 30 to 300 valid historical constituents')
    values = result[STATE_FIELDS].to_numpy(dtype=np.float64)
    if not np.isfinite(values).all() or not ((values[:,0] >= 0.) & (values[:,0] <= 1.)).all():
        raise ValueError('Market-state inputs must be finite with breadth in [0,1]')
    values = values.astype(np.float32)
    if not np.isfinite(values).all():
        raise ValueError('Market-state values overflow their fixed float32 storage')
    result[STATE_FIELDS] = values
    return result.sort_values('date').reset_index(drop=True)


def align_market_states(frame, origins):
    states = validate_market_states(frame)
    origins = pd.DatetimeIndex(origins).as_unit('ns')
    if origins.tz is not None or origins.hasnans:
        raise ValueError('Training origins require the fixed naive market clock')
    index = pd.DatetimeIndex(states.date).get_indexer(origins)
    if (index < 0).any():
        raise ValueError('Market-state coverage is incomplete for requested origins')
    return states[STATE_FIELDS].to_numpy(dtype=np.float32)[index]


def market_state_quality(frame):
    states = validate_market_states(frame)
    return dict(sections=len(states), start=str(states.date.min()), end=str(states.date.max()),
        min_valid_names=int(states.valid_names.min()), max_valid_names=int(states.valid_names.max()),
        below_180_sections=int(states.valid_names.lt(180).sum()),
        valid_names_histogram={str(int(count)):int(number) for count,number in
            states.valid_names.value_counts().sort_index().items()}, minimum_valid_names=30,
        columns=list(states.columns), feature_names=list(STATE_FIELDS), storage='float32 raw states; no cross-sectional standardization')


def fetch_market_states(datasources, start_date, end_date, query=None):
    start, end = pd.Timestamp(start_date), pd.Timestamp(end_date)
    if end == end.normalize():
        end = end+pd.Timedelta(days=1)-pd.Timedelta(nanoseconds=1)
    if start.tz is not None or end.tz is not None or end < start:
        raise ValueError('Invalid market-state request bounds')
    if query is None:
        import dai
        query = dai.query
    sql = market_state_sql(datasources['bar1m'], datasources.get('instruments','cpt_gifp_2026_instruments'))
    frame = query(sql, filters={'date':[start.normalize().strftime('%Y-%m-%d 00:00:00'),
        end.normalize().strftime('%Y-%m-%d 23:59:59')]}, compression=False).df()
    result = validate_market_states(frame)
    return result.loc[result.date.ge(start) & result.date.le(end)].reset_index(drop=True)
