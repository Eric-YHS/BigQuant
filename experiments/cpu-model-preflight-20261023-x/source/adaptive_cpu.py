"""Monthly causal CPU model trained from matured prices in the injected bars."""

import json

import numpy as np
import pandas as pd

from .baseline import _bounds, _table, validate_factor


FEATURE_COLUMNS = ('pressure1', 'pressure3', 'far_pressure', 'depth_curve',
                   'spread', 'depth', 'cash', 'short_return', 'volatility', 'slot')
MODEL_WEIGHT = 1.0
MIN_TRAINING_ROWS = 50000
MIN_TRAINING_DAYS = 20
MIN_LABEL_NAMES = 180
MODEL_PARAMETERS = dict(loss='squared_error', learning_rate=.05, max_iter=50,
                        max_leaf_nodes=15, min_samples_leaf=1000, l2_regularization=20.,
                        max_bins=63, early_stopping=False, random_state=20261023,
                        categorical_features=None)


def feature_sql(bar_table, pool_table, history_start, end_date):
    start, end = _bounds(history_start, end_date)
    bar, pool = _table(bar_table), _table(pool_table)
    stamp = lambda value: value.strftime('%Y-%m-%d %H:%M:%S.%f')
    fields = ', '.join(f'CAST({side}_volume{i} AS DOUBLE) AS {side[0]}{i}'
                       for side in ('bid', 'ask') for i in range(1, 11))
    near_valid = ' AND '.join(f'{side}{i} {">" if i == 1 else ">="} 0 AND isfinite({side}{i})'
                              for side in ('b', 'a') for i in range(1, 4))
    far_valid = ' AND '.join(f'{side}{i}>=0 AND isfinite({side}{i})'
                             for side in ('b', 'a') for i in range(4, 11))
    total = lambda side, levels: '(' + '+'.join(f'{side}{i}' for i in levels) + ')'
    nb, na = total('b', range(1, 4)), total('a', range(1, 4))
    fb, fa = total('b', range(4, 11)), total('a', range(4, 11))
    return f"""
WITH raw AS (
    SELECT date, instrument, CAST(bid_price1 AS DOUBLE) AS bp,
           CAST(ask_price1 AS DOUBLE) AS ap, CAST(amount AS DOUBLE) AS amount, {fields}
    FROM {bar} WHERE date>=TIMESTAMP '{stamp(start.normalize())}' AND date<=TIMESTAMP '{stamp(end)}'
      AND ((strftime(date,'%H:%M:%S')>'09:30:00' AND strftime(date,'%H:%M:%S')<'11:30:00')
        OR (strftime(date,'%H:%M:%S')>'13:00:00' AND strftime(date,'%H:%M:%S')<'15:00:00'))
      AND bid_price1>0 AND ask_price1>=bid_price1
      AND isfinite(CAST(bid_price1 AS DOUBLE)) AND isfinite(CAST(ask_price1 AS DOUBLE))
), signals AS (
    SELECT date, instrument, (bp+ap)/2 AS mid,
           (b1-a1)/(b1+a1) AS p1, ({nb}-{na})/({nb}+{na}) AS p3,
           CASE WHEN {far_valid} THEN ({fb}-{fa})/NULLIF({fb}+{fa},0) ELSE NULL END AS pf,
           (ap-bp)/((ap+bp)/2) AS spread, ({nb}+{na}) AS depth,
           CASE WHEN amount>=0 AND isfinite(amount) THEN amount ELSE NULL END AS cash
    FROM raw WHERE {near_valid}
), lagged AS (
    SELECT *, LAG(date) OVER w AS prev_date, LAG(mid) OVER w AS prev_mid
    FROM signals WINDOW w AS (PARTITION BY instrument ORDER BY date)
), observations AS (
    SELECT *, CASE WHEN date-prev_date=INTERVAL '1 minute' THEN mid/prev_mid-1 ELSE NULL END AS r1
    FROM lagged
), aggregated AS (
    SELECT time_bucket(INTERVAL '15 minutes', date-INTERVAL '1 microsecond')+INTERVAL '15 minutes' AS date,
           instrument, AVG(p1) AS p1, AVG(p3) AS p3,
           CASE WHEN COUNT(pf)>=5 THEN AVG(pf) ELSE NULL END AS pf,
           AVG(spread) AS spread, AVG(depth) AS depth,
           CASE WHEN COUNT(cash)>=5 THEN AVG(cash) ELSE NULL END AS cash,
           arg_max(mid,date)/arg_min(mid,date)-1 AS short_return,
           CASE WHEN COUNT(r1)>=5 THEN SQRT(AVG(r1*r1)) ELSE NULL END AS volatility
    FROM observations GROUP BY 1,2 HAVING COUNT(p3)>=5
), aligned AS (
    SELECT i.date, i.instrument, a.p1, a.p3, a.pf, a.spread, a.depth, a.cash, a.short_return, a.volatility
    FROM {pool} i LEFT JOIN aggregated a ON i.date=a.date AND i.instrument=a.instrument
    WHERE i.date>=TIMESTAMP '{stamp(start.normalize())}' AND i.date<=TIMESTAMP '{stamp(end)}'
), states AS (
    SELECT date, instrument, AVG(p1) OVER w AS pressure1, AVG(p3) OVER w AS pressure3,
           AVG(pf) OVER w AS far_pressure, spread, depth, cash, short_return, volatility
    FROM aligned WINDOW w AS (PARTITION BY instrument ORDER BY date
                              RANGE BETWEEN INTERVAL '30 minutes' PRECEDING AND CURRENT ROW)
)
SELECT *, far_pressure-pressure3 AS depth_curve FROM states ORDER BY date,instrument
"""


def price_sql(bar_table, history_start, cutoff):
    start, end = _bounds(history_start, cutoff)
    bar = _table(bar_table)
    return f"""SELECT date, instrument, CAST(close AS DOUBLE)*CAST(adjust_factor AS DOUBLE) AS price
FROM {bar} WHERE date>=TIMESTAMP '{start.normalize():%Y-%m-%d %H:%M:%S}'
 AND date<TIMESTAMP '{end:%Y-%m-%d %H:%M:%S}'
 AND strftime(date,'%H:%M') IN ('09:45','10:00','10:15','10:30','10:45','11:00','11:15','11:30',
                              '13:15','13:30','13:45','14:00','14:15','14:30','14:45','15:00')
 AND close>0 AND adjust_factor>0
 AND isfinite(CAST(close AS DOUBLE)) AND isfinite(CAST(adjust_factor AS DOUBLE))
ORDER BY date,instrument"""


def rank_features(frame):
    result = frame.copy()
    minutes = result.date.dt.hour*60 + result.date.dt.minute
    result['slot'] = np.where(minutes<=690, (minutes-585)/15, (minutes-795)/15+8)/15
    for column in FEATURE_COLUMNS:
        if column == 'slot':
            continue
        values = pd.to_numeric(result[column], errors='coerce').replace([np.inf, -np.inf], np.nan)
        grouped = values.groupby(result.date, observed=True)
        count = grouped.transform('count')
        result[column] = (grouped.rank(method='average')-(count+1)/2)/count
    return result


def training_pairs(features, prices, calendar, cutoff):
    cutoff = pd.Timestamp(cutoff)
    if cutoff != cutoff.normalize().replace(day=1):
        raise ValueError('The fitting cutoff must be the start of a month')
    keys = ['date', 'instrument']
    if features.duplicated(keys).any() or prices.duplicated(keys).any():
        raise ValueError('Duplicate feature or price key')
    days = pd.DatetimeIndex(pd.to_datetime(calendar)).normalize().unique().sort_values()
    days = days[days<cutoff]
    day_numbers = pd.Series(np.arange(len(days)), index=days)
    past = prices.loc[prices.date<cutoff, [*keys, 'price']].copy()
    past = past.loc[np.isfinite(past.price) & past.price.gt(0)].copy()
    past['trading_index'] = past.date.dt.normalize().map(day_numbers)
    past['clock'] = past.date.dt.strftime('%H:%M')
    past = past.dropna(subset=['trading_index'])
    origins = features.loc[features.date<cutoff].merge(past, on=keys, how='inner', validate='one_to_one')
    # Match an endpoint backward to the immediately preceding MARKET day.
    # A missing stock observation must never shift its endpoint to a later day.
    ends = past.rename(columns={'date': 'endpoint_date', 'price': 'endpoint_price'})
    ends['trading_index'] = ends.trading_index-1
    paired = origins.merge(ends[['instrument','clock','trading_index','endpoint_date','endpoint_price']],
                           on=['instrument','clock','trading_index'], how='inner', validate='one_to_one')
    paired = paired.loc[paired.endpoint_date.lt(cutoff) & paired.endpoint_date.gt(paired.date)].copy()
    paired['return_value'] = paired.endpoint_price/paired.price-1
    paired = paired.loc[np.isfinite(paired.return_value) & np.isfinite(paired.pressure3)].copy()
    count = paired.groupby('date', observed=True).return_value.transform('count')
    paired = paired.loc[count>=MIN_LABEL_NAMES].copy()
    grouped = paired.groupby('date', observed=True).return_value
    count = grouped.transform('count')
    paired['target'] = (grouped.rank(method='average')-(count+1)/2)/count
    return paired.sort_values(keys).reset_index(drop=True)


def fit_predict_month(features, prices, calendar, cutoff, start, end):
    from sklearn.ensemble import HistGradientBoostingRegressor
    from threadpoolctl import threadpool_limits

    ranked = rank_features(features)
    # Preserve raw pressure for the warmup fallback and output validity.
    ranked['raw_pressure3'] = features.pressure3.to_numpy()
    prediction = ranked.loc[ranked.date.between(start, end) & np.isfinite(ranked.raw_pressure3)].copy()
    train = training_pairs(ranked, prices, calendar, cutoff)
    training_days = train.date.dt.normalize().nunique()
    audit = dict(cutoff=str(cutoff), training_rows=len(train), training_days=training_days,
                 prediction_rows=len(prediction), trained=False)
    prediction['factor'] = -prediction.raw_pressure3
    if len(train)<MIN_TRAINING_ROWS or training_days<MIN_TRAINING_DAYS or prediction.empty:
        return prediction[['date','instrument','factor']], audit
    if train.endpoint_date.max()>=pd.Timestamp(cutoff) or train.date.max()>=pd.Timestamp(cutoff):
        raise ValueError('An immature training observation reached the fit')
    model = HistGradientBoostingRegressor(**MODEL_PARAMETERS)
    with threadpool_limits(limits=1):
        model.fit(train[list(FEATURE_COLUMNS)], train.target)
        scores = model.predict(prediction[list(FEATURE_COLUMNS)])
    if not np.isfinite(scores).all():
        raise ValueError('The trained model returned nonfinite predictions')
    grouped = prediction.groupby('date', observed=True).factor
    count = grouped.transform('count')
    base_rank = (grouped.rank(method='average')-(count+1)/2)/count
    scores = pd.Series(scores, index=prediction.index)
    grouped_scores = scores.groupby(prediction.date, observed=True)
    model_rank = (grouped_scores.rank(method='average')-(count+1)/2)/count
    model_rank = model_rank.where(grouped_scores.transform('nunique')>1, base_rank)
    prediction['factor'] = (1-MODEL_WEIGHT)*base_rank + MODEL_WEIGHT*model_rank
    audit.update(trained=True, latest_origin=str(train.date.max()),
                 latest_endpoint=str(train.endpoint_date.max()), feature_count=len(FEATURE_COLUMNS))
    return prediction[['date','instrument','factor']], audit


def main(datasources, start_date, end_date):
    import dai

    start, end = _bounds(start_date, end_date)
    bar = _table(datasources['bar1m'])
    pool = _table(datasources.get('instruments', 'cpt_gifp_2026_instruments'))
    first_cutoff = start.normalize().replace(day=1)
    initial_history = dai.query(f"SELECT DISTINCT CAST(date AS DATE) AS trading_day FROM {pool} "
                                f"WHERE date<TIMESTAMP '{first_cutoff:%Y-%m-%d %H:%M:%S}' "
                                'ORDER BY trading_day DESC LIMIT 127', compression=False).df()
    first_history = pd.to_datetime(initial_history.trading_day)
    source_start = first_history.min() if not first_history.empty else first_cutoff
    # Materialize causal sampled features once for this request. Each month's
    # fit receives only its own historical window and its requested predictions.
    all_features = dai.query(feature_sql(bar, pool, source_start, end), compression=False).df()
    all_features['date'] = pd.to_datetime(all_features.date)
    parts, audits = [], []
    cursor = start
    while cursor<=end:
        cutoff = cursor.normalize().replace(day=1)
        boundary = cutoff+pd.offsets.MonthBegin(1)
        chunk_end = min(end, boundary-pd.Timedelta(microseconds=1))
        history = dai.query(f"SELECT DISTINCT CAST(date AS DATE) AS trading_day FROM {pool} "
                            f"WHERE date<TIMESTAMP '{cutoff:%Y-%m-%d %H:%M:%S}' "
                            'ORDER BY trading_day DESC LIMIT 127', compression=False).df()
        calendar = pd.to_datetime(history.trading_day).sort_values()
        history_start = calendar.min() if not calendar.empty else cutoff
        features = all_features.loc[all_features.date.between(history_start, chunk_end)].copy()
        prices = dai.query(price_sql(bar, history_start, cutoff), compression=False).df()
        prices['date'] = pd.to_datetime(prices.date)
        expected = features.loc[features.date.between(cursor, chunk_end), ['date','instrument']]
        if not expected.empty:
            result, audit = fit_predict_month(features, prices, calendar, cutoff, cursor, chunk_end)
            validate_factor(result, expected, cursor, chunk_end)
            print('CPU_FACTOR_MONTH '+json.dumps(audit, sort_keys=True))
            parts.append(result)
            audits.append(audit)
        cursor = boundary
    if not parts:
        raise ValueError('No expected pool rows found')
    result = pd.concat(parts, ignore_index=True).sort_values(['date','instrument']).reset_index(drop=True)
    result.attrs['cpu_model_audit'] = audits
    return result
