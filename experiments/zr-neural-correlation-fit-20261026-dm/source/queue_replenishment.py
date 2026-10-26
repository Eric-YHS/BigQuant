"""Causal three-minute visible-queue recovery inputs for a feature model."""

import datetime as dt
import re

import numpy as np
import pandas as pd

FEATURES = ['signed_recovery15', 'recovery_strength15', 'quote_stable_fraction15']
KEYS = ['date', 'instrument_id']
QUALITY = ['source_minutes', 'valid_triples', 'quote_stable_triples', 'duplicate_source_rows']
SOURCE_FIELDS = ['date', 'instrument_id', 'bid_price1', 'ask_price1', 'bid_volume1', 'ask_volume1']
SECTION_TIMES = ['0945','1000','1015','1030','1045','1100','1115','1130',
                 '1315','1330','1345','1400','1415','1430','1445','1500']


def request_bounds(start_date, end_date):
    first,last = pd.Timestamp(start_date),pd.Timestamp(end_date)
    if pd.isna(first) or pd.isna(last) or first.tzinfo is not None or last.tzinfo is not None:
        raise ValueError('Use finite naive market timestamps')
    if ((isinstance(end_date,dt.date) and not isinstance(end_date,dt.datetime))
            or isinstance(end_date,str) and re.fullmatch(r'\d{4}-\d{2}-\d{2}',end_date)):
        last += pd.Timedelta(days=1)-pd.Timedelta(microseconds=1)
    if first>last:
        raise ValueError('Request start exceeds end')
    return first,last


def build_sql(bar_table, start_date, end_date, min_valid_triples=8):
    """Return slot keys, three features and quality; fetch_features checks duplicates."""
    if not isinstance(bar_table,str) or not re.fullmatch(r'[A-Za-z_][A-Za-z0-9_]*(\.[A-Za-z_][A-Za-z0-9_]*)*',bar_table):
        raise ValueError('Invalid authorized bar table identifier')
    if type(min_valid_triples) is not int or not 1<=min_valid_triples<=15:
        raise ValueError('Minimum valid triples must be an integer from 1 to 15')
    first,last=request_bounds(start_date,end_date)
    stamp=lambda value:value.strftime('%Y-%m-%d %H:%M:%S.%f')
    return f"""WITH raw AS (
 SELECT date,instrument_id,CAST(date AS DATE) AS td,
  CASE WHEN strftime(date,'%H%M')<'1200' THEN 0 ELSE 1 END AS session_id,
  time_bucket(INTERVAL '15 minutes',date-INTERVAL '1 microsecond')+INTERVAL '15 minutes' AS slot,
  CAST(bid_price1 AS DOUBLE) AS bp,CAST(ask_price1 AS DOUBLE) AS ap,
  CAST(bid_volume1 AS DOUBLE) AS b,CAST(ask_volume1 AS DOUBLE) AS a,
  COUNT(*) OVER (PARTITION BY instrument_id,date) AS key_copies
 FROM {bar_table}
 WHERE date>=TIMESTAMP '{stamp(first.normalize())}' AND date<=TIMESTAMP '{stamp(last)}'
  AND date=date_trunc('minute',date)
  AND ((strftime(date,'%H%M') BETWEEN '0931' AND '1129')
    OR (strftime(date,'%H%M') BETWEEN '1301' AND '1459'))
), source_quality AS (
 SELECT slot,instrument_id,COUNT(*) AS source_minutes,
  SUM(CASE WHEN key_copies>1 THEN 1 ELSE 0 END) AS duplicate_source_rows
 FROM raw GROUP BY slot,instrument_id
), valid AS (
 SELECT * FROM raw WHERE bp>0 AND ap>bp AND b>=0 AND a>=0
  AND isfinite(bp) AND isfinite(ap) AND isfinite(b) AND isfinite(a)
), linked AS (
 SELECT *,LAG(date,1) OVER w AS t1,LAG(date,2) OVER w AS t2,
  LAG(bp,1) OVER w AS bp1,LAG(bp,2) OVER w AS bp2,
  LAG(ap,1) OVER w AS ap1,LAG(ap,2) OVER w AS ap2,
  LAG(b,1) OVER w AS b1,LAG(b,2) OVER w AS b2,
  LAG(a,1) OVER w AS a1,LAG(a,2) OVER w AS a2
 FROM valid WINDOW w AS (PARTITION BY instrument_id,td,session_id ORDER BY date)
), triples AS (
 SELECT *,CASE WHEN bp=bp1 AND bp1=bp2 AND ap=ap1 AND ap1=ap2 THEN 1 ELSE 0 END AS stable,
  LEAST(GREATEST(b2-b1,0),GREATEST(b-b1,0))/(b2+a2) AS rb,
  LEAST(GREATEST(a2-a1,0),GREATEST(a-a1,0))/(b2+a2) AS ra
 FROM linked WHERE date-t1=INTERVAL '1 minute' AND t1-t2=INTERVAL '1 minute'
  AND b2+a2>0 AND isfinite(b2+a2)
), aggregated AS (
 SELECT slot,instrument_id,COUNT(*) AS valid_triples,SUM(stable) AS quote_stable_triples,
  AVG(stable*(rb-ra)) AS signed_value,AVG(stable*(rb+ra)) AS strength_value
 FROM triples GROUP BY slot,instrument_id
)
SELECT q.slot AS date,q.instrument_id,
 CASE WHEN g.valid_triples>={min_valid_triples} THEN g.signed_value END AS signed_recovery15,
 CASE WHEN g.valid_triples>={min_valid_triples} THEN g.strength_value END AS recovery_strength15,
 CASE WHEN g.valid_triples>={min_valid_triples} THEN g.quote_stable_triples*1.0/q.source_minutes END AS quote_stable_fraction15,
 q.source_minutes,COALESCE(g.valid_triples,0) AS valid_triples,
 COALESCE(g.quote_stable_triples,0) AS quote_stable_triples,q.duplicate_source_rows
FROM source_quality q LEFT JOIN aggregated g USING(slot,instrument_id)
WHERE q.slot>=TIMESTAMP '{stamp(first)}' AND q.slot<=TIMESTAMP '{stamp(last)}'
 AND strftime(q.slot,'%H%M') IN ({','.join(repr(value) for value in SECTION_TIMES)})
ORDER BY q.slot,q.instrument_id"""


def compute_reference(raw, start_date, end_date, min_valid_triples=8):
    """Independent Pandas reference on synthetic data; no query or row export."""
    # Share only argument validation, not the SQL's feature implementation.
    build_sql('synthetic_bars',start_date,end_date,min_valid_triples)
    first,last=request_bounds(start_date,end_date)
    if not set(SOURCE_FIELDS).issubset(raw.columns):
        raise ValueError('Missing minute quote fields')
    data=raw[SOURCE_FIELDS].copy()
    data['date']=pd.to_datetime(data.date).dt.as_unit('ns')
    if data.date.dt.tz is not None or data.date.isna().any():
        raise ValueError('Minute quotes require naive finite timestamps')
    clock=data.date.dt.strftime('%H%M')
    eligible=(data.date.ge(first.normalize()) & data.date.le(last)
        & data.date.eq(data.date.dt.floor('min'))
        & (clock.between('0931','1129') | clock.between('1301','1459')))
    data=data.loc[eligible].sort_values(['instrument_id','date']).copy()
    for name in SOURCE_FIELDS[2:]:
        data[name]=data[name].astype(float)
    if data.duplicated(['instrument_id','date']).any():
        raise ValueError('Duplicate source instrument and minute')
    if data.empty:
        return pd.DataFrame(columns=KEYS+FEATURES+QUALITY)
    data['slot']=(data.date-pd.Timedelta(microseconds=1)).dt.floor('15min')+pd.Timedelta(minutes=15)
    counts=data.groupby(['slot','instrument_id']).size().rename('source_minutes')
    event_rows=[]
    numeric=data[['bid_price1','ask_price1','bid_volume1','ask_volume1']].to_numpy(dtype=float)
    good=(np.isfinite(numeric).all(axis=1) & (numeric[:,0]>0) & (numeric[:,1]>numeric[:,0])
          & (numeric[:,2]>=0) & (numeric[:,3]>=0))
    valid=data.loc[good].copy()
    valid['td']=valid.date.dt.normalize()
    valid['session_id']=(valid.date.dt.hour>=12).astype(int)
    for _,part in valid.groupby(['instrument_id','td','session_id'],sort=False):
        rows=list(part.itertuples(index=False))
        for i in range(2,len(rows)):
            old,middle,current=rows[i-2:i+1]
            if current.date-middle.date!=pd.Timedelta(minutes=1) or middle.date-old.date!=pd.Timedelta(minutes=1):
                continue
            denominator=float(old.bid_volume1)+float(old.ask_volume1)
            if not np.isfinite(denominator) or denominator<=0:
                continue
            stable=int(old.bid_price1==middle.bid_price1==current.bid_price1
                       and old.ask_price1==middle.ask_price1==current.ask_price1)
            rb=min(max(old.bid_volume1-middle.bid_volume1,0),max(current.bid_volume1-middle.bid_volume1,0))/denominator
            ra=min(max(old.ask_volume1-middle.ask_volume1,0),max(current.ask_volume1-middle.ask_volume1,0))/denominator
            event_rows.append(dict(slot=current.slot,instrument_id=current.instrument_id,
                signed=stable*(rb-ra),strength=stable*(rb+ra),stable=stable))
    result=counts.reset_index()
    if event_rows:
        events=pd.DataFrame(event_rows).groupby(['slot','instrument_id']).agg(
            signed_recovery15=('signed','mean'),recovery_strength15=('strength','mean'),
            valid_triples=('signed','size'),quote_stable_triples=('stable','sum')).reset_index()
        result=result.merge(events,on=['slot','instrument_id'],how='left',validate='one_to_one')
    else:
        for name in FEATURES[:2]+['valid_triples','quote_stable_triples']:
            result[name]=np.nan
    for name in ['valid_triples','quote_stable_triples']:
        result[name]=result[name].fillna(0).astype('int64')
    result['quote_stable_fraction15']=result.quote_stable_triples/result.source_minutes
    result.loc[result.valid_triples<min_valid_triples,FEATURES]=np.nan
    result['duplicate_source_rows']=0
    result=result.rename(columns={'slot':'date'})
    result=result.loc[result.date.between(first,last) & result.date.dt.strftime('%H%M').isin(SECTION_TIMES)]
    return result[KEYS+FEATURES+QUALITY].sort_values(KEYS).reset_index(drop=True)


def validate_features(frame):
    if set(frame)!=set(KEYS+FEATURES+QUALITY):
        raise ValueError('Queue feature query schema differs')
    result=frame[KEYS+FEATURES+QUALITY].copy()
    result['date']=pd.to_datetime(result.date).dt.as_unit('ns')
    if result.date.dt.tz is not None or result.date.isna().any() or result.duplicated(KEYS).any():
        raise ValueError('Queue feature keys must be unique finite naive timestamps')
    if (not result.date.eq(result.date.dt.floor('min')).all()
            or not result.date.dt.strftime('%H%M').isin(SECTION_TIMES).all()):
        raise ValueError('Queue feature dates must be exact legal fifteen-minute sections')
    if result.instrument_id.isna().any() or not pd.api.types.is_integer_dtype(result.instrument_id.dtype):
        raise ValueError('Queue features require integer instrument identifiers')
    for name in QUALITY:
        values=result[name].to_numpy()
        if pd.api.types.is_bool_dtype(values.dtype) or not np.isfinite(values.astype(float)).all() or not np.equal(values,np.floor(values)).all():
            raise ValueError('Queue quality counts must be finite integers')
    if (result.duplicate_source_rows.ne(0).any() or result.source_minutes.lt(1).any()
            or result.source_minutes.gt(15).any() or result.valid_triples.lt(0).any()
            or result.valid_triples.gt(result.source_minutes).any() or result.quote_stable_triples.lt(0).any()
            or result.quote_stable_triples.gt(result.valid_triples).any()):
        raise ValueError('Duplicate source or inconsistent queue observation counts')
    values=result[FEATURES].to_numpy(dtype=float)
    if np.isinf(values).any() or not (np.isnan(values).all(axis=1)|np.isfinite(values).all(axis=1)).all():
        raise ValueError('Queue features require three finite inputs or three explicit missing values')
    good=np.isfinite(values).all(axis=1)
    if ((np.abs(values[good,0])>1+1e-12).any() or (values[good,1]<0).any()
            or (values[good,1]>1+1e-12).any() or (np.abs(values[good,0])>values[good,1]+1e-12).any()
            or (values[good,2]<0).any() or (values[good,2]>1).any()):
        raise ValueError('Queue recovery values leave their mathematical ranges')
    expected=(result.quote_stable_triples/result.source_minutes).to_numpy()
    if not np.allclose(values[good,2],expected[good],rtol=0,atol=1e-12):
        raise ValueError('Quote-stable fraction differs from its registered denominator')
    return result


def fetch_features(datasources,start_date,end_date,query=None,include_quality=False):
    if query is None:
        import dai
        query=dai.query
    first,last=request_bounds(start_date,end_date)
    frame=query(build_sql(datasources['bar1m'],start_date,end_date),
        filters={'date':[str(first.normalize()),str(last)]},compression=True).df()
    result=validate_features(frame)
    if not result.loc[result.valid_triples.lt(8),FEATURES].isna().all().all():
        raise ValueError('The fixed eight-triple threshold was not applied')
    return result if include_quality else result[KEYS+FEATURES]


def join_feature_rows(origins,instrument_ids,features):
    """Strict left alignment returns N×3 in input row order; feature NaNs persist."""
    dates=pd.DatetimeIndex(origins).as_unit('ns')
    ids=np.asarray(instrument_ids)
    if (len(dates)!=len(ids) or dates.tz is not None or dates.hasnans
            or not np.issubdtype(ids.dtype,np.integer) or np.issubdtype(ids.dtype,np.bool_)):
        raise ValueError('Training origin and instrument-id arrays must align')
    if set(features.columns)!=set(KEYS+FEATURES):
        raise ValueError('Strict feature join requires exactly two keys and three feature columns')
    right=features[KEYS+FEATURES].copy()
    right['date']=pd.to_datetime(right.date).dt.as_unit('ns')
    if (right.date.dt.tz is not None or right.date.isna().any() or right.instrument_id.isna().any()
            or not pd.api.types.is_integer_dtype(right.instrument_id.dtype)):
        raise ValueError('Queue feature join keys require naive dates and integer instrument identifiers')
    values=right[FEATURES].to_numpy(dtype=float)
    if np.isinf(values).any() or not (np.isnan(values).all(axis=1)|np.isfinite(values).all(axis=1)).all():
        raise ValueError('Queue feature join preserves complete finite or missing triples')
    if right.duplicated(KEYS).any():
        raise ValueError('Duplicate queue feature key')
    left=pd.DataFrame(dict(date=dates,instrument_id=ids,_row=np.arange(len(ids))))
    if left.duplicated(KEYS).any():
        raise ValueError('Duplicate training origin and instrument key')
    joined=left.merge(right,on=KEYS,how='left',sort=False,validate='one_to_one',indicator=True)
    if not joined['_merge'].eq('both').all():
        raise ValueError('Queue feature cache lacks a requested origin and instrument key')
    return joined.sort_values('_row')[FEATURES].to_numpy(dtype=np.float32)
