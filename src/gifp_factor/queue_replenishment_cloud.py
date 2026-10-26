"""Vectorized queue recovery using authorized minute quotes in the GIFP space."""

import hashlib
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd


BASE_SHA256='58fc9ff48eac12a8c8bb5c42ba36deb3beef21f040f2afdfccc6109f7f0f107f'
_path=Path(__file__).with_name('queue_replenishment.py')
if hashlib.sha256(_path.read_bytes()).hexdigest()!=BASE_SHA256:
    raise ValueError('The registered independent queue-feature definition differs')
_spec=importlib.util.spec_from_file_location('frozen_queue_recovery_definition',_path)
_base=importlib.util.module_from_spec(_spec);_spec.loader.exec_module(_base)
FEATURES,KEYS,QUALITY,SOURCE_FIELDS,SECTION_TIMES=[getattr(_base,name) for name in
    ['FEATURES','KEYS','QUALITY','SOURCE_FIELDS','SECTION_TIMES']]
request_bounds=_base.request_bounds
validate_features=_base.validate_features
join_feature_rows=_base.join_feature_rows


def compute_vectorized(raw,start_date,end_date,min_valid_triples=8):
    _base.build_sql('argument_validation',start_date,end_date,min_valid_triples)
    first,last=request_bounds(start_date,end_date)
    if not set(SOURCE_FIELDS).issubset(raw.columns):
        raise ValueError('Missing authorized minute quote fields')
    data=raw[SOURCE_FIELDS].copy()
    data['date']=pd.to_datetime(data.date).dt.as_unit('ns')
    if data.date.dt.tz is not None or data.date.isna().any():
        raise ValueError('Minute quotes require naive finite timestamps')
    minute=data.date.dt.hour*60+data.date.dt.minute
    eligible=(data.date.ge(first.normalize()) & data.date.le(last)
        & data.date.eq(data.date.dt.floor('min'))
        & (minute.between(571,689)|minute.between(781,899)))
    data=data.loc[eligible].sort_values(['instrument_id','date']).copy()
    for name in SOURCE_FIELDS[2:]:data[name]=data[name].astype(float)
    if data.duplicated(['instrument_id','date']).any():
        raise ValueError('Duplicate source instrument and minute')
    if data.empty:return pd.DataFrame(columns=KEYS+FEATURES+QUALITY)
    data['slot']=(data.date-pd.Timedelta(microseconds=1)).dt.floor('15min')+pd.Timedelta(minutes=15)
    result=data.groupby(['slot','instrument_id']).size().rename('source_minutes').reset_index()
    numeric=data[SOURCE_FIELDS[2:]].to_numpy(dtype=float)
    good=(np.isfinite(numeric).all(axis=1)&(numeric[:,0]>0)&(numeric[:,1]>numeric[:,0])
        &(numeric[:,2]>=0)&(numeric[:,3]>=0))
    valid=data.loc[good].copy();del data,numeric
    valid['td']=valid.date.dt.normalize()
    valid['session_id']=(valid.date.dt.hour>=12).astype(np.int8)
    group=valid.groupby(['instrument_id','td','session_id'],sort=False)
    previous=group[SOURCE_FIELDS[:1]+SOURCE_FIELDS[2:]].shift(1)
    oldest=group[SOURCE_FIELDS[:1]+SOURCE_FIELDS[2:]].shift(2)
    denominator=oldest.bid_volume1+oldest.ask_volume1
    triples=(valid.date.sub(previous.date).eq(pd.Timedelta(minutes=1))
        & previous.date.sub(oldest.date).eq(pd.Timedelta(minutes=1))
        & denominator.gt(0)&np.isfinite(denominator))
    stable=(valid.bid_price1.eq(previous.bid_price1)&previous.bid_price1.eq(oldest.bid_price1)
        &valid.ask_price1.eq(previous.ask_price1)&previous.ask_price1.eq(oldest.ask_price1))
    rb=np.minimum((oldest.bid_volume1-previous.bid_volume1).clip(lower=0),
        (valid.bid_volume1-previous.bid_volume1).clip(lower=0))/denominator
    ra=np.minimum((oldest.ask_volume1-previous.ask_volume1).clip(lower=0),
        (valid.ask_volume1-previous.ask_volume1).clip(lower=0))/denominator
    events=valid.loc[triples,['slot','instrument_id']].copy()
    events['signed']=(stable*(rb-ra)).loc[triples]
    events['strength']=(stable*(rb+ra)).loc[triples]
    events['stable']=stable.loc[triples].astype(np.int64)
    aggregates=events.groupby(['slot','instrument_id']).agg(
        signed_recovery15=('signed','mean'),recovery_strength15=('strength','mean'),
        valid_triples=('signed','size'),quote_stable_triples=('stable','sum')).reset_index()
    result=result.merge(aggregates,on=['slot','instrument_id'],how='left',validate='one_to_one')
    for name in ['valid_triples','quote_stable_triples']:
        result[name]=result[name].fillna(0).astype('int64')
    result['quote_stable_fraction15']=result.quote_stable_triples/result.source_minutes
    result.loc[result.valid_triples<min_valid_triples,FEATURES]=np.nan
    result['duplicate_source_rows']=0
    result=result.rename(columns={'slot':'date'})
    result=result.loc[result.date.between(first,last)&result.date.dt.strftime('%H%M').isin(SECTION_TIMES)]
    return result[KEYS+FEATURES+QUALITY].sort_values(KEYS).reset_index(drop=True)


def fetch_features(datasources,start_date,end_date,query=None,include_quality=False):
    if query is None:
        import dai
        query=dai.query
    first,last=request_bounds(start_date,end_date)
    # Retain the source-identifier checks while using a simple supported query.
    _base.build_sql(datasources['bar1m'],first,last)
    sql='SELECT '+','.join(SOURCE_FIELDS)+' FROM '+datasources['bar1m']
    raw=query(sql,filters={'date':[str(first.normalize()),str(last)]},compression=True).df()
    result=validate_features(compute_vectorized(raw,first,last))
    return result if include_quality else result[KEYS+FEATURES]
