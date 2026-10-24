"""Monthly point-in-time regression of the team's short-window signals."""

import json
import warnings

import numpy as np
import pandas as pd

from .baseline import _bounds, _table, validate_factor, build_sql as _pressure_sql
from .slot_features import slot_sql, base_series


FEATURES = ('dev_l5','ret_l1','ret_l3','lastpos','close_pos','vwap_dev','ret_l10','dev_f5',
            'mid_ret','ret_prev','ret_day','ret_1d','sell_r','buy_r','abuy','ofi_n','tdir_avg',
            'tick_a','obi5_last','obi1_last','onoi1','obi10','obi5','obi5_vw','micro','d_obi',
            'd_dep','rv_asym','rskew','rv','hl_range','jump','a_surge','dn_surge','share_l5',
            'max_size_rel','spr','amihud','lnsz','depth_asym','dev_l2','abuy_l5','ofi_l5n',
            'onoi_l5','obi5_l5','im20_last','im50_last','lim50_last')
SLOT_TIMES = ('0945','1000','1015','1030','1045','1100','1115','1130',
              '1315','1330','1345','1400','1415','1430','1445','1500')
PRESSURE_WEIGHT = 0.


def strict_slot_sql(bar):
    query = slot_sql(bar).replace('instrument_id','instrument')
    query = query.replace("BETWEEN '0931' AND '1130'", "BETWEEN '0931' AND '1129'")
    query = query.replace("BETWEEN '1301' AND '1500'", "BETWEEN '1301' AND '1459'")
    # Anchor short-window features to the last legally available minute.
    query = query.replace('SELECT *,\n    lag(c)',
        "SELECT *, CASE WHEN strftime(slot,'%H%M') IN ('1130','1500') "
        "THEN slot-INTERVAL '1 minute' ELSE slot END AS feature_end,\n    lag(c)",1)
    query = query.replace("slot - INTERVAL", "feature_end - INTERVAL")
    query = query.replace('max(h) AS hi', 'arg_max(adj,date) AS current_adj, max(h) AS hi',1)
    return query


def section_zscore(values):
    values = np.asarray(values,dtype=np.float64)
    values = np.where(np.isfinite(values),values,np.nan)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore',RuntimeWarning)
        mean = np.nanmean(values,axis=1,keepdims=True)
        std = np.nanstd(values,axis=1,keepdims=True)
        z = np.clip((values-mean)/np.where(std>0,std,np.nan),-3.,3.)
        mean = np.nanmean(z,axis=1,keepdims=True)
        std = np.nanstd(z,axis=1,keepdims=True)
        z = (z-mean)/np.where(std>0,std,np.nan)
    return np.where(np.isfinite(z),z,0.).astype(np.float32)


class SlotPanel:
    def __init__(self, frame, days):
        self.S = frame
        self.slots = np.asarray([pd.Timestamp(day)+pd.Timedelta(hours=int(s[:2]),minutes=int(s[2:]))
                                 for day in days for s in SLOT_TIMES],dtype='datetime64[ns]')
        self.inst = np.sort(frame.instrument.unique())
        self.T,self.N = len(self.slots),len(self.inst)
        self.ti = np.searchsorted(self.slots,frame.slot.to_numpy(dtype='datetime64[ns]'))
        self.ci = np.searchsorted(self.inst,frame.instrument)
        self._cache = {}
        if not np.array_equal(self.slots[self.ti],frame.slot.to_numpy(dtype='datetime64[ns]')):
            raise ValueError('Unexpected sampled time outside the market grid')

    def mat(self, column, dtype=np.float32):
        key = (column,dtype)
        if key not in self._cache:
            value = np.full((self.T,self.N),np.nan,dtype=dtype)
            value[self.ti,self.ci] = self.S[column].to_numpy(dtype=dtype)
            self._cache[key] = value
        return self._cache[key]


def prepare_slot_features(raw, days):
    raw = raw.loc[(raw.nbar>=5) & raw.c.gt(0) & np.isfinite(raw.c)].copy()
    if raw.duplicated(['slot','instrument']).any():
        raise ValueError('Duplicate sampled market key')
    panel = SlotPanel(raw,days)
    primitives = base_series(panel)
    # Cross-day returns use the contemporaneous adjusted price for each endpoint.
    adjusted = panel.mat('c',np.float64)*panel.mat('current_adj',np.float64)
    for name,lag in [('ret_prev',1),('ret_1d',16)]:
        shifted = np.full_like(adjusted,np.nan)
        shifted[lag:] = adjusted[:-lag]
        with np.errstate(all='ignore'):
            primitives[name] = np.log(adjusted/shifted)
    output = raw[['slot','instrument']].rename(columns={'slot':'date'}).copy()
    for name in FEATURES:
        z = section_zscore(primitives[name])
        output[name] = z[panel.ti,panel.ci]
    output['fallback'] = -output['dev_l5']
    return output.sort_values(['date','instrument']).reset_index(drop=True)


def slot_training_pairs(features, prices, calendar, cutoff, min_names=180):
    cutoff = pd.Timestamp(cutoff)
    if cutoff!=cutoff.normalize().replace(day=1):
        raise ValueError('Fit cutoff must be month start')
    keys = ['date','instrument']
    if features.duplicated(keys).any() or prices.duplicated(keys).any():
        raise ValueError('Duplicate training key')
    days = pd.DatetimeIndex(calendar).normalize().unique().sort_values()
    days = days[days<cutoff]
    number = pd.Series(np.arange(len(days)),index=days)
    past = prices.loc[prices.date.lt(cutoff) & prices.price.gt(0) & np.isfinite(prices.price)].copy()
    past['day_index'] = past.date.dt.normalize().map(number)
    past['clock'] = past.date.dt.strftime('%H%M')
    past = past.dropna(subset=['day_index'])
    origins = features.loc[features.date.lt(cutoff)].merge(past,on=keys,validate='one_to_one')
    endpoints = past.rename(columns={'date':'endpoint_date','price':'endpoint_price'})
    endpoints['day_index'] -= 1
    result = origins.merge(endpoints[['instrument','clock','day_index','endpoint_date','endpoint_price']],
                           on=['instrument','clock','day_index'],validate='one_to_one')
    result = result.loc[result.date.lt(result.endpoint_date) & result.endpoint_date.lt(cutoff)].copy()
    result['return_value'] = result.endpoint_price/result.price-1
    result = result.loc[np.isfinite(result.return_value)].copy()
    count = result.groupby('date').return_value.transform('count')
    return result.loc[count>=min_names].sort_values(keys).reset_index(drop=True)


def fit_slot_weights(features, prices, calendar, cutoff, columns=FEATURES, min_names=180, min_days=20, ridge=50.):
    train = slot_training_pairs(features,prices,calendar,cutoff,min_names)
    weights = np.zeros((16,len(columns)),dtype=np.float64)
    grouped = [[] for _ in SLOT_TIMES]
    eye = np.eye(len(columns))*ridge
    for date,frame in train.groupby('date',sort=True):
        target = section_zscore(frame.return_value.to_numpy()[None,:])[0].astype(float)
        target = np.clip(target,-3.,3.)
        matrix = frame[list(columns)].to_numpy(dtype=np.float64)
        if not np.isfinite(matrix).all():
            raise ValueError('Nonfinite standardized feature')
        beta = np.linalg.solve(matrix.T@matrix+eye,matrix.T@target)
        grouped[SLOT_TIMES.index(date.strftime('%H%M'))].append(beta)
    trained_slots = []
    for slot,betas in enumerate(grouped):
        if len(betas)>=min_days:
            weights[slot] = np.mean(betas,axis=0)
            trained_slots.append(slot)
    audit = dict(cutoff=str(pd.Timestamp(cutoff)),training_rows=len(train),
                 training_days=train.date.dt.normalize().nunique(),trained=bool(trained_slots),
                 trained_slots=trained_slots,feature_count=len(columns),
                 slot_training_sections=[len(value) for value in grouped])
    if len(train):
        audit.update(latest_origin=str(train.date.max()),latest_endpoint=str(train.endpoint_date.max()))
    return weights,audit


def predict_slot_month(features, weights, audit, start, end):
    prediction = features.loc[features.date.between(start,end)].copy()
    slots = prediction.date.dt.strftime('%H%M').map({s:i for i,s in enumerate(SLOT_TIMES)})
    score = np.einsum('ij,ij->i',prediction[list(FEATURES)].to_numpy(dtype=np.float64),weights[slots])
    trained = slots.isin(audit['trained_slots'])
    prediction['factor'] = np.where(trained,score,prediction.fallback)
    return prediction[['date','instrument','factor']]


def mix_pressure(model, pressure, weight):
    if weight==0:
        return model.copy()
    output = None
    for name,frame in [('model',model),('pressure',pressure)]:
        grouped = frame.groupby('date').factor
        count = grouped.transform('count')
        part = frame[['date','instrument']].copy()
        part[name] = (grouped.rank(method='average')-(count+1)/2)/count
        output = part if output is None else output.merge(part,on=['date','instrument'],how='outer',validate='one_to_one')
    available = (1-weight)*output.model.notna()+weight*output.pressure.notna()
    output['factor'] = ((1-weight)*output.model.fillna(0)+weight*output.pressure.fillna(0))/available
    return output.loc[available>0,['date','instrument','factor']]


def slot_price_sql(bar,start,end):
    return f"""SELECT date,instrument,CAST(close*adjust_factor AS DOUBLE) AS price FROM {bar}
WHERE date>=TIMESTAMP '{pd.Timestamp(start):%Y-%m-%d %H:%M:%S}'
AND date<TIMESTAMP '{pd.Timestamp(end):%Y-%m-%d %H:%M:%S}'
AND strftime(date,'%H%M') IN {SLOT_TIMES} AND close>0 AND adjust_factor>0"""


def main(datasources,start_date,end_date):
    import dai
    from threadpoolctl import threadpool_limits

    start,end = _bounds(start_date,end_date)
    def query(sql,first,last):
        bounds=[pd.Timestamp(first).strftime('%Y-%m-%d %H:%M:%S.%f'),
                pd.Timestamp(last).strftime('%Y-%m-%d %H:%M:%S.%f')]
        return dai.query(sql,filters={'date':bounds},compression=False).df()
    bar = _table(datasources['bar1m'])
    pool = _table(datasources.get('instruments','cpt_gifp_2026_instruments'))
    parts,audits = [],[]
    block_start = start
    with threadpool_limits(limits=1):
        while block_start<=end:
            cutoff = block_start.normalize().replace(day=1)
            block_end = min(end,cutoff+pd.DateOffset(months=6)-pd.Timedelta(microseconds=1))
            calendar = query(f"SELECT DISTINCT CAST(date AS DATE) AS day FROM {pool} "
                             f"WHERE date<TIMESTAMP '{cutoff:%Y-%m-%d}' ORDER BY day DESC LIMIT 137",
                             cutoff-pd.Timedelta(days=550),cutoff-pd.Timedelta(microseconds=1))
            history_days = pd.DatetimeIndex(pd.to_datetime(calendar.day)).sort_values()
            raw_start = history_days.min() if len(history_days) else cutoff
            pool_frame = query(f"SELECT date,instrument FROM {pool} WHERE date>=TIMESTAMP '{raw_start:%Y-%m-%d}' "
                               f"AND date<=TIMESTAMP '{block_end:%Y-%m-%d %H:%M:%S.%f}'",raw_start,block_end)
            pool_frame['date'] = pd.to_datetime(pool_frame.date)
            expected = pool_frame.loc[pool_frame.date.between(block_start,block_end),['date','instrument']].copy()
            if expected.empty:
                block_start = block_end+pd.Timedelta(microseconds=1)
                continue
            raw_parts = []
            cursor = raw_start
            while cursor<=block_end:
                boundary = cursor.normalize().replace(day=1)+pd.offsets.MonthBegin(1)
                last = min(block_end,boundary-pd.Timedelta(microseconds=1))
                source = f"(SELECT * FROM {bar} WHERE date>=TIMESTAMP '{cursor:%Y-%m-%d %H:%M:%S.%f}' AND date<=TIMESTAMP '{last:%Y-%m-%d %H:%M:%S.%f}')"
                sql = f"SELECT s.* FROM ({strict_slot_sql(source)}) s JOIN {pool} p ON s.slot=p.date AND s.instrument=p.instrument"
                raw_parts.append(query(sql,cursor,last))
                cursor = boundary
            raw = pd.concat(raw_parts,ignore_index=True)
            raw['slot'] = pd.to_datetime(raw.slot)
            raw['td'] = pd.to_datetime(raw.td)
            raw = raw.loc[raw.slot.dt.strftime('%H%M').isin(SLOT_TIMES)].copy()
            days = pd.DatetimeIndex(pool_frame.date.dt.normalize().unique()).sort_values()
            features = prepare_slot_features(raw,days)
            month = block_start
            while month<=block_end:
                fit_time = month.normalize().replace(day=1)
                last = min(block_end,fit_time+pd.offsets.MonthBegin(1)-pd.Timedelta(microseconds=1))
                preceding = days[days<fit_time][-127:]
                history_start = preceding.min() if len(preceding) else fit_time
                historical = features.loc[features.date.ge(history_start) & features.date.lt(fit_time)]
                prices = query(slot_price_sql(bar,history_start,fit_time),history_start,fit_time-pd.Timedelta(microseconds=1))
                prices['date'] = pd.to_datetime(prices.date)
                weights,audit = fit_slot_weights(historical,prices,preceding,fit_time)
                prediction = predict_slot_month(features,weights,audit,month,last)
                audit['prediction_rows'] = len(prediction)
                audits.append(audit)
                parts.append(prediction)
                print('SLOT_FACTOR_MONTH '+json.dumps(audit,sort_keys=True),flush=True)
                month = last+pd.Timedelta(microseconds=1)
            block_start = block_end+pd.Timedelta(microseconds=1)
    if not parts:
        raise ValueError('No expected evaluation rows')
    result = pd.concat(parts,ignore_index=True)
    if PRESSURE_WEIGHT:
        pressure = query(_pressure_sql(bar,pool,start,end,'imbalance3_smooth3',5),start.normalize(),end)
        pressure['date'] = pd.to_datetime(pressure.date)
        pressure['factor'] = -pressure.factor
        pressure = pressure.loc[np.isfinite(pressure.factor),['date','instrument','factor']]
        result = mix_pressure(result,pressure,PRESSURE_WEIGHT)
    universe = query(f"SELECT date,instrument FROM {pool} WHERE date>=TIMESTAMP '{start:%Y-%m-%d %H:%M:%S.%f}' "
                     f"AND date<=TIMESTAMP '{end:%Y-%m-%d %H:%M:%S.%f}'",start,end)
    universe['date'] = pd.to_datetime(universe.date)
    result = result.sort_values(['date','instrument']).reset_index(drop=True)
    validate_factor(result,universe,start,end)
    result.attrs['slot_model_audit'] = audits
    return result
