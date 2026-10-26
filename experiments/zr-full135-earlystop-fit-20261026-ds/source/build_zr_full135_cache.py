"""Build keyed full-v3 training arrays inside the authorized GIFP workspace.

Plan: plan_id,script_sha256,start,end,datasources(bar1m,exposure,instruments),
sources(strict,features,audit_helper,causal_trainer: each path/sha256),
cache_directory,smoke(start,end). Run --smoke-only once, then full construction.
Only manifest/state aggregates may leave GIFP; monthly npz and npy rows stay there.
"""

import argparse
import gc
import hashlib
import importlib.util
import json
from pathlib import Path
import re
import warnings

import numpy as np
import pandas as pd


ARRAYS=['x','y','origins','endpoints','risk_dates','instrument_id','instrument','cls5','cls12','cls25']
PRECISION='build_panel3 KEEP64; B float32; zscore float64 ddof0 first clip3 only; X float32 including slot last'
TARGET='CD standardized_target final clip both passes; lag2 dated complete risk controls; PIT origin pool before target'
CLASSIFIERS='per-origin residual y nanpercentile p/100-p; >=hi positive first then <=lo negative; p=5,12,25'


def sha(path):
    digest=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda:stream.read(1024*1024),b''):
            digest.update(block)
    return digest.hexdigest()


def save(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temporary=path.with_suffix(path.suffix+'.tmp')
    temporary.write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    temporary.replace(path)


def load_module(path,name):
    spec=importlib.util.spec_from_file_location(name,path)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    return module


def registered(plan_path):
    plan=json.loads(Path(plan_path).read_text(encoding='utf-8'))
    if sha(__file__)!=plan['script_sha256'] or (plan['start'],plan['end'])!=('2021-01-01','2025-12-31'):
        raise ValueError('Register the fixed full135 cache source and original construction scope')
    if set(plan['sources'])!={'strict','features','audit_helper','causal_trainer'}:
        raise ValueError('Register exactly the audited strict/features/audit/causal dependencies')
    for item in plan['sources'].values():
        if sha(item['path'])!=item['sha256']:
            raise ValueError('Registered full135 dependency differs')
    if (plan['datasources']['exposure']!='cpt_gifp_2026_exposure'
            or plan['datasources']['instruments']!='cpt_gifp_2026_instruments'
            or not re.fullmatch(r'[A-Za-z_][A-Za-z0-9_.]*',plan['datasources']['bar1m'])):
        raise ValueError('Use the registered authorized market/risk/PIT-pool mapping')
    audit=load_module(plan['sources']['audit_helper']['path'],'full135_registered_audit')
    causal=load_module(plan['sources']['causal_trainer']['path'],'full135_registered_causal')
    factory=load_module(plan['sources']['features']['path'],'full135_registered_factory')
    spec=audit.embedded_spec(plan['sources']['strict']['path'])
    names=spec['actual_features']
    if len(names)!=135 or len(set(names))!=135 or 'abuy_l5' in names:
        raise ValueError('Require the exact audited fixed135 feature catalogue')
    context=dict(plan_id=plan['plan_id'],plan_sha256=sha(plan_path),script_sha256=plan['script_sha256'],
        sources=plan['sources'],datasources=plan['datasources'],start=plan['start'],end=plan['end'],
        features=names,features_sha256=hashlib.sha256(json.dumps(names,separators=(',',':')).encode()).hexdigest(),
        feature_precision=PRECISION,target=TARGET,classifier_labels=CLASSIFIERS,
        exposure_lag_market_days=2,feature_pool='raw observed source universe',
        target_pool='official PIT pool at origin',warmup_calendar_days=60)
    cache=Path(plan['cache_directory']);cache.mkdir(parents=True,exist_ok=True)
    manifest_path=cache/'manifest.json'
    manifest=json.loads(manifest_path.read_text(encoding='utf-8')) if manifest_path.exists() else dict(
        context=context,status='building',months=[],files={},smoke=None)
    if manifest['context']!=context:
        raise ValueError('Cache context differs; allocate a new experiment/cache directory')
    return plan,audit,causal,factory,spec,cache,manifest


def keyed_hash(origins,instrument_ids):
    origins=np.asarray(origins,dtype='datetime64[ns]')
    instrument_ids=np.asarray(instrument_ids)
    if instrument_ids.shape!=origins.shape or np.isnat(origins).any() or instrument_ids.dtype.kind not in 'iu':
        raise ValueError('Explicit finite origin/integer instrument keys required')
    keys=np.empty(len(origins),dtype=[('origin','<i8'),('instrument_id','<i8')])
    keys['origin']=origins.astype(np.int64);keys['instrument_id']=instrument_ids.astype(np.int64)
    if pd.MultiIndex.from_arrays([origins,instrument_ids]).has_duplicates:
        raise ValueError('Duplicate training origin/instrument ID')
    return hashlib.sha256(keys.tobytes()).hexdigest()


def pool_mask(pool,grid,instruments,target_rows):
    if not {'date','instrument'}<=set(pool) or pool.empty:
        raise ValueError('Official historical pool keys are unavailable')
    pool=pool[['date','instrument']].copy()
    pool['date']=pd.to_datetime(pool.date).dt.as_unit('ns');pool['instrument']=pool.instrument.astype(str)
    if pool.date.isna().any() or pool.duplicated(['date','instrument']).any():
        raise ValueError('Invalid or duplicated official historical pool keys')
    grid=pd.DatetimeIndex(grid).as_unit('ns')
    if not pd.DatetimeIndex(grid[target_rows]).isin(pool.date).all():
        raise ValueError('Official historical pool misses a target timestamp')
    ti=grid.get_indexer(pool.date);ci=pd.Index(instruments).get_indexer(pool.instrument)
    keep=(ti>=0)&(ci>=0)
    result=np.zeros((len(grid),len(instruments)),dtype=bool);result[ti[keep],ci[keep]]=True
    return result


def tail_classes(ywide):
    result={}
    with warnings.catch_warnings():
        warnings.simplefilter('ignore',RuntimeWarning)
        for pct in [5,12,25]:
            lo=np.nanpercentile(ywide,pct,axis=1,keepdims=True)
            hi=np.nanpercentile(ywide,100-pct,axis=1,keepdims=True)
            result['cls'+str(pct)]=np.where(ywide>=hi,1.,np.where(ywide<=lo,0.,np.nan)).astype(np.float32)
    return result


def instrument_identifiers(frame,instruments):
    if 'instrument_id' not in frame:
        raise ValueError('Strict source is missing its instrument_id keys')
    mapping=frame[['instrument','instrument_id']].drop_duplicates()
    values=mapping.instrument_id.to_numpy()
    if (mapping.instrument.duplicated().any() or mapping.instrument_id.duplicated().any()
            or values.dtype.kind not in 'iu' or (values<0).any()):
        raise ValueError('Require one integer instrument_id per source symbol')
    result=mapping.set_index('instrument').instrument_id.reindex(instruments)
    if result.isna().any():
        raise ValueError('Instrument identity coverage is incomplete')
    return result.to_numpy(dtype=np.int64)


def build_month(first,last,plan,audit,causal,factory,spec,days,risk_by_day,ram_cache,read,query):
    sql=f"SELECT s.*, i.instrument FROM ({spec['sql'].replace('__BAR__',plan['datasources']['bar1m'])}) s LEFT JOIN all_instruments i USING (instrument_id)"
    frame,_=audit.window_frame(ram_cache,query,sql,first,last,plan['start'])
    panel,grid,present=causal.reconstruct_panel(frame,spec,audit)
    identifiers=instrument_identifiers(panel.S,panel.inst)
    target_rows=np.flatnonzero((grid.normalize()>=first)&(grid.normalize()<=last))
    if first>pd.Timestamp(plan['start']) and (not len(target_rows) or target_rows[0]<80):
        raise ValueError('Insufficient historical feature warmup')
    pool=read('SELECT date,instrument FROM '+plan['datasources']['instruments'],
        first.strftime('%Y-%m-%d 00:00:00'),last.strftime('%Y-%m-%d 23:59:59'))
    membership=pool_mask(pool,grid,panel.inst,target_rows)
    features=factory.base_series(panel)
    panel._cache.clear()
    if any(name not in features for name in spec['actual_features']):
        raise ValueError('The fixed135 feature factory catalogue differs')
    future_days=days[days>last];price_end=future_days[0] if len(future_days) else last
    label_days=days[(days>=first)&(days<=price_end)]
    label_grid=pd.DatetimeIndex([day+pd.Timedelta(hours=int(slot[:2]),minutes=int(slot[2:]))
        for day in label_days for slot in audit.SLOTS]).as_unit('ns')
    price_sql=f"SELECT b.date AS slot,i.instrument,b.close,b.adjust_factor FROM {plan['datasources']['bar1m']} b LEFT JOIN all_instruments i USING(instrument_id) WHERE strftime(b.date,'%H%M') IN ("+','.join(repr(s) for s in audit.SLOTS)+')'
    prices=read(price_sql,first.strftime('%Y-%m-%d 00:00:00'),price_end.strftime('%Y-%m-%d 23:59:59'))
    labels,endpoints=causal.adjusted_next_slot_labels(prices,label_grid,panel.inst)
    ywide=np.full((len(target_rows),panel.N),np.nan,dtype=np.float32)
    risk_wide=np.full(ywide.shape,np.datetime64('NaT'),dtype='datetime64[ns]')
    for j,row in enumerate(target_rows):
        date=grid[row];risk=risk_by_day.get(date.normalize())
        if risk is None:
            continue
        label_index=label_grid.get_indexer([date])[0]
        if label_index<0:
            raise ValueError('Exact target origin is absent from the market label grid')
        legal=present[row]&membership[row]
        ywide[j]=causal.residual_targets(np.where(legal,labels[label_index],np.nan),panel.inst,risk,date)
        risk_wide[j]=pd.to_datetime(risk.set_index('instrument').reindex(panel.inst).risk_source_date).to_numpy(dtype='datetime64[ns]')
    tt,nn=np.nonzero(present[target_rows]&membership[target_rows]&np.isfinite(ywide))
    rr=target_rows[tt]
    if not len(rr):
        raise ValueError('No valid dated full135 training rows in this month')
    x=np.empty((len(rr),136),dtype=np.float32)
    for index,name in enumerate(spec['actual_features']):
        x[:,index]=np.nan_to_num(causal.zscore(features[name]))[rr,nn]
    x[:,135]=rr%16
    origins=grid.to_numpy()[rr]
    endpoint_index=label_grid.get_indexer(pd.DatetimeIndex(origins))
    data=dict(x=x,y=ywide[tt,nn],origins=origins,endpoints=endpoints[endpoint_index],risk_dates=risk_wide[tt,nn],
        instrument_id=identifiers[nn],instrument=panel.inst[nn].astype(str))
    if (not np.isfinite(x).all() or not np.isfinite(data['y']).all()
            or not (data['endpoints']>origins).all()
            or not (data['risk_dates']<origins.astype('datetime64[D]')).all()):
        raise ValueError('Training row violates feature, label maturity or risk timing invariants')
    for name,values in tail_classes(ywide).items():
        data[name]=values[tt,nn]
    counts=pd.Series(origins).value_counts()
    quality=dict(month=first.strftime('%Y%m'),rows=len(rr),sections=int(len(counts)),
        min_rows_per_section=int(counts.min()),max_rows_per_section=int(counts.max()),
        raw_present_rows=int(present[target_rows].sum()),pit_present_rows=int((present[target_rows]&membership[target_rows]).sum()),
        earliest_origin=str(pd.Timestamp(origins.min())),latest_origin=str(pd.Timestamp(origins.max())),
        latest_endpoint=str(pd.Timestamp(data['endpoints'].max())),latest_risk_source=str(pd.Timestamp(data['risk_dates'].max())),
        row_key_sha256=keyed_hash(origins,data['instrument_id']),
        classifiers={name:dict(training_rows=int(np.isfinite(data[name]).sum()),positive_rows=int((data[name]==1).sum()),negative_rows=int((data[name]==0).sum())) for name in ['cls5','cls12','cls25']})
    return data,quality


def build(plan_path,smoke_only=False,query=None):
    plan,audit,causal,factory,spec,cache,manifest=registered(plan_path)
    if manifest.get('status')=='complete' and not smoke_only:
        if set(manifest.get('files',{}))!=set(ARRAYS) or any(
                sha(cache/item['path'])!=item['sha256'] for item in manifest['files'].values()):
            raise ValueError('Completed full135 cache files changed')
        print(json.dumps(dict(event='full135_cache_already_complete',rows=manifest['rows'],
            manifest_sha256=sha(cache/'manifest.json'))),flush=True)
        return manifest
    if query is None:
        import dai
        query=dai.query
    def read(sql,first,last):
        return audit.query_with_retry(query,sql,[str(first),str(last)])
    calendar=read(f"SELECT DISTINCT CAST(date AS DATE) AS day FROM {plan['datasources']['bar1m']} ORDER BY day",plan['start'],plan['end']+' 23:59:59')
    days=pd.DatetimeIndex(pd.to_datetime(calendar.day)).normalize().unique().sort_values()
    exposure=read('SELECT date,instrument,industry_level1_code,'+','.join(causal.STYLES)+' FROM '+plan['datasources']['exposure'],plan['start'],plan['end']+' 23:59:59')
    risk=causal.lag_exposures(exposure,days);risk_by_day={day:part for day,part in risk.groupby('origin_day')}
    del exposure,risk
    if smoke_only:
        scope=plan['smoke'];first,last=pd.Timestamp(scope['start']),pd.Timestamp(scope['end'])
        if not (pd.Timestamp(plan['start'])<=first<=last<=pd.Timestamp(plan['end'])) or (last-first).days>31:
            raise ValueError('Register a short smoke scope inside the original history')
        data,quality=build_month(first,last,plan,audit,causal,factory,spec,days,risk_by_day,{},read,query)
        target=cache/'smoke.npz';np.savez(target,**data)
        manifest['smoke']=dict(status='complete',scope=scope,sha256=sha(target),quality=quality)
        save(cache/'manifest.json',manifest)
        print(json.dumps(dict(event='full135_smoke_complete',quality=quality)),flush=True)
        return manifest
    if (not manifest.get('smoke') or manifest['smoke']['status']!='complete'
            or manifest['smoke']['scope']!=plan['smoke'] or manifest['smoke']['sha256']!=sha(cache/'smoke.npz')):
        raise ValueError('Complete the registered --smoke-only stage before full cache construction')
    months={entry['month']:entry for entry in manifest['months']};ram_cache={}
    for first,last in audit.monthly_windows(plan['start'],plan['end']):
        key=first.strftime('%Y%m');target=cache/(key+'.npz')
        if target.exists():
            if key not in months or sha(target)!=months[key]['sha256']:
                raise ValueError('Monthly cache lacks matching source/hash registration')
            continue
        data,quality=build_month(first,last,plan,audit,causal,factory,spec,days,risk_by_day,ram_cache,read,query)
        temporary=target.with_suffix('.tmp.npz');np.savez(temporary,**data);temporary.replace(target)
        months[key]=dict(**quality,sha256=sha(target))
        manifest['months']=[months[key] for key in sorted(months)]
        save(cache/'manifest.json',manifest)
        print(json.dumps(dict(event='full135_cache_month_complete',**quality)),flush=True)
        del data;gc.collect()
    if len(months)!=60:
        raise ValueError('Require every original construction month before final arrays')
    rows=sum(entry['rows'] for entry in manifest['months'])
    max_chars=1
    for entry in manifest['months']:
        with np.load(cache/(entry['month']+'.npz')) as values:
            max_chars=max(max_chars,values['instrument'].dtype.itemsize//4)
    arrays={}
    for name in ARRAYS:
        dtype=np.float32 if name in ['x','y','cls5','cls12','cls25'] else (
            np.dtype('U'+str(max_chars)) if name=='instrument' else np.int64 if name=='instrument_id' else 'datetime64[ns]')
        arrays[name]=np.lib.format.open_memmap(cache/(name+'.npy'),mode='w+',dtype=dtype,shape=(rows,136) if name=='x' else (rows,))
    offset=0;key_digest=hashlib.sha256()
    for entry in manifest['months']:
        with np.load(cache/(entry['month']+'.npz')) as values:
            end=offset+len(values['y'])
            if keyed_hash(values['origins'],values['instrument_id'])!=entry['row_key_sha256']:
                raise ValueError('Monthly explicit row keys changed')
            keys=np.empty(end-offset,dtype=[('origin','<i8'),('instrument_id','<i8')])
            keys['origin']=values['origins'].astype(np.int64);keys['instrument_id']=values['instrument_id']
            key_digest.update(keys.tobytes())
            for name in ARRAYS:
                arrays[name][offset:end]=values[name]
            offset=end
    for name,array in arrays.items():
        array.flush()
        manifest['files'][name]=dict(path=name+'.npy',sha256=sha(cache/(name+'.npy')),shape=list(array.shape),dtype=str(array.dtype))
    manifest.update(status='complete',rows=rows,row_key_sha256=key_digest.hexdigest())
    save(cache/'manifest.json',manifest)
    print(json.dumps(dict(event='full135_cache_complete',rows=rows,manifest_sha256=sha(cache/'manifest.json'),row_key_sha256=manifest['row_key_sha256'])),flush=True)
    return manifest


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('plan');parser.add_argument('--smoke-only',action='store_true')
    args=parser.parse_args();build(args.plan,args.smoke_only)
