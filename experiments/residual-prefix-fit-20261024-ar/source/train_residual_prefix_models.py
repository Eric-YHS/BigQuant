"""Fit past-only parameter sets after removing dated risk controls."""

from datetime import datetime,timezone
import hashlib
import json
import os
from pathlib import Path
import resource
import sys
import time

from run_platform_validation import load_entry,recoverable,save
from residual_training import RISK_STYLES,lag_training_exposures,fit_residual_section


def run(plan_path):
    import dai
    import numpy as np
    import pandas as pd
    import psutil
    from threadpoolctl import threadpool_limits

    path=Path(plan_path)
    plan=json.loads(path.read_text(encoding='utf-8'))
    fingerprint=hashlib.sha256(path.read_bytes()).hexdigest()
    if hashlib.sha256(Path(__file__).read_bytes()).hexdigest()!=plan['script_sha256']:
        raise ValueError('Registered prefix trainer changed')
    helper_digest=hashlib.sha256(Path('residual_training.py').read_bytes()).hexdigest()
    if helper_digest!=plan['helper_sha256']:
        raise ValueError('Registered residual fitting helper changed')
    namespace,digest=load_entry(Path(plan['notebook']))
    if digest!=plan['notebook_sha256']:
        raise ValueError('Registered feature notebook changed')
    state_path=Path(plan['plan_id']+'.state.json')
    shape=(16,len(namespace['FEATURES']))
    if state_path.exists():
        state=json.loads(state_path.read_text(encoding='utf-8'))
        if state['plan_sha256']!=fingerprint:
            raise ValueError('Prefix fitting plan changed')
        if state['status']=='complete': return
        if state['status']=='failed': raise ValueError('Diagnose the previous deterministic failure before resuming')
        if psutil.pid_exists(state['pid']):
            process=psutil.Process(state['pid'])
            if abs(process.create_time()-state['process_created'])<.01:
                raise RuntimeError('Recorded prefix fitting process remains alive')
    else:
        state=dict(plan_id=plan['plan_id'],plan_sha256=fingerprint,script_sha256=plan['script_sha256'],
                   notebook_sha256=digest,status='running',completed_chunks=[],snapshots=[
                       dict(cutoff=cutoff,sums=np.zeros(shape).tolist(),slot_training_sections=[0]*16,
                            training_rows=0,training_days=[],latest_origin=None,latest_endpoint=None,latest_risk_source=None)
                       for cutoff in plan['cutoffs']])
    process=psutil.Process()
    state.update(pid=os.getpid(),process_created=process.create_time(),status='running')
    save(state_path,state)
    bar=namespace['_table'](plan['datasources']['bar1m'])
    pool=namespace['_table'](plan['datasources']['instruments'])
    start,end=pd.Timestamp(plan['start']),pd.Timestamp(plan['end'])
    ceiling=pd.Timestamp(plan['label_ceiling'])

    def query(sql,first,last):
        return dai.query(sql,filters={'date':[pd.Timestamp(first).strftime('%Y-%m-%d %H:%M:%S.%f'),
                                              pd.Timestamp(last).strftime('%Y-%m-%d %H:%M:%S.%f')]},compression=False).df()

    try:
        with threadpool_limits(limits=1):
            calendar=query(f"SELECT DISTINCT CAST(date AS DATE) AS day FROM {pool} ORDER BY day",start,end)
            days=pd.DatetimeIndex(pd.to_datetime(calendar.day)).sort_values()
            prices=query(namespace['slot_price_sql'](bar,start,ceiling),start,end)
            prices['date']=pd.to_datetime(prices.date)
            exposure=query('SELECT date,instrument,industry_level1_code,'+','.join(RISK_STYLES)+' FROM '+namespace['_table'](plan['datasources']['exposure']),start,end)
            risk=lag_training_exposures(exposure,days,plan['exposure_lag_market_days'])
            risk_by_day={day:part for day,part in risk.groupby('origin_day',sort=True)}
            del exposure,risk
            cursor=start
            while cursor<=end:
                last=min(end,cursor+pd.DateOffset(months=6)-pd.Timedelta(microseconds=1))
                key=cursor.strftime('%Y-%m-%d')
                if key in state['completed_chunks']:
                    cursor=last+pd.Timedelta(microseconds=1)
                    continue
                state.update(current_chunk=key,phase='features')
                save(state_path,state)
                attempt=0
                while True:
                    try:
                        previous=days[days<cursor][-10:]
                        raw_start=previous.min() if len(previous) else cursor
                        pieces=[]
                        month=raw_start
                        while month<=last:
                            boundary=month.normalize().replace(day=1)+pd.offsets.MonthBegin(1)
                            month_end=min(last,boundary-pd.Timedelta(microseconds=1))
                            source=f"(SELECT * FROM {bar} WHERE date>=TIMESTAMP '{month:%Y-%m-%d %H:%M:%S.%f}' AND date<=TIMESTAMP '{month_end:%Y-%m-%d %H:%M:%S.%f}')"
                            sql=f"SELECT s.* FROM ({namespace['strict_slot_sql'](source)}) s JOIN {pool} p ON s.slot=p.date AND s.instrument=p.instrument"
                            pieces.append(query(sql,month,month_end))
                            month=boundary
                        raw=pd.concat(pieces,ignore_index=True)
                        raw['slot']=pd.to_datetime(raw.slot)
                        raw['td']=pd.to_datetime(raw.td)
                        raw=raw.loc[raw.slot.dt.strftime('%H%M').isin(namespace['SLOT_TIMES'])]
                        grid_days=days[(days>=raw_start.normalize()) & (days<=last.normalize())]
                        features=namespace['prepare_slot_features'](raw,grid_days)
                        features=features.loc[features.date.between(cursor,last)].copy()
                        next_days=days[days>last.normalize()]
                        price_end=(next_days.min()+pd.Timedelta(days=1)) if len(next_days) else ceiling
                        subset=prices.loc[prices.date.ge(cursor) & prices.date.lt(price_end)]
                        pairs=namespace['slot_training_pairs'](features,subset,days,ceiling,min_names=180)
                        contributions=[dict(sums=np.zeros(shape),counts=np.zeros(16,dtype=int),rows=0,days=set(),origin=None,endpoint=None,risk=None)
                                       for _ in plan['cutoffs']]
                        state.update(phase='daily_regression')
                        save(state_path,state)
                        eye=np.eye(shape[1])*plan['ridge']
                        for date,frame in pairs.groupby('date',sort=True):
                            if date.normalize() not in risk_by_day:
                                continue
                            beta,fit_audit=fit_residual_section(frame,risk_by_day[date.normalize()],namespace['FEATURES'],plan['ridge'],180)
                            if beta is None:
                                continue
                            slot=namespace['SLOT_TIMES'].index(date.strftime('%H%M'))
                            endpoint=frame.endpoint_date.max()
                            for cutoff,contribution in zip(plan['cutoffs'],contributions):
                                if endpoint>=pd.Timestamp(cutoff): continue
                                contribution['sums'][slot]+=beta
                                contribution['counts'][slot]+=1
                                contribution['rows']+=fit_audit['rows']
                                contribution['risk']=max(contribution['risk'] or fit_audit['latest_risk_source'],fit_audit['latest_risk_source'])
                                contribution['days'].add(date.strftime('%Y-%m-%d'))
                                contribution['origin']=max(contribution['origin'] or date,date)
                                contribution['endpoint']=max(contribution['endpoint'] or endpoint,endpoint)
                        break
                    except Exception as error:
                        if any(word in str(error).lower() for word in ('out of memory','memory limit')) or not recoverable(error): raise
                        attempt+=1
                        time.sleep(min(30,2**min(attempt,5)))
                for snapshot,contribution in zip(state['snapshots'],contributions):
                    snapshot['sums']=(np.asarray(snapshot['sums'])+contribution['sums']).tolist()
                    snapshot['slot_training_sections']=(np.asarray(snapshot['slot_training_sections'])+contribution['counts']).tolist()
                    snapshot['training_rows']+=contribution['rows']
                    snapshot['training_days']=sorted(set(snapshot['training_days'])|contribution['days'])
                    if contribution['risk'] is not None:
                        snapshot['latest_risk_source']=max(snapshot['latest_risk_source'] or contribution['risk'],contribution['risk'])
                    if contribution['origin'] is not None:
                        snapshot['latest_origin']=str(max(pd.Timestamp(snapshot['latest_origin']) if snapshot['latest_origin'] else contribution['origin'],contribution['origin']))
                        snapshot['latest_endpoint']=str(max(pd.Timestamp(snapshot['latest_endpoint']) if snapshot['latest_endpoint'] else contribution['endpoint'],contribution['endpoint']))
                state['completed_chunks'].append(key)
                save(state_path,state)
                print('PREFIX_CHUNK_COMPLETE '+json.dumps({'chunk':key,'sections':pairs.date.nunique(),'rows':len(pairs)}),flush=True)
                cursor=last+pd.Timedelta(microseconds=1)
            model=dict(plan_id=plan['plan_id'],plan_sha256=fingerprint,script_sha256=plan['script_sha256'],
                       feature_notebook_sha256=digest,features=list(namespace['FEATURES']),ridge=plan['ridge'],snapshots=[],helper_sha256=helper_digest,
                       training_kind='risk_partialled_prefix',risk_styles=list(RISK_STYLES),exposure_lag_market_days=plan['exposure_lag_market_days'])
            for snapshot in state['snapshots']:
                counts=np.asarray(snapshot['slot_training_sections'])
                if (counts<20).any() or not pd.Timestamp(snapshot['latest_endpoint'])<pd.Timestamp(snapshot['cutoff']):
                    raise ValueError('Invalid prefix sample maturity')
                record={key:snapshot[key] for key in ('cutoff','training_rows','slot_training_sections','latest_origin','latest_endpoint','latest_risk_source')}
                record.update(training_days=len(snapshot['training_days']),weights=(np.asarray(snapshot['sums'])/counts[:,None]).tolist())
                model['snapshots'].append(record)
            save(Path(plan['output']),model)
            state.update(status='complete',completed_at=datetime.now(timezone.utc).isoformat(),
                         process_peak_rss_mb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024)
            save(state_path,state)
    except Exception as error:
        state.update(status='failed',error_type=type(error).__name__,error=str(error))
        save(state_path,state)
        raise


if __name__=='__main__':
    run(sys.argv[1])
