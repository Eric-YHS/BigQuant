"""Benchmark one full-range entry call and compare its annual official metrics."""

import contextlib
import hashlib
import io
import json
import os
from pathlib import Path
import re
import sys
import time


def retry_call(operation, classify, on_retry, sleep=time.sleep):
    attempts=0
    while True:
        try:
            return operation()
        except Exception as error:
            message=str(error).lower()
            deterministic_memory=isinstance(error,MemoryError) or any(
                text in message for text in ('out of memory','memory limit','bad allocation','bad_alloc'))
            if deterministic_memory or not classify(error):
                raise
            attempts+=1
            delay=min(30,2**min(attempts,5))
            on_retry(attempts,delay,type(error).__name__)
            sleep(delay)


def official_metrics(evaluate, factor):
    import numpy as np

    capture=io.StringIO()
    with contextlib.redirect_stdout(capture),contextlib.redirect_stderr(capture):
        output=evaluate(factor_data=factor,show=False)
    metrics={key:float(value) for key,value in re.findall(
        r'(ic_ir|ic_mean|max_drawdown|sharpe_ratio|turnover)=([-+0-9.eE]+)',capture.getvalue())}
    for key in ('ic_mean','ic_ir','sharpe_ratio','turnover','max_drawdown'):
        try:
            value=getattr(output,key,None)
        except (KeyError,AttributeError):
            value=None
        if isinstance(value,(int,float,np.number)):
            metrics[key]=float(value)
    if len(metrics)!=5 or not np.isfinite(list(metrics.values())).all():
        raise ValueError('Expected five finite official metrics')
    return metrics


def validate_year(frame, reference, audits):
    import pandas as pd

    if list(frame.columns)!=['date','instrument','factor'] or frame.duplicated(['date','instrument']).any():
        raise ValueError('Invalid full-request factor output')
    if len(frame)!=reference['rows'] or not frame.date.between(pd.Timestamp(reference['start']),pd.Timestamp(reference['end'])).all():
        raise ValueError('Full-request and annual output coverage differ')
    if audits!=reference['cpu_model_audit']:
        raise ValueError('Full-request and annual monthly fitting evidence differ')


def peak_rss_mb():
    import resource

    value=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return float(value/(2**20 if sys.platform=='darwin' else 1024))


def run(plan_path):
    import dai
    import numpy as np
    import pandas as pd
    import psutil
    from bigmodule import M
    from factor_statistics import daily_rank_ic,inference
    from run_platform_validation import load_entry,recoverable,save,stamp
    from threadpoolctl import threadpool_limits

    plan_file=Path(plan_path)
    plan=json.loads(plan_file.read_text(encoding='utf-8'))
    fingerprint=hashlib.sha256(plan_file.read_bytes()).hexdigest()
    state_path=Path(f"{plan['plan_id']}.state.json")
    script_digest=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    statistics_digest=hashlib.sha256(Path('factor_statistics.py').read_bytes()).hexdigest()
    runner_digest=hashlib.sha256(Path('run_platform_validation.py').read_bytes()).hexdigest()
    if (script_digest,statistics_digest,runner_digest)!=(plan['script_sha256'],plan['statistics_sha256'],plan['runner_sha256']):
        raise ValueError('The registered diagnostic implementation changed')
    namespace,digest=load_entry(Path(plan['notebook']))
    if digest!=plan['notebook_sha256']:
        raise ValueError('The frozen candidate changed')
    if state_path.exists():
        state=json.loads(state_path.read_text(encoding='utf-8'))
        if (state['plan_sha256']!=fingerprint or state['notebook_sha256']!=digest
                or state['script_sha256']!=script_digest or state['statistics_sha256']!=statistics_digest):
            raise ValueError('The diagnostic inputs changed')
        if state['status']=='complete':
            print('ALREADY_COMPLETE',flush=True)
            return
        if state['status']=='failed':
            raise ValueError('Review the recorded deterministic failure before using a new plan')
        try:
            previous=psutil.Process(state['pid'])
            if abs(previous.create_time()-state['process_created'])<.01 and previous.is_running():
                raise RuntimeError('The exact recorded process is still alive; observe that process')
        except psutil.NoSuchProcess:
            pass
    else:
        state=dict(plan_id=plan['plan_id'],plan_sha256=fingerprint,started_at=stamp(),completed=[],
                   notebook_sha256=digest,script_sha256=script_digest,statistics_sha256=statistics_digest,
                   scope='one_full_range_entry_with_annual_partition_and_raw_rank_ic_checks',
                   label_usage='retrospective_evaluation_only',settings=plan['settings'])
    state.update(status='running',pid=os.getpid(),process_created=psutil.Process().create_time())
    def checkpoint(phase,case=None):
        state.update(phase=phase,current_case=case,updated_at=stamp())
        save(state_path,state)
    def on_retry(attempt,delay,error_type):
        state.update(retry=attempt,retry_seconds=delay,error_type=error_type,updated_at=stamp())
        save(state_path,state)
        print('TRANSIENT_RETRY',attempt,delay,error_type,flush=True)
    def retry(operation):
        return retry_call(operation,recoverable,on_retry)
    checkpoint('factor',f"{plan['experiment']}-FULL")
    print('FULL_RANGE_STARTED',json.dumps(dict(pid=state['pid'],start=plan['start'],end=plan['end'])),flush=True)
    try:
        with threadpool_limits(limits=1):
            begin=time.perf_counter()
            whole=retry(lambda:namespace['main'](plan['datasources'],plan['start'],plan['end']))
            audits=whole.attrs['cpu_model_audit']
            state.update(full_request_compute_seconds=time.perf_counter()-begin,full_request_rows=len(whole),
                         full_request_sections=int(whole.date.nunique()),cpu_model_audit=audits,
                         factor_return_rss_mb=psutil.Process().memory_info().rss/2**20,
                         process_peak_rss_mb=peak_rss_mb())
            if len(whole)!=sum(case['rows'] for case in plan['annual_reference_cases']):
                raise ValueError('Full-range total output rows differ from annual references')
            checkpoint('factor_complete')
            for reference in plan['annual_reference_cases']:
                if any(item['case_id']==reference['case_id'] for item in state['completed']):
                    continue
                year=int(reference['start'][:4])
                checkpoint('annual_partition',reference['case_id'])
                frame=whole.loc[whole.date.between(pd.Timestamp(reference['start']),pd.Timestamp(reference['end']))].copy()
                month_audits=[month for month in audits if int(month['cutoff'][:4])==year]
                validate_year(frame,reference,month_audits)
                frame.attrs['cpu_model_audit']=month_audits
                checkpoint('official_evaluation',reference['case_id'])
                begin=time.perf_counter()
                metrics=retry(lambda:official_metrics(M.gifp_eval.v1,frame))
                evaluation_seconds=time.perf_counter()-begin
                differences={key:value-reference['metrics'][key] for key,value in metrics.items()}
                checkpoint('raw_labels',reference['case_id'])
                labels=retry(lambda:dai.query('SELECT date,instrument,return_rate FROM cpt_gifp_2026_return',
                    filters={'date':[reference['start'],reference['end']]},compression=False).df())
                labels['date']=pd.to_datetime(labels.date)
                checkpoint('raw_inference',reference['case_id'])
                begin=time.perf_counter()
                sections,daily=daily_rank_ic(frame,labels,plan['settings']['min_names'],plan['settings']['min_sections_per_day'])
                inferred={str(block):inference(daily,block,plan['settings']['bootstrap_samples'],plan['settings']['seed'])
                          for block in plan['settings']['block_trading_days']}
                counts=frame.groupby('date',observed=True).size()
                record=dict(case_id=reference['case_id'],experiment=plan['experiment'],year=year,
                    role='full_request_partition_and_retrospective_inference',notebook=plan['notebook'],notebook_sha256=digest,
                    start=reference['start'],end=reference['end'],rows=len(frame),sections=len(counts),
                    min_rows_per_section=int(counts.min()),metrics=metrics,metric_differences_from_annual=differences,
                    ic_within_tolerance=abs(differences['ic_mean'])<=plan['official_ic_tolerance'],
                    all_metrics_within_1e_8=all(abs(value)<=1e-8 for value in differences.values()),monthly_audit_equal=True,
                    cpu_model_audit=month_audits,compute_seconds=0.,evaluation_seconds=evaluation_seconds,
                    raw_diagnostics_seconds=time.perf_counter()-begin,raw_sections=len(sections),
                    daily_first=str(daily.index.min().date()),daily_last=str(daily.index.max().date()),
                    raw_inference_by_block_days=inferred,completed_at=stamp(),
                    process_rss_mb=psutil.Process().memory_info().rss/2**20)
                state['completed'].append(record)
                state['process_peak_rss_mb']=peak_rss_mb()
                checkpoint('year_complete',reference['case_id'])
                print('YEAR_COMPLETED',json.dumps(record),flush=True)
                if not record['ic_within_tolerance']:
                    raise ValueError('Full-request official IC differs from the annual reference')
                del frame,labels,sections,daily
            state.update(status='complete',process_peak_rss_mb=peak_rss_mb())
            checkpoint('complete')
            print('FULL_RANGE_COMPLETE',flush=True)
    except Exception as error:
        state.update(status='failed',error_type=type(error).__name__,error=str(error).splitlines()[0][:300])
        checkpoint(state.get('phase','failed'),state.get('current_case'))
        raise


if __name__=='__main__':
    run(sys.argv[1])
