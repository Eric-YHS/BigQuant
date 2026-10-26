"""Compare M055 and M036 on 2022/2023 using their actual causal entrypoints."""

import argparse
import contextlib
import gc
import hashlib
import io
import json
import os
from pathlib import Path
import sys
import time


_dependency=Path(__file__).with_name('run_full135_research.py')
if hashlib.sha256(_dependency.read_bytes()).hexdigest()!='7c84be336153c792cc4cc6882ec609d2fbc3d2344cbf36d6d1e2a5547bd20a2b':
    raise ValueError('The fixed research helper dependency differs')
from run_full135_research import sha,source,base_prefix,parse_metrics
from run_platform_validation import Tee,load_entry,recoverable,save,stamp


START='2022-01-01 00:00:00'
END='2023-12-31 23:59:59'
WINDOWS=[dict(id='PRIMARY22_23',start=START,end=END),
    dict(id='H2022_1',start=START,end='2022-06-30 23:59:59'),
    dict(id='H2022_2',start='2022-07-01 00:00:00',end='2022-12-31 23:59:59'),
    dict(id='H2023_1',start='2023-01-01 00:00:00',end='2023-06-30 23:59:59'),
    dict(id='H2023_2',start='2023-07-01 00:00:00',end=END)]


def run(plan_path):
    import dai
    import numpy as np
    import pandas as pd
    import psutil
    from bigmodule import M
    from threadpoolctl import threadpool_limits

    plan_path=Path(plan_path);plan=json.loads(plan_path.read_text(encoding='utf-8'))
    if (plan['candidate']!='M055' or plan['calculation_window']!=dict(start=START,end=END)
            or plan['windows']!=WINDOWS or set(plan['sources'])!={'run_early_coverage_research.py','run_full135_research.py','run_platform_validation.py'}):
        raise ValueError('Register the fixed early-year causal coverage comparison')
    for name,digest in plan['sources'].items():
        if sha(name)!=digest:raise ValueError('Registered early-year research source differs')
    entries={}
    for identity,key in [('M055','candidate_notebook'),('M036','control_notebook'),('M008','baseline_notebook')]:
        item=plan[key]
        if sha(item['file'])!=item['sha256']:raise ValueError('Registered early-year Notebook differs')
        entries[identity]=load_entry(Path(item['file']))[0]
    baseline=source(plan['baseline_notebook']['file']).strip()
    if any(base_prefix(source(plan[key]['file']))!=baseline for key in ['candidate_notebook','control_notebook']):
        raise ValueError('An early-year candidate changed the M008 reference')
    state_path=Path(plan['plan_id']+'.state.json')
    if state_path.exists():
        previous=json.loads(state_path.read_text(encoding='utf-8'))
        if previous['plan_sha256']!=sha(plan_path):raise ValueError('Registered early-year research plan changed')
        if previous['status']=='complete':return
        if psutil.pid_exists(previous['pid']) and abs(psutil.Process(previous['pid']).create_time()-previous['process_created'])<.01:
            raise ValueError('The registered early-year research is still alive')
        raise ValueError('Review incomplete early-year research before restarting')
    state=dict(plan_id=plan['plan_id'],plan_sha256=sha(plan_path),status='running',pid=os.getpid(),
        process_created=psutil.Process().create_time(),started_at=stamp(),completed=[],factor_caches={})
    save(state_path,state)
    def retry(fn):
        count=0
        while True:
            try:return fn()
            except Exception as error:
                if not recoverable(error):raise
                count+=1;delay=min(30,2**min(count,5))
                state.update(phase='transient_retry',retry=count,retry_seconds=delay,error_type=type(error).__name__)
                save(state_path,state);time.sleep(delay)
    try:
        with threadpool_limits(limits=1):
            cache=Path(plan['base_cache']['directory']);cache.mkdir(parents=True,exist_ok=True)
            frame_path=cache/'base.parquet';manifest_path=cache/'manifest.json'
            context=dict(notebook_sha256=plan['baseline_notebook']['sha256'],datasources=plan['datasources'],start=START,end=END)
            if frame_path.exists():
                manifest=json.loads(manifest_path.read_text(encoding='utf-8'))
                if manifest['context']!=context or sha(frame_path)!=manifest['sha256']:
                    raise ValueError('The early-year reference cache differs')
                base=pd.read_parquet(frame_path)
            else:
                state.update(phase='compute_original_reference',updated_at=stamp());save(state_path,state)
                began=time.perf_counter();base=retry(lambda:entries['M008']['main'](plan['datasources'],START,END))
                base.to_parquet(frame_path,index=False)
                manifest=dict(context=context,sha256=sha(frame_path),rows=len(base),sections=int(base.date.nunique()),compute_seconds=time.perf_counter()-began)
                save(manifest_path,manifest)
            state['base_cache_provenance']=manifest
            def cached_base(datasources,first,last):
                if datasources!=plan['datasources'] or pd.Timestamp(first)!=pd.Timestamp(START) or pd.Timestamp(last)!=pd.Timestamp(END):
                    raise ValueError('The reference cache was requested outside its exact interval')
                return base.copy()
            for identity in ['M036','M055']:entries[identity]['_base_main']=cached_base
            pool=retry(lambda:dai.query('SELECT date, instrument FROM cpt_gifp_2026_instruments',filters={'date':[START,END]}).df())
            pool['instrument']=pool.instrument.astype(str)
            factors={}
            for identity,key in [('M036','control_notebook'),('M055','candidate_notebook')]:
                state.update(phase='compute_'+identity,updated_at=stamp());save(state_path,state)
                began=time.perf_counter();frame=retry(lambda:entries[identity]['main'](plan['datasources'],START,END))
                entries[identity]['validate_factor'](frame,pool,START,END)
                target=Path(plan['plan_id']+'-'+identity+'-factor.parquet')
                if target.exists():raise ValueError('An unregistered early-year factor output exists')
                frame.to_parquet(target,index=False);factors[identity]=frame
                state['factor_caches'][identity]=dict(file=str(target),sha256=sha(target),rows=len(frame),
                    sections=int(frame.date.nunique()),notebook_sha256=plan[key]['sha256'],base_cache=plan['base_cache'])
                state[identity+'_compute_seconds']=time.perf_counter()-began;save(state_path,state)
            for window in WINDOWS:
                for identity in ['M036','M055']:
                    frame=factors[identity];case_id=identity+'-'+window['id']
                    state.update(phase='official_evaluation',current_case=case_id,updated_at=stamp());save(state_path,state)
                    part=frame.loc[frame.date.between(window['start'],window['end'])].copy()
                    def evaluate():
                        capture=io.StringIO()
                        with contextlib.redirect_stdout(Tee(sys.stdout,capture)),contextlib.redirect_stderr(Tee(sys.stderr,capture)):
                            result=M.gifp_eval.v1(factor_data=part,show=False)
                        metrics=parse_metrics(capture.getvalue());del result;return metrics
                    began=time.perf_counter();metrics=retry(evaluate)
                    record=dict(case_id=case_id,experiment=identity,start=window['start'],end=window['end'],
                        role='previously_observed_research_period',metrics=metrics,rows=len(part),sections=int(part.date.nunique()),
                        notebook_sha256=state['factor_caches'][identity]['notebook_sha256'],evaluation_seconds=time.perf_counter()-began,completed_at=stamp())
                    state['completed'].append(record);save(state_path,state)
                    print('CASE_COMPLETED',json.dumps(record),flush=True);del part;gc.collect()
            state.update(status='complete',phase='complete',current_case=None,completed_at=stamp())
    except Exception as error:
        state.update(status='failed',error_type=type(error).__name__,error=str(error));raise
    finally:
        import resource
        state['process_peak_rss_mib']=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024
        save(state_path,state)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('plan')
    run(parser.parse_args().plan)
