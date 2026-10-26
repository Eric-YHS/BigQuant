"""Compare M059 and M055 on 2022/2023 using their actual causal entrypoints."""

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

BASE_SHA='0a0976285e195f55f6423346c82b6d0a65ad6c7e459de4cf87892749e536767e'
CONTROL_SHA='4a9e1b9c77571abdef960f764155048855424768f081701f2721a9f6023a2abb'
CONTROL_NOTEBOOK_SHA='aa13698198b11fddd754b4bc793984b016e1b553380ea375321348a060fa6644'
DW_HASHES=dict(plan='98c3add8e31ad4fb7762067ca9d3ac7e66cd68010f25edeabd50c3a9a767e7e7',
    state='42906b12e4242cb3113df77d814a79e3a6a0e3565251f1f6da243a4362d90b62',
    results='0d397dfdcb75eeddc0f291f28565a78cb4ab1111116aebb7ee1975e756dfda63')


def verify_evidence(plan,directory='.'):
    """Bind reused cloud rows to accepted DW evidence and accepted EI model lineage."""
    directory=Path(directory);documents={}
    if plan['candidate']!='M059' or plan['control_notebook']['sha256']!=CONTROL_NOTEBOOK_SHA:
        raise ValueError('Compare the accepted rank candidate with frozen M055')
    if plan['control_factor']!=dict(file='early-coverage-m055-20261026-dw-M055-factor.parquet',sha256=CONTROL_SHA):
        raise ValueError('Use the exact previously scored M055 control rows')
    if plan['base_cache']['directory']!='.early-coverage-base-cache/7b73e3c0b933870f' or plan['base_cache']['sha256']!=BASE_SHA:
        raise ValueError('Use the exact previously scored M008 base rows')
    if set(plan['control_evidence'])!=set(DW_HASHES):raise ValueError('Bind DW plan, state and accepted results')
    for key,digest in DW_HASHES.items():
        item=plan['control_evidence'][key]
        if set(item)!={'file','sha256'} or Path(item['file']).name!=item['file'] or item['sha256']!=digest or sha(directory/item['file'])!=digest:
            raise ValueError('Accepted DW evidence differs: '+key)
        documents[key]=json.loads((directory/item['file']).read_text(encoding='utf-8'))
    old,state,results=[documents[k] for k in ['plan','state','results']]
    if (old['candidate']!='M055' or old['candidate_notebook']!=plan['control_notebook']
            or old['baseline_notebook']!=plan['baseline_notebook'] or old['datasources']!=plan['datasources']
            or old['calculation_window']!=plan['calculation_window'] or old['windows']!=WINDOWS
            or state['status']!='complete' or state['plan_sha256']!=DW_HASHES['plan']
            or results['status']!='complete' or results['state_sha256']!=DW_HASHES['state']
            or results['plan_sha256']!=DW_HASHES['plan'] or results['completed']!=state['completed']
            or results['factor_cache_provenance']!=state['factor_caches']):
        raise ValueError('Accepted DW control source, intervals or aggregate evidence differs')
    for name,digest in old['sources'].items():
        if sha(directory/name)!=digest:raise ValueError('DW source dependency differs: '+name)
    previous=state['factor_caches']['M055']
    if (previous['sha256']!=CONTROL_SHA or previous['file']!=plan['control_factor']['file']
            or previous['notebook_sha256']!=CONTROL_NOTEBOOK_SHA
            or state['base_cache_provenance']['sha256']!=BASE_SHA
            or state['base_cache_provenance']['context']!=plan['base_cache']['context']):
        raise ValueError('Registered scored control/base lineage differs')
    notebook=json.loads((directory/plan['candidate_notebook']['file']).read_text(encoding='utf-8'))
    metadata=notebook['metadata']['gifp'];rank=plan['rank_training']
    if (set(rank)!={'plan_id','parameters_sha256','provenance'}
            or rank['plan_id']!='zr-full135-early-rank-20261026-ei'
            or metadata['rank_training_plan_id']!=rank['plan_id']
            or metadata['rank_parameters_sha256']!=rank['parameters_sha256']
            or metadata['rank_training_provenance']!=rank['provenance']
            or metadata['parent_notebook_sha256']!=CONTROL_NOTEBOOK_SHA
            or metadata['replacement_heads']!=[[2022,'gb'],[2023,'gb']]
            or rank['provenance']['cache_context']['exposure_lag_market_days']!=2
            or rank['provenance']['cache_manifest_sha256']!='6a0b1e8b8fbc2ecda7fac83ed7e636e5d930d3841d09a4d0d92511cab76b2a9b'):
        raise ValueError('Accepted EI maturity and keyed-cache model lineage differs')
    return state


def run(plan_path):
    import dai
    import numpy as np
    import pandas as pd
    import psutil
    from bigmodule import M
    from threadpoolctl import threadpool_limits

    plan_path=Path(plan_path);plan=json.loads(plan_path.read_text(encoding='utf-8'))
    if (plan['candidate']!='M059' or plan['calculation_window']!=dict(start=START,end=END)
            or plan['windows']!=WINDOWS or set(plan['sources'])!={'run_early_rank_research.py','run_early_coverage_research.py','run_full135_research.py','run_platform_validation.py'}):
        raise ValueError('Register the fixed early-year causal coverage comparison')
    for name,digest in plan['sources'].items():
        if sha(name)!=digest:raise ValueError('Registered early-year research source differs')
    verify_evidence(plan)
    entries={}
    for identity,key in [('M059','candidate_notebook'),('M055','control_notebook'),('M008','baseline_notebook')]:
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
        process_created=psutil.Process().create_time(),started_at=stamp(),completed=[],factor_caches={},
        control_evidence=plan['control_evidence'],rank_training=plan['rank_training'],control_cache_reused=True)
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
            else:raise ValueError('Registered completed M008 reference cache is required')
            if manifest['sha256']!=BASE_SHA:raise ValueError('Registered M008 reference bytes differ')
            if manifest!=verify_evidence(plan)['base_cache_provenance']:raise ValueError('M008 reference provenance differs from DW')
            state['base_cache_provenance']=manifest
            def cached_base(datasources,first,last):
                if datasources!=plan['datasources'] or pd.Timestamp(first)!=pd.Timestamp(START) or pd.Timestamp(last)!=pd.Timestamp(END):
                    raise ValueError('The reference cache was requested outside its exact interval')
                return base.copy()
            for identity in ['M055','M059']:entries[identity]['_base_main']=cached_base
            pool=retry(lambda:dai.query('SELECT date, instrument FROM cpt_gifp_2026_instruments',filters={'date':[START,END]}).df())
            pool['instrument']=pool.instrument.astype(str)
            factors={}
            for identity,key in [('M055','control_notebook'),('M059','candidate_notebook')]:
                state.update(phase='compute_'+identity,updated_at=stamp());save(state_path,state)
                began=time.perf_counter()
                if identity=='M055':
                    target=Path(plan['control_factor']['file'])
                    if sha(target)!=CONTROL_SHA:raise ValueError('Registered M055 control factor bytes differ')
                    frame=pd.read_parquet(target)
                else:
                    frame=retry(lambda:entries[identity]['main'](plan['datasources'],START,END))
                    target=Path(plan['plan_id']+'-'+identity+'-factor.parquet')
                    if target.exists():raise ValueError('An unregistered early-year factor output exists')
                    frame.to_parquet(target,index=False)
                entries[identity]['validate_factor'](frame,pool,START,END)
                factors[identity]=frame
                state['factor_caches'][identity]=dict(file=str(target),sha256=sha(target),rows=len(frame),
                    sections=int(frame.date.nunique()),notebook_sha256=plan[key]['sha256'],base_cache=plan['base_cache'])
                state[identity+'_compute_seconds']=time.perf_counter()-began;save(state_path,state)
            for window in WINDOWS:
                for identity in ['M055','M059']:
                    frame=factors[identity];case_id=identity+'-'+window['id']
                    state.update(phase='official_evaluation',current_case=case_id,updated_at=stamp());save(state_path,state)
                    part=frame.loc[frame.date.between(window['start'],window['end'])].copy()
                    def evaluate():
                        capture=io.StringIO()
                        with contextlib.redirect_stdout(Tee(sys.stdout,capture)),contextlib.redirect_stderr(Tee(sys.stderr,capture)):
                            result=M.gifp_eval.v1(factor_data=part,show=False)
                        metrics=parse_metrics(capture.getvalue());del result;return metrics
                    began=time.perf_counter();metrics=retry(evaluate)
                    if identity=='M055':
                        previous=next(r for r in verify_evidence(plan)['completed'] if r['case_id']==case_id)
                        if any(abs(metrics[k]-previous['metrics'][k])>1e-5 for k in metrics):
                            raise ValueError('Replayed M055 metrics differ from accepted DW control')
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
