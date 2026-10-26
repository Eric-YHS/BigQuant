"""Evaluate annual LambdaRank M060 against the exact accepted M036 scored rows."""

import argparse
import ast
import contextlib
import gc
import hashlib
import io
import json
import os
from pathlib import Path
import re
import sys
import time

from run_platform_validation import Tee, load_entry, recoverable, save, stamp


METRICS={'ic_mean','ic_ir','sharpe_ratio','turnover','max_drawdown'}
START='2024-01-01 00:00:00'
END='2025-12-30 23:59:59'


def sha(path):
    digest=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda:stream.read(1024*1024),b''):digest.update(block)
    return digest.hexdigest()


def source(path):
    nb=json.loads(Path(path).read_text(encoding='utf-8'))
    return '\n'.join(''.join(c['source']) for c in nb['cells'] if c['cell_type']=='code')


def base_prefix(text):
    marker='\n\n_base_main = main\n\n'
    if text.count(marker)!=1:raise ValueError('Review the fixed reference boundary')
    return text.split(marker)[0].strip()


def parse_metrics(log):
    import math
    result={k:float(v) for k,v in re.findall(r'\b(ic_ir|ic_mean|max_drawdown|sharpe_ratio|turnover)=([-+0-9.eE]+)',log)}
    if set(result)!=METRICS or not all(math.isfinite(v) for v in result.values()):
        raise ValueError('Expected all five finite official metrics')
    return result


def _validate_fixed(plan):
    if plan['candidate'] not in {'M060'}:
        raise ValueError('Register a fixed full135 successor')
    if plan['calculation_window']!=dict(start=START,end=END):
        raise ValueError('Keep the complete two-year comparison interval')
    if len(plan['windows'])!=5 or plan['windows'][0]!=dict(id='PRIMARY24_25',start=START,end=END):
        raise ValueError('Register the primary interval and four half-year comparisons')
    for key,item in plan['sources'].items():
        if sha(key)!=item:raise ValueError('Research source differs: '+key)
    for key in ('candidate_notebook','control_notebook','baseline_notebook','base_cache','control_cache','control_cache_manifest','control_cache_plan'):
        item=plan[key]
        if sha(item['file'])!=item['sha256']:raise ValueError('Registered research input differs: '+key)
    candidate=source(plan['candidate_notebook']['file'])
    control=source(plan['control_notebook']['file'])
    baseline=source(plan['baseline_notebook']['file']).strip()
    if base_prefix(candidate)!=baseline or base_prefix(control)!=baseline:
        raise ValueError('A candidate changed the frozen M008 reference')
    manifest=json.loads(Path(plan['control_cache_manifest']['file']).read_text(encoding='utf-8'))
    old_plan=json.loads(Path(plan['control_cache_plan']['file']).read_text(encoding='utf-8'))
    expected=dict(component_notebook_sha256=plan['control_notebook']['sha256'],
        baseline_notebook_sha256=plan['baseline_notebook']['sha256'],start=START,end=END)
    if (manifest['context']!=expected or manifest['files']['components']['sha256']!=plan['control_cache']['sha256']
            or old_plan['calculation_window']!=plan['calculation_window']
            or old_plan['notebooks']['M036']['sha256']!=plan['control_notebook']['sha256']
            or old_plan['baseline_cache_reuse']['file_sha256']!=plan['base_cache']['sha256']):
        raise ValueError('Control cache source or interval provenance differs')
    return candidate,control


def run(plan_path):
    import dai
    import numpy as np
    import pandas as pd
    import psutil
    from bigmodule import M
    from threadpoolctl import threadpool_limits

    plan_path=Path(plan_path);plan=json.loads(plan_path.read_text(encoding='utf-8'))
    validate_plan(plan)
    state_path=Path(plan['plan_id']+'.state.json')
    if state_path.exists():
        previous=json.loads(state_path.read_text(encoding='utf-8'))
        if previous['plan_sha256']!=sha(plan_path):raise ValueError('Research plan changed')
        if previous['status']=='complete':return
        if psutil.pid_exists(previous['pid']) and abs(psutil.Process(previous['pid']).create_time()-previous['process_created'])<.01:
            raise ValueError('This registered research is already running')
        raise ValueError('Review incomplete research before restarting')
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
            namespace,_=load_entry(Path(plan['candidate_notebook']['file']))
            control,_=load_entry(Path(plan['control_notebook']['file']))
            base=pd.read_parquet(plan['base_cache']['file'])
            reference=pd.read_parquet(plan['control_factor']['file'])
            def cached_base(datasources,first,last):
                if datasources!=plan['datasources'] or pd.Timestamp(first)!=pd.Timestamp(START) or pd.Timestamp(last)!=pd.Timestamp(END):
                    raise ValueError('Reference cache requested outside its registered interval')
                return base.copy()
            namespace['_base_main']=cached_base
            pool=retry(lambda:dai.query('SELECT date, instrument FROM cpt_gifp_2026_instruments',filters={'date':[START,END]}).df())
            pool['instrument']=pool.instrument.astype(str)
            state.update(phase='candidate_native_child',updated_at=stamp());save(state_path,state)
            began=time.perf_counter()
            factor=retry(lambda:namespace['main'](plan['datasources'],START,END))
            state['candidate_compute_seconds']=time.perf_counter()-began
            for identity,frame in [(plan['candidate'],factor),('M036',reference)]:
                namespace['validate_factor'](frame,pool,START,END)
                target=Path(plan['control_factor']['file']) if identity=='M036' else Path(plan['plan_id']+'-'+identity+'-factor.parquet')
                if identity!='M036':
                    if target.exists():raise ValueError('Unregistered research factor output already exists')
                    frame.to_parquet(target,index=False)
                state['factor_caches'][identity]=dict(file=str(target),sha256=sha(target),rows=len(frame),
                    sections=int(frame.date.nunique()),notebook_sha256=plan['candidate_notebook' if identity==plan['candidate'] else 'control_notebook']['sha256'],
                    base_cache=plan['base_cache'])
            save(state_path,state)
            # Show both primary results before proceeding through regime comparisons.
            for window in plan['windows']:
                for identity,frame in [('M036',reference),(plan['candidate'],factor)]:
                    case_id=identity+'-'+window['id']
                    state.update(phase='official_evaluation',current_case=case_id,updated_at=stamp());save(state_path,state)
                    part=frame.loc[frame.date.between(window['start'],window['end'])].copy()
                    def evaluate():
                        capture=io.StringIO()
                        with contextlib.redirect_stdout(Tee(sys.stdout,capture)),contextlib.redirect_stderr(Tee(sys.stderr,capture)):
                            output=M.gifp_eval.v1(factor_data=part,show=False)
                        metrics=parse_metrics(capture.getvalue());del output;return metrics
                    began=time.perf_counter();metrics=retry(evaluate)
                    if identity=='M036':
                        previous=next(r for r in control_evidence(plan)['completed'] if r['case_id']==case_id)
                        if any(abs(metrics[k]-previous['metrics'][k])>1e-5 for k in METRICS):
                            raise ValueError('M036 metric replay differs from accepted DK evidence')
                    record=dict(case_id=case_id,experiment=identity,start=window['start'],end=window['end'],
                        role='previously_observed_research_period',metrics=metrics,rows=len(part),sections=int(part.date.nunique()),
                        notebook_sha256=state['factor_caches'][identity]['notebook_sha256'],
                        evaluation_seconds=time.perf_counter()-began,completed_at=stamp())
                    state['completed'].append(record);save(state_path,state)
                    print('CASE_COMPLETED',json.dumps(record),flush=True);del part;gc.collect()
            state.update(status='complete',phase='complete',current_case=None,completed_at=stamp())
    except Exception as error:
        state.update(status='failed',error_type=type(error).__name__,error=str(error));raise
    finally:
        import resource
        state['process_peak_rss_mib']=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024
        save(state_path,state)



WINDOWS = [dict(id='PRIMARY24_25',start=START,end=END),
    dict(id='H2024_1',start=START,end='2024-06-30 23:59:59'),
    dict(id='H2024_2',start='2024-07-01 00:00:00',end='2024-12-31 23:59:59'),
    dict(id='H2025_1',start='2025-01-01 00:00:00',end='2025-06-30 23:59:59'),
    dict(id='H2025_2',start='2025-07-01 00:00:00',end=END)]
BASE_SHA='c664f7169f95fd10b2b65301264319695ff4ec240b93032f4baf188dabdcecb0'
CONTROL_SHA='83bddbbb59a41e0f6b204a483a563348ac014460079a31a18845982a22c808bd'
CONTROL_NOTEBOOK_SHA='73b1985ad00463fdd5795b9a496ff26400744d0c7c83858f7e49857dee075757'
DK_HASHES={'plan': '1a90633fc480af4c4440b8ae6200dd4173c51e92af6bc07eccad4fbab31a3364', 'state': '6529786c2a9c8a37f517d92e7d10fc281b7fae8b89dc1b568e796e304958d5c8', 'results': 'b9b6e9178dacd820fff1492024d2849ee0f66578ca834ebf91dd1d305126bf2f'}


def control_evidence(plan,directory='.'):
    directory=Path(directory)
    if plan['candidate']!='M060' or plan['windows']!=WINDOWS or plan['control_notebook']['sha256']!=CONTROL_NOTEBOOK_SHA:
        raise ValueError('Register M060 and the exact M036 five-window control')
    if plan['base_cache']['sha256']!=BASE_SHA or plan['control_factor']['sha256']!=CONTROL_SHA:
        raise ValueError('Register exact M008 base and M036 scored factor bytes')
    if set(plan['control_evidence'])!=set(DK_HASHES):raise ValueError('Require all accepted DK evidence')
    docs={}
    for key,digest in DK_HASHES.items():
        item=plan['control_evidence'][key]
        if set(item)!={'file','sha256'} or Path(item['file']).name!=item['file'] or item['sha256']!=digest or sha(directory/item['file'])!=digest:
            raise ValueError('Accepted DK evidence differs: '+key)
        docs[key]=json.loads((directory/item['file']).read_bytes())
    previous,state,result=[docs[k] for k in ['plan','state','results']]
    if (state['status']!='complete' or result['status']!='complete' or state['plan_sha256']!=DK_HASHES['plan']
            or result['state_sha256']!=DK_HASHES['state'] or result['plan_sha256']!=DK_HASHES['plan']
            or result['completed']!=state['completed'] or result['factor_cache_provenance']!=state['factor_caches']
            or previous['control_notebook']!=plan['control_notebook'] or previous['baseline_notebook']!=plan['baseline_notebook']
            or previous['base_cache']!=plan['base_cache'] or previous['windows']!=WINDOWS
            or state['factor_caches']['M036']['sha256']!=CONTROL_SHA):
        raise ValueError('Accepted DK input, source, interval or actual evaluation lineage differs')
    return state


def validate_plan(plan):
    _validate_fixed(plan)
    control_evidence(plan)
    if sha(plan['control_factor']['file'])!=CONTROL_SHA:raise ValueError('Exact M036 scored input changed')
    metadata=json.loads(Path(plan['candidate_notebook']['file']).read_bytes())['metadata']['gifp']
    rank=plan['rank_training']
    if (rank['plan_id']!='zr-full135-all-rank-fit-20261026-em'
            or metadata['rank_training_plan_id']!=rank['plan_id']
            or metadata['rank_parameters_sha256']!=rank['parameters_sha256']
            or metadata['rank_training_provenance']!=rank['provenance']
            or metadata['replacement_heads']!=[[year,'gb'] for year in range(2022,2027)]
            or metadata['parent_notebook_sha256']!='aa13698198b11fddd754b4bc793984b016e1b553380ea375321348a060fa6644'):
        raise ValueError('Actual M060 source differs from accepted annual rank model lineage')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('plan')
    run(parser.parse_args().plan)
