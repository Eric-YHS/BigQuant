"""Profile a full entry request and export coverage and dated model audits."""

from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import resource
import sys
import time

from run_platform_validation import load_entry, recoverable, save


def run(plan_path):
    import psutil
    from threadpoolctl import threadpool_limits

    path=Path(plan_path)
    plan=json.loads(path.read_text(encoding='utf-8'))
    fingerprint=hashlib.sha256(path.read_bytes()).hexdigest()
    digest=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    if digest!=plan['script_sha256']:
        raise ValueError('Registered profile implementation changed')
    state_path=Path(plan['plan_id']+'.state.json')
    if state_path.exists():
        prior=json.loads(state_path.read_text(encoding='utf-8'))
        if prior['plan_sha256']!=fingerprint:
            raise ValueError('Profile plan changed')
        if prior['status']=='complete':
            return
        if prior['status']=='failed':
            raise ValueError('Review the recorded profile failure before a new plan')
        try:
            process=psutil.Process(prior['pid'])
            if abs(process.create_time()-prior['process_created'])<.01 and process.is_running():
                raise RuntimeError('Recorded profile process remains alive')
        except psutil.NoSuchProcess:
            pass
    namespace,notebook_digest=load_entry(Path(plan['notebook']))
    if notebook_digest!=plan['notebook_sha256']:
        raise ValueError('Registered candidate changed')
    process=psutil.Process()
    state=dict(plan_id=plan['plan_id'],plan_sha256=fingerprint,script_sha256=digest,
               notebook_sha256=notebook_digest,pid=os.getpid(),process_created=process.create_time(),
               status='running',phase='factor',current_case=plan['experiment']+'-FULL',
               started_at=datetime.now(timezone.utc).isoformat(),completed=[])
    save(state_path,state)
    begin=time.perf_counter()
    try:
        with threadpool_limits(limits=1):
            attempts=0
            while True:
                try:
                    frame=namespace['main'](plan['datasources'],plan['start'],plan['end'])
                    break
                except Exception as error:
                    message=str(error).lower()
                    if isinstance(error,MemoryError) or any(word in message for word in ('out of memory','memory limit','bad_alloc')) or not recoverable(error):
                        raise
                    attempts+=1
                    delay=min(30,2**min(attempts,5))
                    state.update(retry=attempts,retry_seconds=delay)
                    save(state_path,state)
                    time.sleep(delay)
        counts=frame.groupby('date',observed=True).size()
        yearly=[]
        for year,part in frame.groupby(frame.date.dt.year):
            yearly.append(dict(year=int(year),rows=len(part),sections=int(part.date.nunique())))
        state.update(status='complete',phase='complete',rows=len(frame),sections=len(counts),
                     min_rows_per_section=int(counts.min()),yearly_coverage=yearly,
                     year_model_audit=frame.attrs['year_model_audit'],
                     compute_seconds=time.perf_counter()-begin,
                     factor_return_rss_mb=process.memory_info().rss/2**20,
                     completed_at=datetime.now(timezone.utc).isoformat())
    except Exception as error:
        state.update(status='failed',error_type=type(error).__name__,error=str(error).splitlines()[0][:300])
        raise
    finally:
        state['process_peak_rss_mb']=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024
        save(state_path,state)


if __name__=='__main__':
    run(sys.argv[1])
