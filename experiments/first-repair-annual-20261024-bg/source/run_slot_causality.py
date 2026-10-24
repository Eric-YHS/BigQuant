"""Compare repeated overlapping requests inside the authorized workspace."""

from datetime import datetime,timezone
import hashlib
import json
import os
from pathlib import Path
import resource
import sys
import time

from run_platform_validation import load_entry,recoverable,save


def run(plan_path):
    import numpy as np
    import pandas as pd
    import psutil
    from threadpoolctl import threadpool_limits

    path=Path(plan_path)
    plan=json.loads(path.read_text(encoding='utf-8'))
    fingerprint=hashlib.sha256(path.read_bytes()).hexdigest()
    state_path=Path(plan['plan_id']+'.state.json')
    if state_path.exists():
        previous=json.loads(state_path.read_text(encoding='utf-8'))
        if previous['plan_sha256']!=fingerprint:
            raise ValueError('Causality plan changed')
        if previous['status']=='complete':
            return
        if psutil.pid_exists(previous['pid']):
            process=psutil.Process(previous['pid'])
            if abs(process.create_time()-previous['process_created'])<.01:
                raise RuntimeError('The recorded process remains alive')
    script_hash=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    if script_hash!=plan['script_sha256']:
        raise ValueError('Registered causality source changed')
    process=psutil.Process()
    state=dict(plan_id=plan['plan_id'],plan_sha256=fingerprint,script_sha256=script_hash,
               pid=os.getpid(),process_created=process.create_time(),status='running',completed=[])
    save(state_path,state)
    try:
        with threadpool_limits(limits=1):
            for item in plan['candidates']:
                namespace,digest=load_entry(Path(item['notebook']))
                if digest!=item['notebook_sha256']:
                    raise ValueError('Registered notebook changed')
                def compute(first,last):
                    attempt=0
                    while True:
                        try:
                            return namespace['main']({'bar1m':'cpt_gifp_2026_stock_bar1m'},first,last)
                        except Exception as error:
                            if any(word in str(error).lower() for word in ('out of memory','memory limit')) or not recoverable(error):
                                raise
                            attempt+=1
                            time.sleep(min(30,2**min(attempt,5)))
                begin=time.perf_counter()
                state.update(current_case=item['experiment']+'-reference')
                save(state_path,state)
                reference=compute(plan['start'],plan['end'])
                checks=[]
                for label,first,last in [('prefix',plan['start'],plan['prefix_end']),('suffix',plan['suffix_start'],plan['end'])]:
                    state.update(current_case=item['experiment']+'-'+label)
                    save(state_path,state)
                    actual=compute(first,last)
                    expected=reference.loc[reference.date.between(first,last)]
                    keys=['date','instrument']
                    compared=expected.merge(actual,on=keys,how='outer',suffixes=('_reference','_repeat'),validate='one_to_one',indicator=True)
                    if not compared['_merge'].eq('both').all():
                        raise ValueError('Overlapping requests have different output keys')
                    delta=np.abs(compared.factor_reference-compared.factor_repeat)
                    maximum=float(delta.max()) if len(delta) else 0.
                    if not np.isfinite(maximum) or maximum>plan['absolute_tolerance']:
                        raise ValueError('Overlapping outputs changed beyond the registered tolerance')
                    train_fields=('cutoff','training_rows','training_days','trained','trained_slots','feature_count',
                                  'slot_training_sections','latest_origin','latest_endpoint','history_kind','snapshot_cutoff')
                    audit_key='year_model_audit' if 'year_model_audit' in reference.attrs else 'slot_model_audit'
                    audit={month['cutoff']:{key:month[key] for key in train_fields if key in month}
                           for month in reference.attrs[audit_key]}
                    for month in actual.attrs[audit_key]:
                        if {key:month[key] for key in train_fields if key in month}!=audit[month['cutoff']]:
                            raise ValueError('The same monthly fit depends on request boundaries')
                    checks.append(dict(request=label,start=first,end=last,rows=len(compared),max_absolute_difference=maximum,
                                       monthly_training_audits_equal=True))
                state['completed'].append(dict(experiment=item['experiment'],notebook_sha256=digest,checks=checks,
                                                compute_seconds=time.perf_counter()-begin))
                save(state_path,state)
        state.update(status='complete',process_peak_rss_mb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,
                     completed_at=datetime.now(timezone.utc).isoformat())
        save(state_path,state)
    except Exception as error:
        state.update(status='failed',error_type=type(error).__name__,error=str(error))
        save(state_path,state)
        raise


if __name__=='__main__':
    run(sys.argv[1])
