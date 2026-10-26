"""Build the three queue-recovery feature columns in the authorized GIFP space.

Plan: plan_id, script_sha256, helper {path,sha256}, datasources {bar1m},
start, end, cache_directory. Monthly feature rows remain in that cloud cache;
state files contain aggregate quality and file fingerprints.
"""

import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import time

import pandas as pd


def sha(path):
    digest=hashlib.sha256()
    with Path(path).open('rb') as handle:
        for block in iter(lambda:handle.read(1024*1024),b''):
            digest.update(block)
    return digest.hexdigest()


def save(path,value):
    path=Path(path)
    temporary=path.with_suffix(path.suffix+'.tmp')
    temporary.write_text(json.dumps(value,indent=2,ensure_ascii=False)+'\n',encoding='utf-8')
    temporary.replace(path)


def quality_summary(frame,features):
    values=frame[features]
    finite=values.notna().all(axis=1)
    usable=frame.loc[finite]
    return dict(rows=len(frame),sections=int(frame.date.nunique()),
        finite_feature_rows=int(finite.sum()),missing_feature_rows=int((~finite).sum()),
        source_minutes=int(frame.source_minutes.sum()),valid_triples=int(frame.valid_triples.sum()),
        quote_stable_triples=int(frame.quote_stable_triples.sum()),
        nonzero_recovery_rows=int(usable.recovery_strength15.gt(0).sum()),
        all_zero_signed_sections=int(usable.groupby('date').signed_recovery15.apply(lambda x:x.eq(0).all()).sum()),
        min_source_minutes=int(frame.source_minutes.min()) if len(frame) else None,
        min_valid_triples=int(frame.valid_triples.min()) if len(frame) else None)


def run(plan_path,query=None):
    plan_path=Path(plan_path)
    plan=json.loads(plan_path.read_text(encoding='utf-8'))
    if sha(__file__)!=plan['script_sha256'] or sha(plan['helper']['path'])!=plan['helper']['sha256']:
        raise ValueError('Registered queue builder or helper source changed')
    spec=importlib.util.spec_from_file_location('registered_queue_replenishment',plan['helper']['path'])
    helper=importlib.util.module_from_spec(spec);spec.loader.exec_module(helper)
    first,last=helper.request_bounds(plan['start'],plan['end'])
    context=dict(plan_sha256=sha(plan_path),script_sha256=sha(__file__),helper_sha256=plan['helper']['sha256'],
        datasources=plan['datasources'],start=str(first),end=str(last),features=helper.FEATURES,
        minimum_valid_triples=8,source_policy='0931..1129/1301..1459; full first day; same-session exact-minute lag',
        formula='same-quote min(loss,refill) bid-minus-ask and bid-plus-ask; stable triple count/source minute count')
    cache=Path(plan['cache_directory']);cache.mkdir(parents=True,exist_ok=True)
    manifest_path=cache/'manifest.json'
    if manifest_path.exists():
        manifest=json.loads(manifest_path.read_text(encoding='utf-8'))
        if manifest['context']!=context:
            raise ValueError('Existing queue cache belongs to different source, formula or interval')
    else:
        manifest=dict(context=context,months={})
    state_path=Path(plan['plan_id']+'.state.json')
    state=dict(plan_id=plan['plan_id'],status='running',context=context,months=[])
    save(state_path,state)
    from run_platform_validation import recoverable
    try:
        for month in pd.date_range(first.normalize().replace(day=1),last.normalize(),freq='MS'):
            begin=max(first,month)
            end=min(last,month+pd.offsets.MonthBegin(1)-pd.Timedelta(microseconds=1))
            key=month.strftime('%Y%m');target=cache/(key+'.parquet')
            if target.exists():
                record=manifest['months'].get(key)
                if record is None or sha(target)!=record['sha256'] or (record['start'],record['end'])!=(str(begin),str(end)):
                    raise ValueError('Queue monthly cache is modified or unregistered')
            else:
                attempt=0;started=time.perf_counter()
                while True:
                    try:
                        frame=helper.fetch_features(plan['datasources'],begin,end,query=query,include_quality=True)
                        break
                    except Exception as error:
                        if not recoverable(error):
                            raise
                        attempt+=1;time.sleep(min(30,2**min(attempt,5)))
                temporary=target.with_suffix('.tmp.parquet')
                frame.to_parquet(temporary,index=False);temporary.replace(target)
                record=dict(start=str(begin),end=str(end),sha256=sha(target),quality=quality_summary(frame,helper.FEATURES),
                    compute_seconds=time.perf_counter()-started)
                manifest['months'][key]=record;save(manifest_path,manifest)
            state['months'].append(dict(month=key,**record));save(state_path,state)
            print(json.dumps(dict(event='queue_feature_month_complete',month=key,**record['quality'])),flush=True)
        state['status']='complete';save(state_path,state)
    except Exception as error:
        state.update(status='failed',error_type=type(error).__name__,error=str(error));save(state_path,state)
        raise
    return state


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('plan')
    run(parser.parse_args().plan)
