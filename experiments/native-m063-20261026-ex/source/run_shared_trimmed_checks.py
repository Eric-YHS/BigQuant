"""Check three real M063 requests and causal overlaps against exact scored rows."""

import gc
import json
import os
from pathlib import Path
import sys
import time

from run_full135_research import sha
from run_platform_validation import load_entry, recoverable, save, stamp
from run_zr_refit_checks import compare_frames
from shared_trimmed_m063 import validate_plan, research_records, REQUESTS, checked


def run(plan_path):
    import dai
    import pandas as pd
    import psutil
    from threadpoolctl import threadpool_limits
    plan_path = Path(plan_path); plan = json.loads(plan_path.read_bytes())
    if plan['requests'] != REQUESTS or plan['absolute_tolerance'] != 1e-7:
        raise ValueError('Keep all fixed M063 actual request checks')
    for name, digest in plan['sources'].items():
        if sha(name) != digest: raise ValueError('Trimmed native request source changed: ' + name)
    research = json.loads(checked(plan['research_plan']).read_bytes())
    registration, capture, capture_hash, proof = validate_plan(research)
    research_path = Path(plan['research_state']); scored = json.loads(research_path.read_bytes())
    if scored['plan_sha256'] != plan['research_plan']['sha256']: raise ValueError('Trimmed scored research plan differs')
    factor = research_records(research, scored, capture, capture_hash, proof)
    replay = pd.read_parquet(checked(factor))
    state_path = Path(plan['plan_id'] + '.state.json')
    if state_path.exists(): raise ValueError('Review the existing M063 actual request state')
    state = dict(plan_id=plan['plan_id'], plan_sha256=sha(plan_path), status='running', started_at=stamp(),
        pid=os.getpid(), process_created=psutil.Process().create_time(),
        validation_kind='actual_short_native_requests_plus_shared_kernel_five_year_replay',
        research_state_sha256=sha(research_path), source_proof=proof, notebook_sha256=factor['notebook_sha256'],
        scored_factor=factor, requests=[])
    save(state_path, state)
    namespace, _ = load_entry(checked(research['candidate_notebook']))
    def retry(fn):
        attempt = 0
        while True:
            try: return fn()
            except Exception as error:
                if not recoverable(error): raise
                attempt += 1; time.sleep(min(30, 2 ** min(attempt, 5)))
    try:
        with threadpool_limits(limits=1):
            for request in REQUESTS:
                state.update(phase='actual_native_request', current_request=request['id']); save(state_path, state)
                began = time.perf_counter()
                def compute(first, last): return retry(lambda: namespace['main'](research['datasources'], first, last))
                actual = compute(request['start'], request['end'])
                pool = retry(lambda: dai.query('SELECT date, instrument FROM cpt_gifp_2026_instruments',
                    filters={'date': [request['start'], request['end']]}).df())
                pool['instrument'] = pool.instrument.astype(str)
                namespace['validate_factor'](actual, pool, request['start'], request['end'])
                expected = replay.loc[replay.date.between(request['start'], request['end'])]
                matched = compare_frames(expected, actual, 1e-7, 'M063 actual native versus exact scored replay')
                overlaps = []
                for label, first, last in [('prefix', request['start'], request['prefix_end']),
                                           ('intraday_suffix', request['suffix_start'], request['end'])]:
                    repeated = compute(first, last)
                    overlaps.append(dict(request=label, **compare_frames(actual.loc[actual.date.between(first, last)],
                        repeated, 1e-7, 'M063 actual native request causality')))
                state['requests'].append(dict(request_id=request['id'], start=request['start'], end=request['end'],
                    rows=len(actual), sections=int(actual.date.nunique()), coverage_validated=True,
                    scored_input_comparison=matched, checks=overlaps, compute_seconds=time.perf_counter() - began))
                save(state_path, state); del actual, pool, expected, repeated; gc.collect()
            state.update(status='complete', phase='complete', completed_at=stamp())
    except Exception as error:
        state.update(status='failed', error_type=type(error).__name__, error=str(error)); raise
    finally: save(state_path, state)


if __name__ == '__main__': run(sys.argv[1])
