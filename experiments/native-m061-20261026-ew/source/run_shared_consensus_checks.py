"""Check actual request causality against exactly scored shared-kernel algorithm rows."""

import gc
import json
import os
from pathlib import Path
import sys
import time

from run_full135_research import sha
from run_platform_validation import load_entry, recoverable, save, stamp
from run_shared_m055_capture import checked, SCOPE
from run_shared_consensus_research import validate_plan as validate_research_plan, WINDOWS, SPECS
from run_zr_refit_checks import compare_frames


REQUESTS = [dict(id='PRE_MODEL_2021', start='2021-01-04 00:00:00', end='2021-01-08 23:59:59',
                 prefix_end='2021-01-05 23:59:59', suffix_start='2021-01-07 10:00:00'),
            dict(id='FIRST_EARLY_MODEL_2022', start='2022-02-01 00:00:00', end='2022-02-10 23:59:59',
                 prefix_end='2022-02-04 23:59:59', suffix_start='2022-02-08 10:00:00'),
            dict(id='EARLY_TO_ORIGINAL_2024', start='2024-01-26 00:00:00', end='2024-02-08 23:59:59',
                 prefix_end='2024-01-31 23:59:59', suffix_start='2024-02-07 10:00:00')]


def scored_evidence(plan):
    research = json.loads(checked(plan['research_plan']).read_bytes())
    validate_research_plan(research)
    path = Path(plan['research_state']); state = json.loads(path.read_bytes())
    if (state['status'] != 'complete' or state['plan_sha256'] != plan['research_plan']['sha256']
            or state['validation_kind'] != 'shared_kernel_replay'):
        raise ValueError('Complete actual registered shared-kernel research is required')
    expected = [(identity, window) for identity in research['candidates'] for window in WINDOWS]
    if len(state['completed']) != len(expected): raise ValueError('All twenty official research cases are required')
    import math
    metrics = {'ic_mean', 'ic_ir', 'sharpe_ratio', 'turnover', 'max_drawdown'}
    for actual, (identity, window) in zip(state['completed'], expected):
        if (actual['case_id'] != identity + '-' + window['id'] or actual['experiment'] != identity
                or any(actual[k] != window[k] for k in ['start', 'end'])
                or actual['notebook_sha256'] != research['candidates'][identity]['sha256']
                or actual['factor_sha256'] != state['factor_caches'][identity]['sha256']
                or set(actual['metrics']) != metrics or not all(math.isfinite(v) for v in actual['metrics'].values())):
            raise ValueError('Actual scored inputs, windows or five official metrics differ')
    for identity in SPECS:
        item = state['factor_caches'][identity]; checked(item)
        if (item['sections'] != 19376 or not item['coverage_validated']
                or item['notebook_sha256'] != research['candidates'][identity]['sha256']):
            raise ValueError('Exact scored candidate five-year grid is required')
    return research, state, sha(path)


def run(plan_path):
    import dai
    import pandas as pd
    import psutil
    from threadpoolctl import threadpool_limits
    plan_path = Path(plan_path); plan = json.loads(plan_path.read_bytes())
    if plan['requests'] != REQUESTS or plan['absolute_tolerance'] != 1e-7:
        raise ValueError('Keep every registered actual boundary request and equality tolerance')
    for name, digest in plan['sources'].items():
        if sha(name) != digest: raise ValueError('Shared algorithm checks source changed: ' + name)
    research, scored, scored_hash = scored_evidence(plan)
    state_path = Path(plan['plan_id'] + '.state.json')
    if state_path.exists(): raise ValueError('Review the existing actual request-check registration')
    state = dict(plan_id=plan['plan_id'], plan_sha256=sha(plan_path), status='running',
        started_at=stamp(), pid=os.getpid(), process_created=psutil.Process().create_time(),
        validation_kind='actual_short_native_requests_plus_shared_kernel_five_year_replay',
        research_state_sha256=scored_hash, source_proofs=scored['source_proofs'], candidates={})
    save(state_path, state)
    def retry(fn):
        attempt = 0
        while True:
            try: return fn()
            except Exception as error:
                if not recoverable(error): raise
                attempt += 1; time.sleep(min(30, 2 ** min(attempt, 5)))
    try:
        with threadpool_limits(limits=1):
            for identity, item in research['candidates'].items():
                namespace, digest = load_entry(checked(item))
                replay = pd.read_parquet(checked(scored['factor_caches'][identity]))
                candidate = dict(notebook_sha256=digest, scored_factor=scored['factor_caches'][identity],
                                 requests=[], full_scope_validation_kind='shared_kernel_replay')
                state['candidates'][identity] = candidate
                for request in REQUESTS:
                    state.update(phase='actual_native_request', current_candidate=identity, current_request=request['id']); save(state_path, state)
                    began = time.perf_counter()
                    def compute(first, last):
                        return retry(lambda: namespace['main'](research['datasources'], first, last))
                    reference = compute(request['start'], request['end'])
                    pool = retry(lambda: dai.query('SELECT date, instrument FROM cpt_gifp_2026_instruments',
                        filters={'date': [request['start'], request['end']]}).df())
                    pool['instrument'] = pool.instrument.astype(str)
                    namespace['validate_factor'](reference, pool, request['start'], request['end'])
                    replay_part = replay.loc[replay.date.between(request['start'], request['end'])]
                    replay_comparison = compare_frames(replay_part, reference, 1e-7, 'Exact scored replay versus actual native request')
                    comparisons = []
                    for label, first, last in [('prefix', request['start'], request['prefix_end']),
                                               ('intraday_suffix', request['suffix_start'], request['end'])]:
                        actual = compute(first, last)
                        expected = reference.loc[reference.date.between(first, last)]
                        comparisons.append(dict(request=label, **compare_frames(expected, actual, 1e-7, 'Actual request causality')))
                    candidate['requests'].append(dict(request_id=request['id'], start=request['start'], end=request['end'],
                        rows=len(reference), sections=int(reference.date.nunique()), coverage_validated=True,
                        scored_input_comparison=replay_comparison, checks=comparisons, compute_seconds=time.perf_counter() - began))
                    save(state_path, state); del reference, pool, replay_part, actual, expected; gc.collect()
                del replay; gc.collect()
            state.update(status='complete', phase='complete', completed_at=stamp())
    except Exception as error:
        state.update(status='failed', error_type=type(error).__name__, error=str(error)); raise
    finally: save(state_path, state)


if __name__ == '__main__': run(sys.argv[1])
