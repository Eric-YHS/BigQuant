"""Evaluate actual M063 packaged replay against the actual captured M055 control."""

import contextlib
import gc
import io
import json
import os
from pathlib import Path
import sys
import time

from run_full135_research import sha, parse_metrics
from run_platform_validation import Tee, load_entry, recoverable, save, stamp
from shared_trimmed_m063 import (validate_plan, WINDOWS, SCOPE, KEYS, PARENT_SHA, checked,
    frame_contract, bounded_provider, research_records)


def run(plan_path):
    import dai
    import pandas as pd
    import psutil
    from bigmodule import M
    from threadpoolctl import threadpool_limits
    plan_path = Path(plan_path); plan = json.loads(plan_path.read_bytes())
    registration, capture, capture_hash, proof = validate_plan(plan)
    state_path = Path(plan['plan_id'] + '.state.json')
    if state_path.exists(): raise ValueError('Review the existing trimmed research identity')
    state = dict(plan_id=plan['plan_id'], plan_sha256=sha(plan_path), status='running', started_at=stamp(),
        pid=os.getpid(), process_created=psutil.Process().create_time(), validation_kind='shared_kernel_replay',
        parent_native=capture['native_parent'], capture_state_sha256=capture_hash, source_proof=proof,
        factor_caches={}, completed=[])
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
            namespace, _ = load_entry(checked(plan['candidate_notebook']))
            base = pd.read_parquet(checked(capture['files']['base']))
            components = pd.read_parquet(checked(capture['files']['components']))
            namespace['_base_main'] = bounded_provider(base, plan['datasources'], SCOPE)
            namespace['tree_components_main'] = bounded_provider(components, plan['datasources'], SCOPE)
            state.update(phase='actual_packaged_main_shared_kernel_replay'); save(state_path, state)
            factor = namespace['main'](plan['datasources'], SCOPE['start'], SCOPE['end'])
            frame_contract(factor, KEYS + ['factor'], SCOPE)
            pool = retry(lambda: dai.query('SELECT date, instrument FROM cpt_gifp_2026_instruments',
                filters={'date': [SCOPE['start'], SCOPE['end']]}).df())
            pool['instrument'] = pool.instrument.astype(str)
            namespace['validate_factor'](factor, pool, SCOPE['start'], SCOPE['end'])
            if factor.date.nunique() != 19376: raise ValueError('Trimmed replay omitted official five-year sections')
            target = Path(plan['plan_id'] + '-M063-factor.parquet')
            if target.exists(): raise ValueError('An unregistered trimmed factor output exists')
            factor.to_parquet(target, index=False)
            state['factor_caches']['M063'] = dict(file=str(target), sha256=sha(target), rows=len(factor),
                sections=int(factor.date.nunique()), notebook_sha256=plan['candidate_notebook']['sha256'],
                coverage_validated=True, yearly_coverage=[dict(year=int(y), rows=len(p), sections=int(p.date.nunique()))
                                                        for y, p in factor.groupby(factor.date.dt.year)])
            # Release the large shared inputs before official evaluation allocates its own arrays.
            del namespace, base, components, pool; gc.collect()
            control = pd.read_parquet(checked(capture['files']['M055']))
            frame_contract(control, KEYS + ['factor'], SCOPE)
            state['factor_caches']['M055'] = dict(capture['files']['M055'], notebook_sha256=PARENT_SHA,
                coverage_validated=True, validation_kind='actual_parent_packaged_main_shared_kernel_replay')
            save(state_path, state)
            for window in WINDOWS:
                for identity, full in [('M055', control), ('M063', factor)]:
                    part = full.loc[full.date.between(window['start'], window['end'])].copy()
                    state.update(phase='official_evaluation', current_case=identity + '-' + window['id']); save(state_path, state)
                    def evaluate():
                        log = io.StringIO()
                        with contextlib.redirect_stdout(Tee(sys.stdout, log)), contextlib.redirect_stderr(Tee(sys.stderr, log)):
                            output = M.gifp_eval.v1(factor_data=part, show=False)
                        metrics = parse_metrics(log.getvalue()); del output; return metrics
                    began = time.perf_counter(); metrics = retry(evaluate)
                    state['completed'].append(dict(case_id=identity + '-' + window['id'], experiment=identity,
                        start=window['start'], end=window['end'], metrics=metrics, rows=len(part),
                        sections=int(part.date.nunique()), notebook_sha256=state['factor_caches'][identity]['notebook_sha256'],
                        factor_sha256=state['factor_caches'][identity]['sha256'], evaluation_seconds=time.perf_counter() - began,
                        completed_at=stamp(), role='previously_observed_retrospective_research'))
                    save(state_path, state); del part; gc.collect()
            state.update(status='complete', phase='complete', current_case=None, completed_at=stamp())
            research_records(plan, state, capture, capture_hash, proof)
    except Exception as error:
        state.update(status='failed', error_type=type(error).__name__, error=str(error)); raise
    finally: save(state_path, state)


if __name__ == '__main__': run(sys.argv[1])
