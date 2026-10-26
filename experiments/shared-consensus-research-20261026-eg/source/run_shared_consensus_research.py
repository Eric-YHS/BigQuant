"""Score exact packaged M057/M058 algorithms through a proven shared market kernel."""

import ast
import contextlib
import gc
import hashlib
import io
import json
import os
from pathlib import Path
import sys
import time

from run_full135_research import sha, source, parse_metrics
from run_platform_validation import Tee, load_entry, recoverable, save, stamp
from run_shared_m055_capture import (PARENT_SHA, SCOPE, KEYS, COMPONENTS, checked,
    native_evidence, bounded_provider, frame_contract)


SPECS = {'M057': {'mode': 'bounded_heads', 'scale': 1.},
         'M058': {'mode': 'bounded_heads', 'scale': 2.}}
CANDIDATE_SHA = {'M057': '319471f14745a71d61c88c2fd499f53375d329bf718a2a998be706fdbd937e6c',
                 'M058': '8a4179ea4369ed5ed4d836dd32c90967bd0132639297366e0577b2c2eec50b89'}
WINDOWS = [dict(id='PRIMARY22_23', start='2022-01-01 00:00:00', end='2023-12-31 23:59:59'),
           dict(id='PRIMARY24_25', start='2024-01-01 00:00:00', end=SCOPE['end'])]
WINDOWS += [dict(id='H%d_%d' % (year, half), start='%d-%s 00:00:00' % (year, '01-01' if half == 1 else '07-01'),
                 end=('%d-06-30 23:59:59' % year if half == 1 else
                      SCOPE['end'] if year == 2025 else '%d-12-31 23:59:59' % year))
            for year in range(2022, 2026) for half in [1, 2]]


def packaged_source_proof(parent, candidate, identity, helper):
    """Require the complete frozen parent, exact helper, spec and packaged main."""
    helper_node = next(n for n in ast.parse(helper).body if isinstance(n, ast.FunctionDef) and n.name == 'consensus_blend')
    main = '''\ndef main(datasources,start_date,end_date):
    start,end = _bounds(start_date,end_date)
    base = _base_main(datasources,start.normalize(),end)
    components = tree_components_main(datasources,start.normalize(),end)
    result = consensus_blend(base,components,CONSENSUS_SPEC)
    return result.loc[result.date.ge(start) & result.date.le(end)].reset_index(drop=True)
'''
    suffix = ('\n\n' + ast.get_source_segment(helper, helper_node) + '\n\nCONSENSUS_SPEC = '
              + repr(SPECS[identity]) + '\n' + main)
    if candidate != parent + suffix:
        raise ValueError('Candidate changes the parent kernel, helper, specification or packaged main')
    return dict(complete_parent_source_equal=True, parent_source_sha256=hashlib.sha256(parent.encode()).hexdigest(),
                combination_function_ast_sha256=hashlib.sha256(ast.dump(helper_node, include_attributes=False).encode()).hexdigest(),
                actual_packaged_main_used=True, spec=SPECS[identity])


def validated_capture(plan):
    """Follow the capture plan/state/file hashes, retaining all parent evidence gates."""
    registration = json.loads(checked(plan['capture_plan']).read_bytes())
    parent = native_evidence(registration['native_parent'])
    state_path = Path(plan['capture_state']); state = json.loads(state_path.read_bytes())
    if (state['status'] != 'complete' or state['plan_sha256'] != plan['capture_plan']['sha256']
            or state['native_parent'] != parent or state['validation_kind'] != 'shared_kernel_replay'):
        raise ValueError('Complete exact shared-capture evidence is required')
    if (not state['coverage']['coverage_validated'] or state['coverage']['sections'] != 19376
            or state['coverage']['output_columns'] != KEYS + ['factor']):
        raise ValueError('Shared-capture coverage is incomplete')
    if [c['label'] for c in state['comparisons']] != ['early_scored', 'late_scored']:
        raise ValueError('Both scored parent input comparisons are required')
    for result in state['comparisons']:
        if not result['keys_equal'] or not 0 <= result['max_absolute_difference'] <= 1e-7:
            raise ValueError('Shared parent scored-input equality failed')
    for item in state['files'].values(): checked(item)
    return registration, state, sha(state_path)


def validate_plan(plan):
    if plan['windows'] != WINDOWS or set(plan['candidates']) != set(SPECS):
        raise ValueError('Keep both registered algorithms and all ten official research windows')
    if plan['datasources'] != {'bar1m': 'cpt_gifp_2026_stock_bar1m'}:
        raise ValueError('Register the authorized market mapping')
    for name, digest in plan['sources'].items():
        if sha(name) != digest: raise ValueError('Shared research source changed: ' + name)
    registration, state, state_hash = validated_capture(plan)
    parent = source(checked(registration['parent_notebook']))
    helper = checked(plan['combination_helper']).read_text(encoding='utf-8')
    proofs = {}
    for identity, item in plan['candidates'].items():
        if item['sha256'] != CANDIDATE_SHA[identity]: raise ValueError('Registered algorithm bytes differ')
        proofs[identity] = packaged_source_proof(parent, source(checked(item)), identity, helper)
    return registration, state, state_hash, proofs


def run(plan_path):
    import dai
    import pandas as pd
    import psutil
    from bigmodule import M
    from threadpoolctl import threadpool_limits
    plan_path = Path(plan_path); plan = json.loads(plan_path.read_bytes())
    capture, caches, cache_hash, proofs = validate_plan(plan)
    state_path = Path(plan['plan_id'] + '.state.json')
    if state_path.exists(): raise ValueError('Review the registered research state before another attempt')
    state = dict(plan_id=plan['plan_id'], plan_sha256=sha(plan_path), status='running', started_at=stamp(),
                 pid=os.getpid(), process_created=psutil.Process().create_time(),
                 validation_kind='shared_kernel_replay', capture_state_sha256=cache_hash,
                 source_proofs=proofs, factor_caches={}, completed=[])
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
            base = pd.read_parquet(caches['files']['base']['file'])
            components = pd.read_parquet(caches['files']['components']['file'])
            frame_contract(base, KEYS + ['factor'], SCOPE)
            frame_contract(components, KEYS + ['factor'] + COMPONENTS, dict(start='2022-02-01', end=SCOPE['end']))
            pool = retry(lambda: dai.query('SELECT date, instrument FROM cpt_gifp_2026_instruments',
                         filters={'date': [SCOPE['start'], SCOPE['end']]}).df())
            pool['instrument'] = pool.instrument.astype(str)
            for identity, item in plan['candidates'].items():
                namespace, _ = load_entry(checked(item))
                namespace['_base_main'] = bounded_provider(base, plan['datasources'], SCOPE)
                namespace['tree_components_main'] = bounded_provider(components, plan['datasources'], SCOPE)
                state.update(phase='actual_packaged_main_shared_kernel_replay', current_candidate=identity); save(state_path, state)
                frame = namespace['main'](plan['datasources'], SCOPE['start'], SCOPE['end'])
                frame_contract(frame, KEYS + ['factor'], SCOPE)
                namespace['validate_factor'](frame, pool, SCOPE['start'], SCOPE['end'])
                if frame.date.nunique() != 19376: raise ValueError('Candidate omitted official five-year sections')
                target = Path(plan['plan_id'] + '-' + identity + '-factor.parquet')
                if target.exists(): raise ValueError('An unregistered candidate replay file exists')
                frame.to_parquet(target, index=False)
                state['factor_caches'][identity] = dict(file=str(target), sha256=sha(target), rows=len(frame),
                    sections=int(frame.date.nunique()), notebook_sha256=item['sha256'], coverage_validated=True,
                    yearly_coverage=[dict(year=int(y), rows=len(p), sections=int(p.date.nunique()))
                                     for y, p in frame.groupby(frame.date.dt.year)])
                save(state_path, state)
                for window in WINDOWS:
                    part = frame.loc[frame.date.between(window['start'], window['end'])].copy()
                    state.update(phase='official_evaluation', current_case=identity + '-' + window['id']); save(state_path, state)
                    def evaluate():
                        log = io.StringIO()
                        with contextlib.redirect_stdout(Tee(sys.stdout, log)), contextlib.redirect_stderr(Tee(sys.stderr, log)):
                            output = M.gifp_eval.v1(factor_data=part, show=False)
                        metrics = parse_metrics(log.getvalue()); del output; return metrics
                    began = time.perf_counter(); metrics = retry(evaluate)
                    state['completed'].append(dict(case_id=identity + '-' + window['id'], experiment=identity,
                        start=window['start'], end=window['end'], metrics=metrics, rows=len(part),
                        sections=int(part.date.nunique()), notebook_sha256=item['sha256'],
                        factor_sha256=state['factor_caches'][identity]['sha256'],
                        evaluation_seconds=time.perf_counter() - began, completed_at=stamp(),
                        role='previously_observed_retrospective_research'))
                    save(state_path, state); del part; gc.collect()
                del frame; gc.collect()
            state.update(status='complete', phase='complete', current_case=None, completed_at=stamp())
    except Exception as error:
        state.update(status='failed', error_type=type(error).__name__, error=str(error)); raise
    finally: save(state_path, state)


if __name__ == '__main__': run(sys.argv[1])
