"""Capture actual M055 opinions and prove a five-year shared-kernel replay in GIFP."""

import gc
import hashlib
import json
import os
from pathlib import Path
import sys
import time

from run_full135_research import sha, source, base_prefix
from run_platform_validation import load_entry, recoverable, save, stamp
from run_zr_refit_checks import compare_frames


PARENT_SHA = 'aa13698198b11fddd754b4bc793984b016e1b553380ea375321348a060fa6644'
BASE_SHA = '82adccfc4b051af6107dcb437a91f4782cb68d7727c74008c40b7bc7f516a34c'
CONTROL_SHA = '73b1985ad00463fdd5795b9a496ff26400744d0c7c83858f7e49857dee075757'
SCOPE = dict(start='2021-01-01 00:00:00', end='2025-12-30 23:59:59')
EARLY = dict(start='2022-02-01 00:00:00', end='2024-01-31 23:59:59')
LATE = dict(start='2024-02-01 00:00:00', end=SCOPE['end'])
KEYS = ['date', 'instrument']
COMPONENTS = ['c_lin', 'c_gb', 'c_clf5', 'c_clf12', 'c_clf25', 'c_book']


def checked(item):
    if sha(item['file']) != item['sha256']:
        raise ValueError('Registered shared-kernel input changed: ' + item['file'])
    return Path(item['file'])


def native_evidence(spec):
    """Require the completed, unweakened parent native plan and all actual checks."""
    plan = json.loads(checked(spec['plan']).read_bytes())
    state_path = Path(spec['state'])
    state = json.loads(state_path.read_bytes())
    if (plan['experiment'] != 'M055' or plan['notebook_sha256'] != PARENT_SHA
            or state['status'] != 'complete' or state['plan_sha256'] != spec['plan']['sha256']
            or state['notebook_sha256'] != PARENT_SHA or state['script_sha256'] != plan['script_sha256']):
        raise ValueError('Complete actual M055 native evidence is required')
    requests = state['completed']
    if [r['request_id'] for r in requests] != [r['id'] for r in plan['requests']] or len(requests) != 3:
        raise ValueError('All three actual parent native requests are required')
    for expected, actual in zip(plan['requests'], requests):
        if any(actual[k] != expected[k] for k in ['start', 'end']):
            raise ValueError('Parent native request interval changed')
        if [c['request'] for c in actual['checks']] != ['prefix', 'intraday_suffix']:
            raise ValueError('Parent native overlap checks are incomplete')
        for comparison in actual['checks']:
            if comparison['rows'] <= 0 or not 0 <= comparison['max_absolute_difference'] <= 1e-7:
                raise ValueError('Parent native overlap comparison failed')
    scope = state['scope']
    if (any(scope[k] != SCOPE[k] for k in SCOPE) or scope['sections'] != 19376
            or not scope['coverage_validated'] or scope['output_columns'] != KEYS + ['factor']
            or {r['year'] for r in scope['yearly_coverage']} != set(range(2021, 2026))):
        raise ValueError('Parent actual native five-year coverage is incomplete')
    for key in ['scored_input_comparison', 'late_control_comparison']:
        comparison = scope[key]
        if (not comparison['keys_equal'] or comparison['rows'] <= 0
                or not 0 <= comparison['max_absolute_difference'] <= 1e-7):
            raise ValueError('Parent actual scored-input equality failed')
    expected_cases = plan['scope']['evaluations']
    if len(state['evaluations']) != len(expected_cases):
        raise ValueError('Parent official metric reproduction is incomplete')
    for actual, expected in zip(state['evaluations'], expected_cases):
        if any(actual[k] != expected[k] for k in ['case_id', 'start', 'end']):
            raise ValueError('Parent actual evaluation interval changed')
        if set(actual['metrics']) != set(expected['expected_metrics']) or any(
                not abs(actual['metrics'][k] - v) <= 1e-5 for k, v in expected['expected_metrics'].items()):
            raise ValueError('Parent actual official metric reproduction failed')
    return dict(plan_sha256=spec['plan']['sha256'], state_sha256=sha(state_path),
                notebook_sha256=PARENT_SHA, requests=3, sections=scope['sections'],
                validation_kind='actual_parent_native_five_year_call')


def validate_plan(plan):
    if plan['scope'] != SCOPE or plan['capture_window'] != EARLY or plan['late_window'] != LATE:
        raise ValueError('Keep the exact full scope and the January 2024 component seam')
    if plan['parent_notebook']['sha256'] != PARENT_SHA or plan['baseline_notebook']['sha256'] != BASE_SHA:
        raise ValueError('Register the fixed complete M055 and M008 sources')
    if plan['control_notebook']['sha256'] != CONTROL_SHA:
        raise ValueError('Register the frozen original M036 component source')
    if plan['datasources'] != {'bar1m': 'cpt_gifp_2026_stock_bar1m'}:
        raise ValueError('Register the authorized minute mapping')
    expected = [('2021-01-01 00:00:00', '2021-12-31 23:59:59'),
                ('2022-01-01 00:00:00', '2023-12-31 23:59:59'),
                ('2024-01-01 00:00:00', SCOPE['end'])]
    if [(b['start'], b['end']) for b in plan['base_parts']] != expected:
        raise ValueError('The three baseline cache intervals must partition the full scope')
    for name, digest in plan['sources'].items():
        if sha(name) != digest:
            raise ValueError('Shared capture dependency changed: ' + name)
    for key in ['parent_notebook', 'baseline_notebook', 'control_notebook', 'late_components',
                'late_manifest', 'late_plan', 'early_scored', 'late_scored']:
        checked(plan[key])
    if base_prefix(source(plan['parent_notebook']['file'])) != source(plan['baseline_notebook']['file']).strip():
        raise ValueError('The parent M008 source changed')
    old_manifest = json.loads(checked(plan['late_manifest']).read_bytes())
    old_plan = json.loads(checked(plan['late_plan']).read_bytes())
    context = dict(component_notebook_sha256=CONTROL_SHA, baseline_notebook_sha256=BASE_SHA,
                   start='2024-01-01 00:00:00', end=SCOPE['end'])
    if (old_manifest['context'] != context
            or old_manifest['files']['components']['sha256'] != plan['late_components']['sha256']
            or old_plan['notebooks']['M036']['sha256'] != CONTROL_SHA
            or old_plan['baseline_cache_reuse']['file_sha256'] != plan['base_parts'][2]['sha256']):
        raise ValueError('Late component or baseline cache provenance changed')
    return native_evidence(plan['native_parent'])


def bounded_provider(frame, mapping, window):
    import pandas as pd
    def provide(datasources, first, last):
        first, last = pd.Timestamp(first), pd.Timestamp(last)
        if (datasources != mapping or first < pd.Timestamp(window['start'])
                or last > pd.Timestamp(window['end']) or first > last):
            raise ValueError('Shared cache requested outside its registered source interval')
        return frame.loc[frame.date.between(first, last)].copy()
    return provide


def frame_contract(frame, columns, window, finite=True):
    import numpy as np
    import pandas as pd
    if (list(frame) != columns or frame.empty or frame.duplicated(KEYS).any()
            or not pd.api.types.is_datetime64_any_dtype(frame.date)
            or not frame.date.between(window['start'], window['end']).all()):
        raise ValueError('Shared cache schema, keys or source interval differs')
    if finite and not np.isfinite(frame[columns[2:]].to_numpy(dtype=float)).all():
        raise ValueError('Shared cache contains nonfinite values')


def run(plan_path):
    import dai
    import pandas as pd
    import psutil
    from threadpoolctl import threadpool_limits
    plan_path = Path(plan_path); plan = json.loads(plan_path.read_bytes())
    proof = validate_plan(plan)
    state_path = Path(plan['plan_id'] + '.state.json')
    if state_path.exists():
        raise ValueError('Review the existing shared capture; allocate a new identity for another attempt')
    state = dict(plan_id=plan['plan_id'], plan_sha256=sha(plan_path), status='running',
                 pid=os.getpid(), process_created=psutil.Process().create_time(), started_at=stamp(),
                 native_parent=proof, validation_kind='shared_kernel_replay', completed=[])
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
            namespace, _ = load_entry(checked(plan['parent_notebook']))
            parts = []
            for index, spec in enumerate(plan['base_parts']):
                checked(spec)
                if index < 2:
                    manifest = json.loads(Path(spec['manifest']).read_bytes())
                    context = dict(notebook_sha256=BASE_SHA, datasources=plan['datasources'],
                                   start=spec['start'], end=spec['end'])
                    if manifest['context'] != context or manifest['sha256'] != spec['sha256']:
                        raise ValueError('Baseline manifest/source context changed')
                frame = pd.read_parquet(spec['file']); frame_contract(frame, KEYS + ['factor'], spec)
                parts.append(frame)
            base = pd.concat(parts, ignore_index=True); del parts, frame
            frame_contract(base, KEYS + ['factor'], SCOPE)
            directory = Path(plan['output_directory'])
            if directory.exists(): raise ValueError('An unregistered shared cache directory exists')
            directory.mkdir(parents=True)
            state.update(phase='actual_m055_component_capture', updated_at=stamp()); save(state_path, state)
            began = time.perf_counter()
            early = retry(lambda: namespace['tree_components_main'](plan['datasources'], EARLY['start'], EARLY['end']))
            frame_contract(early, KEYS + ['factor'] + COMPONENTS, EARLY)
            state['component_capture_seconds'] = time.perf_counter() - began
            late = pd.read_parquet(plan['late_components']['file'])
            late = late.loc[late.date.between(LATE['start'], LATE['end'])].copy()
            frame_contract(late, KEYS + ['factor'] + COMPONENTS, LATE)
            components = pd.concat([early, late], ignore_index=True); del early, late; gc.collect()
            frame_contract(components, KEYS + ['factor'] + COMPONENTS,
                           dict(start=EARLY['start'], end=SCOPE['end']))
            state.update(phase='parent_packaged_main_replay', updated_at=stamp()); save(state_path, state)
            namespace['_base_main'] = bounded_provider(base, plan['datasources'], SCOPE)
            namespace['tree_components_main'] = bounded_provider(components, plan['datasources'], SCOPE)
            factor = namespace['main'](plan['datasources'], SCOPE['start'], SCOPE['end'])
            frame_contract(factor, KEYS + ['factor'], SCOPE)
            pool = retry(lambda: dai.query('SELECT date, instrument FROM cpt_gifp_2026_instruments',
                         filters={'date': [SCOPE['start'], SCOPE['end']]}).df())
            pool['instrument'] = pool.instrument.astype(str)
            namespace['validate_factor'](factor, pool, SCOPE['start'], SCOPE['end'])
            if factor.date.nunique() != 19376: raise ValueError('Expected every official five-year section')
            state['comparisons'] = []
            for key, window in [('early_scored', dict(start='2022-01-01 00:00:00', end='2023-12-31 23:59:59')),
                                ('late_scored', LATE)]:
                expected = pd.read_parquet(checked(plan[key]))
                expected = expected.loc[expected.date.between(window['start'], window['end'])]
                actual = factor.loc[factor.date.between(window['start'], window['end'])]
                state['comparisons'].append(dict(label=key, **window, keys_equal=True,
                    **compare_frames(expected, actual, 1e-7, 'Shared M055 versus actual scored ' + key)))
            state['coverage'] = dict(rows=len(factor), sections=int(factor.date.nunique()),
                output_columns=list(factor), coverage_validated=True,
                yearly_coverage=[dict(year=int(y), rows=len(p), sections=int(p.date.nunique()))
                                 for y, p in factor.groupby(factor.date.dt.year)])
            state['files'] = {}
            for name, frame in [('base', base), ('components', components), ('M055', factor)]:
                target = directory / (name + '.parquet'); frame.to_parquet(target, index=False)
                state['files'][name] = dict(file=str(target), sha256=sha(target), rows=len(frame),
                                           sections=int(frame.date.nunique()))
            state.update(status='complete', phase='complete', completed_at=stamp())
            save(directory / 'manifest.json', dict(plan_sha256=sha(plan_path), parent_notebook_sha256=PARENT_SHA,
                native_parent=proof, files=state['files'], comparisons=state['comparisons'], coverage=state['coverage']))
    except Exception as error:
        state.update(status='failed', error_type=type(error).__name__, error=str(error)); raise
    finally: save(state_path, state)


if __name__ == '__main__': run(sys.argv[1])
