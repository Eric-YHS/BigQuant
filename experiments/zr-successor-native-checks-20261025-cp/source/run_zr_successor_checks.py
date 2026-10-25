"""Check native M036 successor against requests and scored components inside GIFP."""

import hashlib
import contextlib
import io
import json
import os
from pathlib import Path
import re
import sys
import time
from datetime import datetime

from run_platform_validation import Tee, load_entry, recoverable, save, stamp

METRICS = {'ic_mean', 'ic_ir', 'sharpe_ratio', 'turnover', 'max_drawdown'}
REQUESTS = [
    dict(id='EARLY_MODEL_FALLBACK', start='2023-01-03 00:00:00', end='2023-01-06 23:59:59',
         prefix_end='2023-01-04 23:59:59', suffix_start='2023-01-05 10:00:00'),
    dict(id='FIRST_AVAILABLE_MODEL', start='2024-02-01 00:00:00', end='2024-02-29 23:59:59',
         prefix_end='2024-02-08 23:59:59', suffix_start='2024-02-23 10:00:00'),
    dict(id='YEAR_PARAMETER_TRANSITION', start='2025-01-16 00:00:00', end='2025-02-14 23:59:59',
         prefix_end='2025-01-27 23:59:59', suffix_start='2025-02-07 10:00:00')]
SCOPE = ('2021-01-01 00:00:00', '2025-12-30 23:59:59')
REFERENCE = ('2024-01-01 00:00:00', SCOPE[1])


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for block in iter(lambda: handle.read(1024*1024), b''):
            digest.update(block)
    return digest.hexdigest()


def finite(value):
    import math
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def bounds(item):
    result = tuple(datetime.fromisoformat(item[key]) for key in ('start', 'end'))
    if any(value.tzinfo is not None for value in result) or result[0] > result[1]:
        raise ValueError('Use ordered naive market-clock bounds')
    return result


def validate_plan(plan):
    if plan.get('blend_kind') != 'zr_successor' or plan.get('experiment') != 'M036':
        raise ValueError('Register the M036 full-v3 successor')
    for key in ('script_sha256', 'notebook_sha256'):
        if not isinstance(plan.get(key), str) or not re.fullmatch('[0-9a-f]{64}', plan[key]):
            raise ValueError('Register exact runner and candidate fingerprints')
    if plan.get('requests') != REQUESTS:
        raise ValueError('Register all three complete request-boundary cases unchanged')
    if not isinstance(plan.get('datasources', {}).get('bar1m'), str):
        raise ValueError('Register the authorized bar1m mapping')
    tolerance = plan.get('absolute_tolerance')
    if not finite(tolerance) or not 0 < tolerance <= 1e-7:
        raise ValueError('Native equality tolerance must be at most 1e-7')
    scope = plan['scope']
    if bounds(scope) != tuple(map(datetime.fromisoformat, SCOPE)):
        raise ValueError('Register the full five-year native scope')
    spec = scope['comparison_components']
    if bounds(spec) != tuple(map(datetime.fromisoformat, REFERENCE)):
        raise ValueError('Scored component comparison must cover the exact two-year research interval')
    for key in ('base', 'tree', 'base_sha256', 'tree_sha256'):
        if not isinstance(spec.get(key), str) or not spec[key]:
            raise ValueError('Register both scored component files and fingerprints')
    if not all(re.fullmatch('[0-9a-f]{64}', spec[key]) for key in ('base_sha256', 'tree_sha256')):
        raise ValueError('Invalid scored component fingerprint')
    evaluations = scope.get('evaluations')
    if not isinstance(evaluations, list) or not evaluations:
        raise ValueError('Register the actual five-metric research result')
    seen, primary = set(), False
    first, last = bounds(scope)
    for case in evaluations:
        a, b = bounds(case)
        if not first <= a <= b <= last or case['case_id'] in seen:
            raise ValueError('Evaluation bounds or identities are inconsistent')
        seen.add(case['case_id'])
        metrics = case.get('expected_metrics', {})
        if set(metrics) != METRICS or not all(finite(value) for value in metrics.values()):
            raise ValueError('Register all five finite expected research metrics')
        primary |= (a, b) == tuple(map(datetime.fromisoformat, REFERENCE))
    if not primary:
        raise ValueError('Repeat the complete two-year primary evaluation')


def scored_reference(namespace, plan, reader=None):
    import pandas as pd
    validate_plan(plan)
    spec = plan['scope']['comparison_components']
    for key in ('base', 'tree'):
        if sha(spec[key]) != spec[key+'_sha256']:
            raise ValueError('Scored '+key+' cache differs from the registered research input')
    reader = pd.read_parquet if reader is None else reader
    # Use the independently evaluated successor's exact three-argument assembler.
    reference = namespace['blend_components'](reader(spec['base']), reader(spec['tree']), namespace['BLEND_SPEC'])
    return reference.loc[reference.date.between(spec['start'], spec['end'])].copy()


def compare_frames(reference, actual, tolerance, label):
    import numpy as np
    for frame in (reference, actual):
        if list(frame.columns) != ['date', 'instrument', 'factor']:
            raise ValueError(label+' output schema differs')
        if not np.isfinite(frame.factor.to_numpy(dtype=float)).all():
            raise ValueError(label+' contains nonfinite factor values')
    joined = reference.merge(actual, on=['date', 'instrument'], how='outer',
        suffixes=('_reference', '_repeat'), validate='one_to_one', indicator=True)
    if not joined['_merge'].eq('both').all() or joined.empty:
        raise ValueError(label+' return different keys')
    maximum = float(np.abs(joined.factor_reference-joined.factor_repeat).max())
    if not np.isfinite(maximum) or maximum > tolerance:
        raise ValueError(label+' values changed: '+str(maximum))
    return dict(rows=len(joined), max_absolute_difference=maximum)


def peak_rss_mb():
    try:
        import resource
    except ImportError:
        import psutil
        memory = psutil.Process().memory_info()
        return getattr(memory, 'peak_wset', memory.rss)/(1024*1024)
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024


def run(plan_path):
    import dai
    import numpy as np
    import pandas as pd
    import psutil
    from threadpoolctl import threadpool_limits

    path = Path(plan_path)
    plan = json.loads(path.read_text(encoding='utf-8'))
    state_path = Path(plan['plan_id'] + '.state.json')
    script_hash = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    if script_hash != plan['script_sha256']:
        raise ValueError('Request check source differs from registered implementation')
    validate_plan(plan)
    if sha(plan['notebook']) != plan['notebook_sha256']:
        raise ValueError('Candidate fingerprint mismatch')
    if state_path.exists():
        previous = json.loads(state_path.read_text())
        if (previous.get('plan_sha256') != sha(path)
                or previous.get('script_sha256') != script_hash
                or previous.get('notebook_sha256') != plan['notebook_sha256']):
            raise ValueError('Existing request check belongs to different frozen inputs')
        if previous['status'] == 'complete':
            return
        if psutil.pid_exists(previous['pid']) and abs(psutil.Process(previous['pid']).create_time() - previous['process_created']) < .01:
            raise RuntimeError('Existing request check is alive')
        raise ValueError('Review previous incomplete request check before replacing it')
    namespace, digest = load_entry(Path(plan['notebook']))
    if digest != plan['notebook_sha256']:
        raise ValueError('Candidate fingerprint mismatch')
    state = dict(plan_id=plan['plan_id'], plan_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                 notebook_sha256=digest, script_sha256=script_hash, status='running',
                 pid=os.getpid(), process_created=psutil.Process().create_time(), completed=[], started_at=stamp())
    save(state_path, state)
    def compute(first, last):
        attempt = 0
        while True:
            try:
                return namespace['main'](plan['datasources'], first, last)
            except Exception as error:
                if not recoverable(error):
                    raise
                attempt += 1
                time.sleep(min(30, 2 ** min(attempt, 5)))
    def official_pool(first, last):
        attempt = 0
        while True:
            try:
                pool = dai.query('SELECT date, instrument FROM cpt_gifp_2026_instruments',
                                 filters={'date': [first, last]}).df()
                pool['instrument'] = pool.instrument.astype(str)
                return pool
            except Exception as error:
                if not recoverable(error):
                    raise
                attempt += 1
                time.sleep(min(30, 2 ** min(attempt, 5)))
    try:
        with threadpool_limits(limits=1):
            for request in plan['requests']:
                state.update(phase=request['id'], updated_at=stamp())
                save(state_path, state)
                begin = time.perf_counter()
                ref = compute(request['start'], request['end'])
                pool = official_pool(request['start'], request['end'])
                namespace['validate_factor'](ref, pool, request['start'], request['end'])
                checks = []
                for label, first, last in [('prefix', request['start'], request['prefix_end']),
                                           ('intraday_suffix', request['suffix_start'], request['end'])]:
                    actual = compute(first, last)
                    expected = ref.loc[ref.date.between(first, last)]
                    comparison = compare_frames(expected, actual, plan['absolute_tolerance'], 'Overlap requests')
                    checks.append(dict(request=label, **comparison))
                state['completed'].append(dict(request_id=request['id'], start=request['start'], end=request['end'],
                                               rows=len(ref), sections=int(ref.date.nunique()),
                                               checks=checks, compute_seconds=time.perf_counter()-begin))
                save(state_path, state)
                del ref, pool, actual, expected
            if 'scope' in plan:
                scope = plan['scope']
                state.update(phase='full_scope', updated_at=stamp())
                save(state_path, state)
                begin = time.perf_counter()
                frame = compute(scope['start'], scope['end'])
                pool = official_pool(scope['start'], scope['end'])
                coverage = namespace['validate_factor'](frame, pool, scope['start'], scope['end'])
                counts = frame.groupby('date').size()
                state['scope'] = dict(start=scope['start'], end=scope['end'], rows=len(frame),
                                      sections=len(counts), min_rows_per_section=int(counts.min()),
                                      yearly_coverage=[dict(year=int(year), rows=len(part), sections=int(part.date.nunique()))
                                                       for year, part in frame.groupby(frame.date.dt.year)],
                                      compute_seconds=time.perf_counter()-begin,
                                      output_columns=list(frame.columns), coverage_validated=True)
                if 'comparison_components' in scope:
                    spec = scope['comparison_components']
                    reference = scored_reference(namespace, plan)
                    actual = frame.loc[frame.date.between(spec['start'], spec['end'])]
                    comparison = compare_frames(reference, actual, plan['absolute_tolerance'], 'Native/scored comparison')
                    state['scope']['scored_input_comparison'] = dict(**comparison,
                        start=spec['start'], end=spec['end'], keys_equal=True)
                    state['scope']['comparison_components'] = spec
                save(state_path, state)
                if scope.get('evaluations'):
                    from bigmodule import M
                    state['evaluations'] = []
                    for case in scope['evaluations']:
                        state.update(phase='official_evaluation', current_case=case['case_id'])
                        save(state_path, state)
                        part = frame.loc[frame.date.between(case['start'], case['end'])]
                        capture = io.StringIO()
                        started = time.perf_counter()
                        attempt = 0
                        while True:
                            try:
                                with contextlib.redirect_stdout(Tee(sys.stdout,capture)), contextlib.redirect_stderr(Tee(sys.stderr,capture)):
                                    result = M.gifp_eval.v1(factor_data=part, show=False)
                                break
                            except Exception as error:
                                if not recoverable(error):
                                    raise
                                attempt += 1
                                time.sleep(min(30,2**min(attempt,5)))
                        metrics={key:float(value) for key,value in re.findall(r'(ic_ir|ic_mean|max_drawdown|sharpe_ratio|turnover)=([-+0-9.eE]+)',capture.getvalue())}
                        if set(metrics)!=METRICS or not np.isfinite(list(metrics.values())).all():
                            raise ValueError('Incomplete native evaluation metrics')
                        if any(abs(metrics[key]-value)>1e-5 for key,value in case.get('expected_metrics',{}).items()):
                            raise ValueError('Native evaluation differs from registered research values')
                        state['evaluations'].append(dict(case_id=case['case_id'],start=case['start'],end=case['end'],
                            metrics=metrics,rows=len(part),sections=int(part.date.nunique()),evaluation_seconds=time.perf_counter()-started))
                        save(state_path,state)
                        del result,part
        state.update(status='complete', completed_at=stamp())
    except Exception as error:
        state.update(status='failed', error_type=type(error).__name__, error=str(error))
        raise
    finally:
        state['process_peak_rss_mb'] = peak_rss_mb()
        save(state_path, state)


if __name__ == '__main__':
    run(sys.argv[1])
