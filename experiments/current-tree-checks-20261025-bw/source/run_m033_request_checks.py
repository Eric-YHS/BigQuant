"""Check native candidate output across request boundaries in the GIFP space."""

import hashlib
import contextlib
import io
import json
import os
from pathlib import Path
import resource
import re
import sys
import time

from run_platform_validation import Tee, load_entry, recoverable, save, stamp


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
    if state_path.exists():
        previous = json.loads(state_path.read_text())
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
    try:
        with threadpool_limits(limits=1):
            for request in plan['requests']:
                state.update(phase=request['id'], updated_at=stamp())
                save(state_path, state)
                begin = time.perf_counter()
                ref = compute(request['start'], request['end'])
                pool = dai.query('SELECT date, instrument FROM cpt_gifp_2026_instruments',
                                 filters={'date': [request['start'], request['end']]}).df()
                pool['instrument'] = pool.instrument.astype(str)
                namespace['validate_factor'](ref, pool, request['start'], request['end'])
                checks = []
                for label, first, last in [('prefix', request['start'], request['prefix_end']),
                                           ('intraday_suffix', request['suffix_start'], request['end'])]:
                    actual = compute(first, last)
                    expected = ref.loc[ref.date.between(first, last)]
                    joined = expected.merge(actual, on=['date', 'instrument'], how='outer', suffixes=('_reference', '_repeat'), validate='one_to_one', indicator=True)
                    if not joined['_merge'].eq('both').all() or joined.empty:
                        raise ValueError('Overlap requests return different keys')
                    maximum = float(np.abs(joined.factor_reference - joined.factor_repeat).max())
                    if not np.isfinite(maximum) or maximum > plan['absolute_tolerance']:
                        raise ValueError('Overlap values changed: ' + str(maximum))
                    checks.append(dict(request=label, rows=len(joined), max_absolute_difference=maximum))
                state['completed'].append(dict(request_id=request['id'], start=request['start'], end=request['end'],
                                               rows=len(ref), sections=int(ref.date.nunique()),
                                               checks=checks, compute_seconds=time.perf_counter()-begin))
                save(state_path, state)
                del ref, pool, actual, expected, joined
            if 'scope' in plan:
                scope = plan['scope']
                state.update(phase='full_scope', updated_at=stamp())
                save(state_path, state)
                begin = time.perf_counter()
                frame = compute(scope['start'], scope['end'])
                pool = dai.query('SELECT date, instrument FROM cpt_gifp_2026_instruments',
                                 filters={'date': [scope['start'], scope['end']]}).df()
                pool['instrument'] = pool.instrument.astype(str)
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
                    reference = namespace['blend_components'](pd.read_parquet(spec['base']),
                        pd.read_parquet(spec['tree']), namespace['BLEND_SPEC'])
                    actual = frame.loc[frame.date.between(spec['start'], spec['end'])]
                    joined = reference.merge(actual, on=['date','instrument'], how='outer',
                        suffixes=('_reference','_native'), validate='one_to_one', indicator=True)
                    if not joined['_merge'].eq('both').all() or joined.empty:
                        raise ValueError('Native full request differs from scored component keys')
                    maximum = float(np.abs(joined.factor_reference-joined.factor_native).max())
                    if not np.isfinite(maximum) or maximum > plan['absolute_tolerance']:
                        raise ValueError('Native full request differs from scored component values: ' + str(maximum))
                    state['scope']['scored_input_comparison'] = dict(rows=len(joined), max_absolute_difference=maximum,
                        start=spec['start'], end=spec['end'], keys_equal=True)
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
                        if len(metrics)!=5 or not np.isfinite(list(metrics.values())).all():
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
        state['process_peak_rss_mb'] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
        save(state_path, state)


if __name__ == '__main__':
    run(sys.argv[1])
