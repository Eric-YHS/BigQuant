"""Run fixed full-v3 successor comparisons inside the authorized GIFP space.

Prepare an immutable local plan after candidate generation with --prepare-plan.
Component and factor rows stay in the GIFP space; state files contain aggregates.
"""

import argparse
import ast
import contextlib
import gc
import hashlib
import io
import json
import os
from pathlib import Path
import re
import sys
import time
from datetime import datetime, timezone

from run_platform_validation import Tee, load_entry, recoverable, save, stamp

METRICS = ('ic_mean', 'ic_ir', 'sharpe_ratio', 'turnover', 'max_drawdown')
CANDIDATES = ('M036', 'M037', 'M038', 'M039', 'M040')
FULL_START = '2024-01-01 00:00:00'
FULL_END = '2025-12-30 23:59:59'


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def notebook_source(path):
    notebook = json.loads(Path(path).read_text(encoding='utf-8'))
    return '\n'.join(''.join(cell['source']) for cell in notebook['cells'] if cell['cell_type'] == 'code')


def function_source(source, name):
    node = next(node for node in ast.parse(source).body
                if isinstance(node, ast.FunctionDef) and node.name == name)
    return ast.get_source_segment(source, node)


def baseline_prefix(source):
    node = next(node for node in ast.parse(source).body if isinstance(node, ast.Assign)
                and any(isinstance(target, ast.Name) and target.id == '_base_main' for target in node.targets))
    if not isinstance(node.value, ast.Name) or node.value.id != 'main':
        raise ValueError('Review the embedded baseline entrypoint assignment')
    return '\n'.join(source.splitlines()[:node.lineno - 1]).strip()


def parse_metrics(log):
    import math
    parsed = {key: float(value) for key, value in re.findall(
        r'\b(ic_ir|ic_mean|max_drawdown|sharpe_ratio|turnover)=([-+0-9.eE]+)', log)}
    if set(parsed) != set(METRICS) or not all(math.isfinite(value) for value in parsed.values()):
        raise ValueError('Expected exactly five finite official aggregate metrics')
    return parsed


def baseline_dominates(baseline, candidate):
    """A same-window Pareto gate; no public-percentile estimate is implied."""
    higher = ('ic_mean', 'ic_ir', 'sharpe_ratio')
    lower = ('turnover', 'max_drawdown')
    return (all(baseline[key] >= candidate[key] for key in higher)
            and all(baseline[key] <= candidate[key] for key in lower)
            and any(baseline[key] != candidate[key] for key in METRICS))


def prepare_plan(output):
    root = Path(__file__).resolve().parents[1]
    notebooks = {name: root / f'notebooks/candidates/{name}/factor.ipynb'
                 for name in ('M008', *CANDIDATES)}
    missing = [str(path) for path in notebooks.values() if not path.is_file()]
    if missing:
        raise FileNotFoundError('Generate candidates before preparing the plan: ' + ', '.join(missing))
    source = {name: notebook_source(path) for name, path in notebooks.items()}
    for name in CANDIDATES:
        if baseline_prefix(source[name]) != source['M008'].strip():
            raise ValueError(name + ' changed the embedded M008 baseline')
        for function in ('tree_components_main', 'blend_components'):
            if function_source(source[name], function) != function_source(source['M036'], function):
                raise ValueError(name + ' changed shared component or assembly logic')
    windows = [('PRIMARY24_25', FULL_START, FULL_END),
               ('H2024_1', FULL_START, '2024-06-30 23:59:59'),
               ('H2024_2', '2024-07-01 00:00:00', '2024-12-31 23:59:59'),
               ('H2025_1', '2025-01-01 00:00:00', '2025-06-30 23:59:59'),
               ('H2025_2', '2025-07-01 00:00:00', FULL_END)]
    plan = dict(plan_id='zr-successors-20261025-ca', created_at=datetime.now(timezone.utc).isoformat(),
        component_entry='M036', candidates=list(CANDIDATES),
        notebooks={name: {'file': name + '.ipynb', 'sha256': sha256(path)} for name, path in notebooks.items()},
        source_sha256={Path(__file__).name: sha256(__file__),
                       'run_platform_validation.py': sha256(root / 'scripts/run_platform_validation.py')},
        datasources={'bar1m': 'cpt_gifp_2026_stock_bar1m'},
        calculation_window={'start': FULL_START, 'end': FULL_END},
        windows=[dict(id=name, start=first, end=last, role='previously_observed_research_period')
                 for name, first, last in windows], blas_threads=1, primary_gate=True,
        baseline_cache_reuse={
            'notebook': '../round12_candidates/corrected/M022.ipynb',
            'notebook_sha256': '396ebd9666a8c0375c0cca5e04cf16f2f8b1dee4ba6b702d5e025a76e6615d64',
            'plan': '../round12_candidates/corrected/team_tree_components_plan.json',
            'file': '../round12_candidates/corrected/.component-cache/c4d1c80199d73004/base.parquet',
            'file_sha256': 'c664f7169f95fd10b2b65301264319695ff4ec240b93032f4baf188dabdcecb0'},
        data_boundary='Market, component and factor rows remain inside the authorized GIFP space.',
        selection_objective='Compare actual official metrics and regime consistency; no public-score proxy.',
        validation_role='Retrospective research on previously observed 2024-2025 periods.',
        inference_policy='No attempt to identify a private or undisclosed public evaluation window.')
    path = Path(output)
    if path.exists():
        existing = json.loads(path.read_text(encoding='utf-8'))
        plan['created_at'] = existing['created_at']
        if existing != plan:
            raise ValueError('Existing plan differs; allocate a new plan identifier and path')
    else:
        path.parent.mkdir(parents=True, exist_ok=True)
        save(path, plan)
    print(json.dumps({'plan_id': plan['plan_id'], 'plan': str(path), 'sha256': sha256(path),
                      'maximum_cases': len(notebooks) * len(windows)}))


def run(plan_path):
    import dai
    import numpy as np
    import pandas as pd
    import psutil
    from bigmodule import M
    from threadpoolctl import threadpool_limits

    path = Path(plan_path)
    plan = json.loads(path.read_text(encoding='utf-8'))
    plan_hash = sha256(path)
    for filename, expected in plan['source_sha256'].items():
        target = Path(__file__) if filename == Path(__file__).name else Path(__file__).parent / filename
        if sha256(target) != expected:
            raise ValueError('Research source fingerprint mismatch: ' + filename)
    entries = {}
    source = {}
    for identity, registered in plan['notebooks'].items():
        target = Path(registered['file'])
        if sha256(target) != registered['sha256']:
            raise ValueError('Notebook fingerprint mismatch: ' + identity)
        source[identity] = notebook_source(target)
        entries[identity] = load_entry(target)[0]
    component_entry = plan['component_entry']
    namespace = entries[component_entry]
    for identity in plan['candidates']:
        if baseline_prefix(source[identity]) != source['M008'].strip():
            raise ValueError('Candidate changed the embedded baseline: ' + identity)
        for function in ('tree_components_main', 'blend_components'):
            if function_source(source[identity], function) != function_source(source[component_entry], function):
                raise ValueError('Candidate changed shared source: ' + identity + ' ' + function)
    state_path = Path(plan['plan_id'] + '.state.json')
    if state_path.exists():
        state = json.loads(state_path.read_text(encoding='utf-8'))
        if state['plan_sha256'] != plan_hash:
            raise ValueError('Research plan fingerprint changed')
        if state['status'] == 'complete':
            return
        if psutil.pid_exists(state['pid']) and abs(psutil.Process(state['pid']).create_time() - state['process_created']) < .01:
            raise RuntimeError('Existing research process remains alive')
    else:
        state = dict(plan_id=plan['plan_id'], plan_sha256=plan_hash, completed=[], skipped=[],
                     primary_gates={}, started_at=stamp())
    state.update(status='running', pid=os.getpid(), process_created=psutil.Process().create_time())
    save(state_path, state)

    def retry(fn):
        attempt = 0
        while True:
            try:
                return fn()
            except Exception as error:
                if not recoverable(error):
                    raise
                attempt += 1
                delay = min(30, 2 ** min(attempt, 5))
                state.update(phase='transient_retry', retry=attempt, retry_seconds=delay,
                             error_type=type(error).__name__, updated_at=stamp())
                save(state_path, state)
                time.sleep(delay)

    try:
        with threadpool_limits(limits=plan['blas_threads']):
            first, last = [plan['calculation_window'][key] for key in ('start', 'end')]
            reuse = plan.get('baseline_cache_reuse')
            cache_key = hashlib.sha256((plan['notebooks'][component_entry]['sha256'] + first + last).encode()).hexdigest()[:16]
            cache = Path('.zr-successor-cache') / cache_key
            cache.mkdir(parents=True, exist_ok=True)
            manifest_path = cache / 'components.json'
            manifest = json.loads(manifest_path.read_text(encoding='utf-8')) if manifest_path.exists() else {}
            expected_context = dict(component_notebook_sha256=plan['notebooks'][component_entry]['sha256'],
                                    baseline_notebook_sha256=plan['notebooks']['M008']['sha256'], start=first, end=last)
            if manifest and manifest['context'] != expected_context:
                raise ValueError('Component cache context differs')
            manifest.setdefault('context', expected_context)
            manifest.setdefault('files', {})
            state.update(phase='components', updated_at=stamp())
            save(state_path, state)
            if reuse:
                if sha256(reuse['notebook']) != reuse['notebook_sha256']:
                    raise ValueError('Cached baseline parent Notebook mismatch')
                if baseline_prefix(notebook_source(reuse['notebook'])) != source['M008'].strip():
                    raise ValueError('Cached baseline parent source changed')
                old_plan = json.loads(Path(reuse['plan']).read_text(encoding='utf-8'))
                if len(old_plan['windows']) != 1 or any(old_plan['windows'][0][key] != plan['calculation_window'][key]
                                                       for key in ('start', 'end')):
                    raise ValueError('Cached baseline period changed')
                if sha256(reuse['file']) != reuse['file_sha256']:
                    raise ValueError('Cached baseline rows fingerprint changed')
                base_path = Path(reuse['file'])
                baseline_provenance = dict(kind='verified_existing_cloud_cache', file_sha256=reuse['file_sha256'],
                                           parent_notebook_sha256=reuse['notebook_sha256'], source_equal=True, period_equal=True)
            else:
                base_path = cache / 'base.parquet'
                baseline_provenance = dict(kind='computed_once_for_full_range')
            components_path = cache / 'full-components.parquet'
            for name, target, provider in [('base', base_path, entries['M008']['main']),
                                           ('components', components_path, namespace['tree_components_main'])]:
                if name == 'base' and reuse:
                    continue
                if target.exists():
                    registered = manifest['files'].get(name)
                    if not registered or sha256(target) != registered['sha256']:
                        raise ValueError('Unregistered or modified component cache: ' + name)
                    continue
                state.update(phase='compute_' + name, updated_at=stamp())
                save(state_path, state)
                begin = time.perf_counter()
                frame = retry(lambda: provider(plan['datasources'], first, last))
                if frame.duplicated(['date', 'instrument']).any():
                    raise ValueError('Duplicate component keys: ' + name)
                temporary = target.with_suffix('.tmp.parquet')
                frame.to_parquet(temporary, index=False)
                temporary.replace(target)
                manifest['files'][name] = dict(sha256=sha256(target), rows=len(frame),
                                              sections=int(frame.date.nunique()), compute_seconds=time.perf_counter()-begin)
                save(manifest_path, manifest)
                del frame
                gc.collect()
            base, components = pd.read_parquet(base_path), pd.read_parquet(components_path)
            required = {'date', 'instrument', 'factor', 'c_lin', 'c_gb', 'c_clf5', 'c_clf12', 'c_clf25', 'c_book'}
            if not required.issubset(components.columns):
                raise ValueError('Full-v3 component cache lacks required fields')
            state['component_cache_provenance'] = dict(context=expected_context, baseline=baseline_provenance,
                full_components=manifest['files']['components'], source_functions_equal=True,
                baseline_file_sha256=sha256(base_path), components_file_sha256=sha256(components_path))
            pool = retry(lambda: dai.query('SELECT date, instrument FROM cpt_gifp_2026_instruments',
                                          filters={'date': [first, last]}).df())
            pool['instrument'] = pool.instrument.astype(str)
            save(state_path, state)
            primary = next(window for window in plan['windows'] if window['id'] == 'PRIMARY24_25')
            if primary['start'] != first or primary['end'] != last:
                raise ValueError('Primary window must equal the full calculation interval')
            windows = [primary, *(window for window in plan['windows'] if window is not primary)]
            completed = {case['case_id']: case for case in state['completed']}
            for identity in ('M008', *plan['candidates']):
                factor = base.copy() if identity == 'M008' else entries[identity]['blend_components'](
                    base, components, entries[identity]['BLEND_SPEC'])
                entries['M008']['validate_factor'](factor, pool, first, last)
                # Assemble the full range before slicing, so memory never restarts at a half-year boundary.
                for window in windows:
                    case_id = identity + '-' + window['id']
                    if identity != 'M008' and window['id'] != primary['id'] and state['primary_gates'].get(identity) == 'baseline_dominated':
                        if not any(item['case_id'] == case_id for item in state['skipped']):
                            state['skipped'].append(dict(case_id=case_id, reason='same_window_primary_baseline_pareto_dominance'))
                            save(state_path, state)
                        continue
                    if case_id not in completed:
                        state.update(phase='official_evaluation', current_case=case_id, updated_at=stamp())
                        save(state_path, state)
                        part = factor.loc[factor.date.between(window['start'], window['end'])].copy()
                        begin = time.perf_counter()

                        def evaluate():
                            capture = io.StringIO()
                            with contextlib.redirect_stdout(Tee(sys.stdout, capture)), contextlib.redirect_stderr(Tee(sys.stderr, capture)):
                                output = M.gifp_eval.v1(factor_data=part, show=False)
                            metrics = parse_metrics(capture.getvalue())
                            del output
                            return metrics

                        metrics = retry(evaluate)
                        counts = part.groupby('date').size()
                        record = dict(case_id=case_id, experiment=identity, start=window['start'], end=window['end'],
                            role=window['role'], notebook_sha256=plan['notebooks'][identity]['sha256'],
                            component_source_notebook_sha256=plan['notebooks'][component_entry]['sha256'],
                            metrics=metrics, rows=len(part), sections=len(counts), min_rows_per_section=int(counts.min()),
                            evaluation_seconds=time.perf_counter()-begin, completed_at=stamp())
                        state['completed'].append(record)
                        completed[case_id] = record
                        save(state_path, state)
                        print('CASE_COMPLETED', json.dumps(record), flush=True)
                        del part
                        gc.collect()
                    if identity != 'M008' and window['id'] == primary['id']:
                        dominated = baseline_dominates(completed['M008-' + primary['id']]['metrics'], completed[case_id]['metrics'])
                        state['primary_gates'][identity] = ('baseline_dominated' if dominated and plan['primary_gate'] else 'continue_regime_checks')
                        save(state_path, state)
                del factor
                gc.collect()
            expected_cases = {name + '-' + window['id'] for name in ('M008', *plan['candidates']) for window in windows}
            observed_cases = set(completed) | {item['case_id'] for item in state['skipped']}
            if observed_cases != expected_cases:
                raise ValueError('Final state does not account for every registered case')
            state.update(status='complete', phase='complete', current_case=None, completed_at=stamp())
            save(state_path, state)
    except Exception as error:
        state.update(status='failed', error_type=type(error).__name__, error=str(error), updated_at=stamp())
        save(state_path, state)
        raise
    finally:
        try:
            import resource
            state['process_peak_rss_mib'] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
        except ImportError:
            state['process_peak_rss_mib'] = psutil.Process().memory_info().rss / 2 ** 20
        save(state_path, state)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('plan', nargs='?')
    parser.add_argument('--prepare-plan', metavar='OUTPUT_JSON')
    args = parser.parse_args()
    if args.prepare_plan:
        prepare_plan(args.prepare_plan)
    elif args.plan:
        run(args.plan)
    else:
        parser.error('Provide a plan file or --prepare-plan OUTPUT_JSON')
