"""Slice a fixed, source-checked component cache for official period comparisons."""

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
import traceback

from run_platform_validation import Tee, load_entry, recoverable, save, stamp


def fingerprint(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def notebook_source(path):
    nb = json.loads(Path(path).read_text(encoding='utf-8'))
    return '\n'.join(''.join(cell['source']) for cell in nb['cells'] if cell['cell_type'] == 'code')


def component_asts(source):
    tree = ast.parse(source)
    assignments = [node for node in tree.body if isinstance(node, ast.Assign)
                   and any(isinstance(target, ast.Name) and target.id == '_base_main' for target in node.targets)]
    if len(assignments) != 1:
        raise ValueError('Expected one frozen base implementation boundary')
    boundary = tree.body.index(assignments[0])
    base = ast.Module(body=tree.body[:boundary], type_ignores=[])
    shared = [node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == 'tree_components_main']
    if len(shared) != 1:
        raise ValueError('Expected one shared tree implementation')
    return ast.dump(base, include_attributes=False), ast.dump(shared[0], include_attributes=False)


def validate_provenance(plan):
    cache = plan['component_cache_reuse']
    entry = plan['notebooks'][plan['component_entry']]
    if plan['candidates'] != [plan['component_entry']] or fingerprint(entry) != plan['notebook_sha256']:
        raise ValueError('Candidate differs from registered period comparison')
    if fingerprint(cache['notebook']) != cache['notebook_sha256']:
        raise ValueError('Parent component Notebook differs from registered source')
    if fingerprint(cache['plan']) != cache['plan_sha256']:
        raise ValueError('Parent component plan differs from registered source')
    old_plan = json.loads(Path(cache['plan']).read_text(encoding='utf-8'))
    if old_plan['windows'] != [plan['primary_window']] or old_plan['component_entry'] != 'M022':
        raise ValueError('Parent component primary window differs from registered period')
    if component_asts(notebook_source(entry)) != component_asts(notebook_source(cache['notebook'])):
        raise ValueError('Candidate changed the cached base or tree implementation')
    actual = {name: fingerprint(Path(cache['directory']) / (name + '.parquet')) for name in ['base', 'tree']}
    if actual != cache['file_sha256']:
        raise ValueError('Component cache differs from registered bytes')
    return dict(parent_notebook_sha256=cache['notebook_sha256'], parent_plan_sha256=cache['plan_sha256'],
                source_functions_equal=True, primary_period_equal=True, file_sha256=actual,
                parameter_availability=plan['parameter_availability'])


def run(plan_path):
    import numpy as np
    import pandas as pd
    import psutil
    from bigmodule import M
    from threadpoolctl import threadpool_limits

    path = Path(plan_path)
    plan = json.loads(path.read_text(encoding='utf-8'))
    digest = fingerprint(path)
    if fingerprint(__file__) != plan['script_sha256']:
        raise ValueError('Period runner differs from registered implementation')
    state_path = Path(plan['plan_id'] + '.state.json')
    if state_path.exists():
        state = json.loads(state_path.read_text(encoding='utf-8'))
        if state['plan_sha256'] != digest:
            raise ValueError('Period plan changed; allocate a new plan id')
        if state['status'] == 'complete':
            return
        if psutil.pid_exists(state['pid']) and abs(psutil.Process(state['pid']).create_time() - state['process_created']) < .01:
            raise RuntimeError('Existing period check remains alive')
    else:
        state = dict(plan_id=plan['plan_id'], plan_sha256=digest, completed=[], started_at=stamp())
    state.update(status='running', pid=os.getpid(), process_created=psutil.Process().create_time())
    save(state_path, state)
    try:
        state['component_cache_provenance'] = validate_provenance(plan)
        namespace, notebook_hash = load_entry(Path(plan['notebooks'][plan['component_entry']]))
        cache = Path(plan['component_cache_reuse']['directory'])
        with threadpool_limits(limits=1):
            base, tree = [pd.read_parquet(cache / (name + '.parquet')) for name in ['base', 'tree']]
            primary = plan['primary_window']
            if base.empty or not base.date.between(primary['start'], primary['end']).all():
                raise ValueError('Baseline cache extends outside its registered primary window')
            if not tree.empty and (not tree.date.between(primary['start'], primary['end']).all()
                                   or tree.date.min() < pd.Timestamp('2024-02-01')):
                raise ValueError('Tree cache violates primary period or first seal availability')
            factor = namespace['blend_components'](base, tree, namespace['BLEND_SPEC'])
            del base, tree
            gc.collect()
            if list(factor.columns) != ['date', 'instrument', 'factor'] or not np.isfinite(factor.factor).all():
                raise ValueError('Invalid full-window factor output')
            for window in plan['windows']:
                if not (pd.Timestamp(primary['start']) <= pd.Timestamp(window['start']) <= pd.Timestamp(window['end']) <= pd.Timestamp(primary['end'])):
                    raise ValueError('Evaluation window extends outside registered cache')
                identity = plan['component_entry']
                case_id = identity + '-' + window['id']
                if any(case['case_id'] == case_id for case in state['completed']):
                    continue
                part = factor.loc[factor.date.between(window['start'], window['end'])]
                if part.empty:
                    raise ValueError('Empty period evaluation')
                state.update(phase='official_evaluation', current_case=case_id, updated_at=stamp())
                save(state_path, state)
                started, attempt = time.perf_counter(), 0
                while True:
                    capture = io.StringIO()
                    try:
                        with contextlib.redirect_stdout(Tee(sys.stdout, capture)), contextlib.redirect_stderr(Tee(sys.stderr, capture)):
                            output = M.gifp_eval.v1(factor_data=part, show=False)
                        break
                    except Exception as error:
                        if not recoverable(error):
                            raise
                        attempt += 1
                        time.sleep(min(30, 2 ** min(attempt, 5)))
                metrics = {key: float(value) for key, value in re.findall(
                    r'(ic_ir|ic_mean|max_drawdown|sharpe_ratio|turnover)=([-+0-9.eE]+)', capture.getvalue())}
                if len(metrics) != 5 or not np.isfinite(list(metrics.values())).all():
                    raise ValueError('Incomplete finite official period metrics')
                counts = part.groupby('date').size()
                record = dict(case_id=case_id, experiment=identity, start=window['start'], end=window['end'],
                    role=window['role'], notebook_sha256=notebook_hash, component_source_notebook_sha256=notebook_hash,
                    metrics=metrics, rows=len(part), sections=len(counts), min_rows_per_section=int(counts.min()),
                    evaluation_seconds=time.perf_counter()-started, completed_at=stamp())
                state['completed'].append(record)
                save(state_path, state)
                print('CASE_COMPLETED', json.dumps(record), flush=True)
                del part, output
                gc.collect()
        state.update(status='complete', completed_at=stamp())
        save(state_path, state)
    except Exception as error:
        state.update(status='failed', error_type=type(error).__name__, error=str(error), traceback=traceback.format_exc())
        save(state_path, state)
        raise


if __name__ == '__main__':
    run(sys.argv[1])
