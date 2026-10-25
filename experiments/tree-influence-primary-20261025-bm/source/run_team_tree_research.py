"""Reuse component calculations inside GIFP; export only official aggregate metrics."""

import contextlib
import ast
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


def run(plan_path):
    import numpy as np
    import pandas as pd
    import psutil
    from bigmodule import M
    from threadpoolctl import threadpool_limits

    path = Path(plan_path)
    plan = json.loads(path.read_text(encoding='utf-8'))
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    state_path = Path(plan['plan_id'] + '.state.json')
    if state_path.exists():
        state = json.loads(state_path.read_text())
        if state['plan_sha256'] != digest:
            raise ValueError('Changed research plan')
        if state['status'] == 'complete':
            return
        if psutil.pid_exists(state['pid']) and abs(psutil.Process(state['pid']).create_time() - state['process_created']) < .01:
            raise RuntimeError('Existing research process remains alive')
    else:
        state = dict(plan_id=plan['plan_id'], plan_sha256=digest, completed=[], started_at=stamp())
    state.update(pid=os.getpid(), process_created=psutil.Process().create_time(), status='running')
    save(state_path, state)
    entries = {key: load_entry(Path(value)) for key, value in plan['notebooks'].items()}
    ns, _ = entries[plan['component_entry']]
    mapping = {'bar1m': 'cpt_gifp_2026_stock_bar1m'}
    def retry(fn):
        attempt = 0
        while True:
            try:
                return fn()
            except Exception as error:
                if not recoverable(error):
                    raise
                attempt += 1
                time.sleep(min(30, 2 ** min(attempt, 5)))
    try:
        with threadpool_limits(limits=1):
            for window in plan['windows']:
                first, last = window['start'], window['end']
                component_hash = hashlib.sha256((entries[plan['component_entry']][1] + first + last).encode()).hexdigest()[:16]
                cache = Path('.component-cache') / component_hash
                cache.mkdir(parents=True, exist_ok=True)
                if 'component_cache_reuse' in plan:
                    reuse = plan['component_cache_reuse']
                    old_path = Path(reuse['notebook'])
                    if hashlib.sha256(old_path.read_bytes()).hexdigest() != reuse['notebook_sha256']:
                        raise ValueError('Reused component source differs from the registered parent')
                    def source(path):
                        nb = json.loads(Path(path).read_text(encoding='utf-8'))
                        return '\n'.join(''.join(c['source']) for c in nb['cells'] if c['cell_type'] == 'code')
                    old, new = source(old_path), source(plan['notebooks'][plan['component_entry']])
                    def tree_code(text):
                        return ast.get_source_segment(text, next(n for n in ast.parse(text).body
                            if isinstance(n, ast.FunctionDef) and n.name == 'tree_components_main'))
                    if tree_code(old) != tree_code(new) or old.split('_base_main = main')[0] != new.split('_base_main = main')[0]:
                        raise ValueError('Component reuse changed either base or tree implementation')
                    old_plan = json.loads(Path(reuse['plan']).read_text(encoding='utf-8'))
                    if len(old_plan['windows']) != 1 or any(old_plan['windows'][0][key] != window[key] for key in ['start', 'end']):
                        raise ValueError('Component reuse changed the evaluated date range')
                    cache = Path(reuse['directory'])
                    if not all((cache / (name + '.parquet')).exists() for name in ['base', 'tree']):
                        raise ValueError('Reused component cache is incomplete')
                    state['component_cache_provenance'] = dict(parent_notebook_sha256=reuse['notebook_sha256'],
                        source_functions_equal=True, period_equal=True,
                        file_sha256={name: hashlib.sha256((cache / (name + '.parquet')).read_bytes()).hexdigest()
                                     for name in ['base', 'tree']})
                state.update(phase='components', current_window=window['id'], updated_at=stamp())
                save(state_path, state)
                for component, fn in [('base', ns['_base_main']), ('tree', ns['tree_components_main'])]:
                    target = cache / (component + '.parquet')
                    if not target.exists():
                        print('COMPONENT_START', window['id'], component, flush=True)
                        frame = retry(lambda: fn(mapping, first, last))
                        frame.to_parquet(target, index=False)
                        del frame
                        gc.collect()
                base, tree = [pd.read_parquet(cache / (component + '.parquet')) for component in ['base', 'tree']]
                for identity in plan['candidates']:
                    case_id = identity + '-' + window['id']
                    if any(x['case_id'] == case_id for x in state['completed']):
                        continue
                    state.update(phase='official_evaluation', current_case=case_id, updated_at=stamp())
                    save(state_path, state)
                    begin = time.perf_counter()
                    if identity == 'M008':
                        factor = base.copy()
                    else:
                        factor = ns['blend_components'](base, tree, entries[identity][0]['BLEND_SPEC'])
                    capture = io.StringIO()
                    print('CASE_STARTED', case_id, flush=True)
                    def evaluate():
                        with contextlib.redirect_stdout(Tee(sys.stdout, capture)), contextlib.redirect_stderr(Tee(sys.stderr, capture)):
                            return M.gifp_eval.v1(factor_data=factor, show=False)
                    output = retry(evaluate)
                    metrics = {k: float(v) for k, v in re.findall(r'(ic_ir|ic_mean|max_drawdown|sharpe_ratio|turnover)=([-+0-9.eE]+)', capture.getvalue())}
                    if len(metrics) != 5 or not np.isfinite(list(metrics.values())).all():
                        raise ValueError('Incomplete official metrics')
                    counts = factor.groupby('date').size()
                    record = dict(case_id=case_id, experiment=identity, start=first, end=last, role=window['role'],
                                  notebook_sha256=entries[identity][1], component_source_notebook_sha256=entries[plan['component_entry']][1],
                                  metrics=metrics, rows=len(factor), sections=len(counts), min_rows_per_section=int(counts.min()),
                                  evaluation_seconds=time.perf_counter()-begin, completed_at=stamp(),
                                  output_field_names=list(vars(output)) if hasattr(output, '__dict__') else [])
                    state['completed'].append(record)
                    save(state_path, state)
                    print('CASE_COMPLETED', json.dumps(record), flush=True)
                    del factor, output
                    gc.collect()
                del base, tree
                gc.collect()
        state.update(status='complete', completed_at=stamp())
        save(state_path, state)
    except Exception as error:
        state.update(status='failed', error_type=type(error).__name__, error=str(error), traceback=traceback.format_exc())
        save(state_path, state)
        raise


if __name__ == '__main__':
    run(sys.argv[1])
