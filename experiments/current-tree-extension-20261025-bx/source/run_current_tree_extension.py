"""Evaluate one larger bounded correction from the frozen M033 components."""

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


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def source(path):
    notebook = json.loads(Path(path).read_text(encoding='utf-8'))
    return '\n'.join(''.join(cell['source']) for cell in notebook['cells'] if cell['cell_type'] == 'code')


def extension_source(parent):
    assignments = [node for node in ast.parse(parent).body if isinstance(node, ast.Assign)
                   and any(isinstance(target, ast.Name) and target.id == 'BLEND_SPEC' for target in node.targets)]
    if len(assignments) != 1:
        raise ValueError('Expected one M033 blend specification')
    old = ast.get_source_segment(parent, assignments[0].value)
    spec = ast.literal_eval(assignments[0].value)
    if spec != {'base': .75, 'lin': 0., 'gb': .25, 'memory': 0., 'delta_limit': .5}:
        raise ValueError('M033 blend differs from the registered extension parent')
    new = dict(spec, delta_limit=1.)
    if parent.count('BLEND_SPEC = ' + old) != 1:
        raise ValueError('Review the M033 blend assignment boundary')
    return parent.replace('BLEND_SPEC = ' + old, 'BLEND_SPEC = ' + repr(new), 1), new


def tree_ast(code):
    matches = [node for node in ast.parse(code).body if isinstance(node, ast.FunctionDef) and node.name == 'tree_components_main']
    if len(matches) != 1:
        raise ValueError('Expected one shared tree implementation')
    return ast.dump(matches[0], include_attributes=False)


def validate(plan):
    for item in [plan['parent'], plan['current_base'], plan['tree_source'], plan['parent_plan']]:
        if sha(item['file']) != item['sha256']:
            raise ValueError('Extension parent source fingerprint mismatch')
    notebook = plan['notebooks']['M035']
    if sha(notebook) != plan['notebook_sha256']:
        raise ValueError('M035 source fingerprint mismatch')
    parent = source(plan['parent']['file'])
    expected, _ = extension_source(parent)
    if source(notebook) != expected:
        raise ValueError('M035 changed more than the single registered delta limit')
    if not parent.startswith(source(plan['current_base']['file']) + '\n\n_current_main = main\n\n'):
        raise ValueError('M033 current base differs from frozen M027')
    if tree_ast(parent) != tree_ast(source(plan['tree_source']['file'])):
        raise ValueError('M033 tree implementation differs from cache source')
    old_plan = json.loads(Path(plan['parent_plan']['file']).read_text(encoding='utf-8'))
    if old_plan['notebook_sha256'] != plan['parent']['sha256'] or old_plan['current_base_parent_sha256'] != plan['current_base']['sha256']:
        raise ValueError('M033 component parent provenance differs')
    if old_plan['calculation_window'] != plan['calculation_window']:
        raise ValueError('M033 component calculation period differs')
    if old_plan['tree_cache_reuse']['notebook_sha256'] != plan['tree_source']['sha256'] or old_plan['tree_cache_reuse']['file_sha256'] != plan['cache']['tree']['sha256']:
        raise ValueError('M033 tree cache provenance differs')
    cache_hashes = {key: sha(value['file']) for key, value in plan['cache'].items()}
    if any(cache_hashes[key] != item['sha256'] for key, item in plan['cache'].items()):
        raise ValueError('Extension cache bytes differ from registered M033 components')
    return dict(parent_notebook_sha256=plan['parent']['sha256'],
        current_base_parent_sha256=plan['current_base']['sha256'], tree_notebook_sha256=plan['tree_source']['sha256'],
        file_sha256=cache_hashes, only_delta_limit_changed=True, current_base_equal=True,
        tree_function_equal=True, period_equal=True, feature_audit='pending')


def run(plan_path):
    import numpy as np
    import pandas as pd
    import psutil
    from bigmodule import M
    from threadpoolctl import threadpool_limits

    plan = json.loads(Path(plan_path).read_text(encoding='utf-8'))
    if sha(__file__) != plan['script_sha256']:
        raise ValueError('Extension script differs from registered source')
    state_path = Path(plan['plan_id'] + '.state.json')
    if state_path.exists():
        state = json.loads(state_path.read_text(encoding='utf-8'))
        if state['plan_sha256'] != sha(plan_path):
            raise ValueError('Extension plan changed')
        if state['status'] == 'complete':
            return
        if psutil.pid_exists(state['pid']) and abs(psutil.Process(state['pid']).create_time()-state['process_created']) < .01:
            raise RuntimeError('Existing extension evaluation is alive')
    else:
        state = dict(plan_id=plan['plan_id'], plan_sha256=sha(plan_path), completed=[], started_at=stamp())
    state.update(status='running', pid=os.getpid(), process_created=psutil.Process().create_time())
    save(state_path, state)
    try:
        state['component_cache_provenance'] = validate(plan)
        namespace, notebook_hash = load_entry(Path(plan['notebooks']['M035']))
        with threadpool_limits(limits=1):
            base, trees = [pd.read_parquet(plan['cache'][key]['file']) for key in ['base', 'tree']]
            first, last = [plan['calculation_window'][key] for key in ['start', 'end']]
            if base.empty or not base.date.between(first, last).all() or (not trees.empty and not trees.date.between(first, last).all()):
                raise ValueError('Component cache falls outside the registered calculation window')
            factor = namespace['blend_components'](base, trees, namespace['BLEND_SPEC'])
            if not np.isfinite(factor.factor).all() or len(factor) != len(base):
                raise ValueError('Invalid fixed-cache extension output')
            del base, trees
            gc.collect()
            for window in plan['windows']:
                if not pd.Timestamp(first) <= pd.Timestamp(window['start']) <= pd.Timestamp(window['end']) <= pd.Timestamp(last):
                    raise ValueError('Evaluation extends outside the calculation window')
                case_id = 'M035-' + window['id']
                if any(case['case_id'] == case_id for case in state['completed']):
                    continue
                part = factor.loc[factor.date.between(window['start'], window['end'])]
                if part.empty:
                    raise ValueError('Empty extension evaluation period')
                state.update(phase='official_evaluation', current_case=case_id, updated_at=stamp())
                save(state_path, state)
                begin, attempt = time.perf_counter(), 0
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
                    raise ValueError('Incomplete finite official extension metrics')
                counts = part.groupby('date').size()
                record = dict(case_id=case_id, experiment='M035', start=window['start'], end=window['end'], role=window['role'],
                    notebook_sha256=notebook_hash, component_source_notebook_sha256=notebook_hash, metrics=metrics,
                    rows=len(part), sections=len(counts), min_rows_per_section=int(counts.min()),
                    evaluation_seconds=time.perf_counter()-begin, completed_at=stamp())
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
