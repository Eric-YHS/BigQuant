"""Evaluate a new current-response base with a verified existing cloud tree cache."""

import ast
import contextlib
import gc
import hashlib
import io
import json
import os
from pathlib import Path
import re
import resource
import sys
import time
import traceback

from run_platform_validation import Tee, load_entry, recoverable, save, stamp


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def notebook_source(path):
    notebook = json.loads(Path(path).read_text(encoding='utf-8'))
    return '\n'.join(''.join(cell['source']) for cell in notebook['cells'] if cell['cell_type'] == 'code')


def tree_source(path):
    source = notebook_source(path)
    node = next(node for node in ast.parse(source).body
                if isinstance(node, ast.FunctionDef) and node.name == 'tree_components_main')
    return ast.get_source_segment(source, node)


def run(plan_path):
    import dai
    import numpy as np
    import pandas as pd
    import psutil
    from bigmodule import M
    from threadpoolctl import threadpool_limits

    path = Path(plan_path)
    plan = json.loads(path.read_text(encoding='utf-8'))
    digest = sha256(path)
    if sha256(__file__) != plan['script_sha256']:
        raise ValueError('Research script differs from registered source')
    state_path = Path(plan['plan_id'] + '.state.json')
    if state_path.exists():
        state = json.loads(state_path.read_text(encoding='utf-8'))
        if state['plan_sha256'] != digest:
            raise ValueError('Research plan changed')
        if state['status'] == 'complete':
            return
        if psutil.pid_exists(state['pid']) and abs(psutil.Process(state['pid']).create_time() - state['process_created']) < .01:
            raise RuntimeError('Existing research process is alive')
    else:
        state = dict(plan_id=plan['plan_id'], plan_sha256=digest, completed=[], started_at=stamp())
    namespace, notebook_hash = load_entry(Path(plan['notebooks']['M033']))
    if notebook_hash != plan['notebook_sha256']:
        raise ValueError('M033 fingerprint mismatch')
    if sha256(plan['current_base_parent_notebook']) != plan['current_base_parent_sha256']:
        raise ValueError('Current-response parent Notebook fingerprint mismatch')
    if not notebook_source(plan['notebooks']['M033']).startswith(
            notebook_source(plan['current_base_parent_notebook']) + '\n\n_current_main = main\n\n'):
        raise ValueError('M033 current-response implementation differs from frozen parent')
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
                state.update(phase='transient_retry', retry=attempt, error_type=type(error).__name__, updated_at=stamp())
                save(state_path, state)
                time.sleep(min(30, 2 ** min(attempt, 5)))

    try:
        with threadpool_limits(limits=1):
            reuse = plan['tree_cache_reuse']
            if sha256(reuse['notebook']) != reuse['notebook_sha256']:
                raise ValueError('Tree cache parent Notebook fingerprint mismatch')
            if tree_source(reuse['notebook']) != tree_source(plan['notebooks']['M033']):
                raise ValueError('Tree cache source differs from M033 tree implementation')
            old_plan = json.loads(Path(reuse['plan']).read_text(encoding='utf-8'))
            if len(old_plan['windows']) != 1 or any(old_plan['windows'][0][key] != plan['calculation_window'][key]
                                                  for key in ['start', 'end']):
                raise ValueError('Tree cache period mismatch')
            if sha256(reuse['file']) != reuse['file_sha256']:
                raise ValueError('Tree cache factor fingerprint mismatch')
            state['component_cache_provenance'] = dict(tree_notebook_sha256=reuse['notebook_sha256'],
                tree_file_sha256=reuse['file_sha256'], tree_function_equal=True, period_equal=True,
                current_base_parent_sha256=plan['current_base_parent_sha256'],
                current_base_computed_independently=True)
            first, last = [plan['calculation_window'][key] for key in ['start', 'end']]
            key = hashlib.sha256((notebook_hash + first + last).encode()).hexdigest()[:16]
            cache = Path('.current-tree-cache') / key
            cache.mkdir(parents=True, exist_ok=True)
            base_path = cache / 'current-base.parquet'
            state.update(phase='current_base_calculation', updated_at=stamp())
            save(state_path, state)
            begin = time.perf_counter()
            if not base_path.exists():
                frame = retry(lambda: namespace['_current_main'](plan['datasources'], first, last))
                temporary = base_path.with_suffix('.tmp.parquet')
                frame.to_parquet(temporary, index=False)
                temporary.replace(base_path)
                del frame
                gc.collect()
            base = pd.read_parquet(base_path)
            trees = pd.read_parquet(reuse['file'])
            factor = namespace['blend_components'](base, trees, namespace['BLEND_SPEC'])
            compute_seconds = time.perf_counter() - begin
            pool = retry(lambda: dai.query('SELECT date, instrument FROM cpt_gifp_2026_instruments',
                         filters={'date': [first, last]}).df())
            pool['instrument'] = pool.instrument.astype(str)
            namespace['validate_factor'](factor, pool, first, last)
            state['component_cache_provenance']['current_base_file_sha256'] = sha256(base_path)
            state['component_cache_provenance']['current_base_rows'] = len(base)
            # Small aggregated diagnostics; individual factor rows remain in the GIFP space.
            aligned = base[['date', 'instrument', 'factor']].merge(trees[['date', 'instrument', 'c_gb']],
                            on=['date', 'instrument'], how='left', validate='one_to_one')
            z = namespace['cross_section_zscore'](aligned.factor, aligned.date)
            delta = .25 * (pd.to_numeric(aligned.c_gb, errors='coerce').to_numpy() - z)
            valid = np.isfinite(delta)
            state['aggregate_diagnostics'] = dict(tree_eligible_fraction=float(valid.mean()),
                saturation_fraction_among_eligible=float((np.abs(delta[valid]) >= .125).mean()),
                delta_absolute_quantiles={str(q): float(np.quantile(np.abs(delta[valid]), q)) for q in [.5, .9, .99]},
                current_base_compute_seconds=compute_seconds)
            del aligned, delta, z, base, trees, pool
            gc.collect()
            for window in plan['windows']:
                case_id = 'M033-' + window['id']
                if any(case['case_id'] == case_id for case in state['completed']):
                    continue
                state.update(phase='official_evaluation', current_case=case_id, updated_at=stamp())
                save(state_path, state)
                subset = factor.loc[factor.date.between(window['start'], window['end'])].copy()
                capture = io.StringIO()
                begin = time.perf_counter()

                def evaluate():
                    with contextlib.redirect_stdout(Tee(sys.stdout, capture)), contextlib.redirect_stderr(Tee(sys.stderr, capture)):
                        return M.gifp_eval.v1(factor_data=subset, show=False)

                output = retry(evaluate)
                metrics = {name: float(value) for name, value in re.findall(
                    r'(ic_ir|ic_mean|max_drawdown|sharpe_ratio|turnover)=([-+0-9.eE]+)', capture.getvalue())}
                if len(metrics) != 5 or not np.isfinite(list(metrics.values())).all():
                    raise ValueError('Expected five finite official metrics')
                counts = subset.groupby('date').size()
                state['completed'].append(dict(case_id=case_id, experiment='M033', start=window['start'],
                    end=window['end'], role=window['role'], notebook_sha256=notebook_hash,
                    component_source_notebook_sha256=notebook_hash, metrics=metrics, rows=len(subset),
                    sections=len(counts), min_rows_per_section=int(counts.min()),
                    evaluation_seconds=time.perf_counter()-begin, completed_at=stamp()))
                save(state_path, state)
                del subset, output
                gc.collect()
            state.update(status='complete', completed_at=stamp(), phase='complete')
            save(state_path, state)
    except Exception as error:
        state.update(status='failed', error_type=type(error).__name__, error=str(error), traceback=traceback.format_exc())
        save(state_path, state)
        raise
    finally:
        state['peak_rss_mib'] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
        save(state_path, state)


if __name__ == '__main__':
    run(sys.argv[1])
