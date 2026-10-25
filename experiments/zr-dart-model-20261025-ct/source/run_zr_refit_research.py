"""Compare fixed refits with one shared market-feature reconstruction in GIFP.

Plan fields: plan_id, script_sha256, component_entry (first refit ID), variants,
candidates (M008/M036 and refit IDs), notebooks {ID:{file,sha256}}, parameters
{refit_ID:{file,sha256}}, datasources, calculation_window, windows, baseline_cache
{file,sha256}, full_cache {file,sha256,manifest,manifest_sha256,plan,plan_sha256}.
The full-cache plan and manifest are the registered zr-successor/ca artifacts.
Notebook/model parameters and aggregate state may leave GIFP; all cache rows stay.
"""

import argparse
import ast
import contextlib
import copy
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


FIELDS = ['lin', 'gb', 'clf5', 'clf12', 'clf25', 'book']
METRICS = {'ic_mean', 'ic_ir', 'sharpe_ratio', 'turnover', 'max_drawdown'}


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for chunk in iter(lambda: handle.read(1024*1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def source(path):
    notebook = json.loads(Path(path).read_text(encoding='utf-8'))
    return '\n'.join(''.join(cell['source']) for cell in notebook['cells'] if cell['cell_type'] == 'code')


def function(text, name):
    matches = [node for node in ast.parse(text).body if isinstance(node, ast.FunctionDef) and node.name == name]
    if len(matches) != 1:
        raise ValueError('Expected one '+name+' implementation')
    return matches[0]


def dump(node):
    return ast.dump(node, include_attributes=False)


def base_prefix(text):
    marker = '\n\n_base_main = main\n\n'
    if text.count(marker) != 1:
        raise ValueError('Review the frozen baseline assignment boundary')
    return text.split(marker)[0].strip()


def model_payload(text):
    import base64
    import zlib
    nodes = [node for node in ast.parse(text).body if isinstance(node, ast.Assign)
             and any(isinstance(target, ast.Name) and target.id == 'REFIT_PAYLOAD' for target in node.targets)]
    if len(nodes) != 1:
        raise ValueError('Expected one frozen refit payload')
    return json.loads(zlib.decompress(base64.b64decode(ast.literal_eval(nodes[0].value))))


def code_without_payload(text):
    tree = ast.parse(text)
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(isinstance(target, ast.Name) and target.id == 'REFIT_PAYLOAD' for target in node.targets):
            node.value = ast.Constant(value='REGISTERED_MODEL_PAYLOAD')
    return dump(tree)


def feature_kernel(full_tree):
    """Exclude only the appended new-feature calculation from the shared kernel."""
    compute = next(node for node in full_tree.body if isinstance(node, ast.FunctionDef) and node.name == 'compute')
    prefix = []
    for node in compute.body:
        if isinstance(node, ast.Assign) and any(isinstance(target, ast.Name) and target.id == 'row_year' for target in node.targets):
            break
        if isinstance(node, ast.Assign) and any(isinstance(target, ast.Name) and target.id.startswith('refit_') for target in node.targets):
            continue
        if isinstance(node, ast.Assign) and ast.unparse(node).startswith('refit_panel.'):
            continue
        if isinstance(node, ast.For) and 'setattr(refit_panel' in ast.unparse(node):
            continue
        if isinstance(node, ast.If) and 'refit_feature_names' in ast.unparse(node):
            continue
        prefix.append(node)
    return dump(ast.Module(body=prefix, type_ignores=[]))


def verify_common_feature_source(refit_source, full_source):
    refit, full = function(refit_source, 'refit_components_main'), function(full_source, 'tree_components_main')
    if base_prefix(refit_source) != base_prefix(full_source):
        raise ValueError('Refit changed the M008 baseline source')
    for name in ['FEATURES', 'SLOT_SQL', 'LOOKBACK_DAYS', 'SEALS', 'COMPONENTS', 'BOOK_WEIGHT', 'LINEAR', 'GBDT']:
        def assignment(tree):
            matches = [node for node in tree.body if isinstance(node, ast.Assign)
                       and any(isinstance(target, ast.Name) and target.id == name for target in node.targets)]
            if len(matches) != 1:
                raise ValueError('Review shared full-tree assignment '+name)
            return dump(matches[0].value)
        if assignment(refit) != assignment(full):
            raise ValueError('Refit changed the shared full-tree construction '+name)
    for name in ['clean', 'roll', 'shift', 'tod_hist_mean', 'day_cummean', 'base_series',
                 'zscore', 'load_trees', 'predict_trees']:
        left = next(node for node in refit.body if isinstance(node, ast.FunctionDef) and node.name == name)
        right = next(node for node in full.body if isinstance(node, ast.FunctionDef) and node.name == name)
        if dump(left) != dump(right):
            raise ValueError('Refit changed the shared feature helper '+name)
    if dump(next(node for node in refit.body if isinstance(node, ast.ClassDef) and node.name == '_Panel')) != dump(
            next(node for node in full.body if isinstance(node, ast.ClassDef) and node.name == '_Panel')):
        raise ValueError('Refit changed the shared panel reconstruction')
    if feature_kernel(refit) != feature_kernel(full):
        raise ValueError('Refit changed source queries, grid, or cross-sectional feature math')


def derive_shared_component_source(text, identities):
    """Remove cached v3 inference; share the training-normalized refit X once."""
    if not identities or len(set(identities)) != len(identities) or any(not re.fullmatch(r'M[0-9]+', value) for value in identities):
        raise ValueError('Use distinct fixed refit experiment identifiers')
    tree = copy.deepcopy(function(text, 'refit_components_main'))
    tree.name = 'shared_refit_components_main'
    for index, node in enumerate(tree.body):
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            name = node.targets[0].id
            if name == 'COMPONENTS':
                node.value = ast.List(elts=[], ctx=ast.Load())
            elif name == 'BOOK_WEIGHT':
                node.value = ast.Constant(value=0.)
            elif name == 'refit':
                node.value = ast.Subscript(value=ast.Name(id='MULTI_REFIT_PAYLOADS', ctx=ast.Load()),
                                          slice=ast.Constant(value=identities[0]), ctx=ast.Load())
    compute = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == 'compute')
    for node in compute.body:
        if isinstance(node, ast.Assign) and any(isinstance(target, ast.Name) and target.id == 'refit_feature_names' for target in node.targets):
            node.value = ast.parse("list(dict.fromkeys(name for item in MULTI_REFIT_PAYLOADS.values() for name in item['features']))", mode='eval').body
        if isinstance(node, ast.Assign) and any(isinstance(target, ast.Name) and target.id == 'CZ' for target in node.targets):
            keys = [*FIELDS, *(identity+suffix for identity in identities for suffix in ['lin', 'gb'])]
            node.value = ast.parse('{key: np.full((P.T, P.N), np.nan) for key in '+repr(keys)+'}', mode='eval').body
    loop = next(node for node in compute.body if isinstance(node, ast.For) and isinstance(node.target, ast.Name) and node.target.id == 'sy')
    new_body = []
    skip_refit_loop = False
    for node in loop.body:
        is_refit_prediction = (isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Tuple)
            and [target.id for target in node.targets[0].elts if isinstance(target, ast.Name)] == ['linear_refit', 'tree_refit'])
        if is_refit_prediction:
            new_body.extend(ast.parse('''for identity, payload in MULTI_REFIT_PAYLOADS.items():
    models = {item['seal']: item for item in payload['seals']}
    linear_refit, tree_refit = predict_refit_components(refit_X, refit_feature_names, payload['features'], models[int(sy)])
    for suffix, raw_prediction in [('lin', linear_refit), ('gb', tree_refit)]:
        prediction = np.full((len(R), P.N), np.nan)
        prediction[rr, nn] = raw_prediction
        CZ[identity+suffix][R] = np.where(pr, np.nan_to_num(zscore(prediction)), np.nan)
''').body)
            skip_refit_loop = True
            continue
        if skip_refit_loop:
            if not isinstance(node, ast.For) or ast.unparse(node.target) != '(key, raw_prediction)':
                raise ValueError('Review the original refit component assignment loop')
            skip_refit_loop = False
            continue
        new_body.append(node)
    if skip_refit_loop:
        raise ValueError('Incomplete replacement of original refit assignments')
    loop.body = new_body
    compute.body = [node for node in compute.body if not (isinstance(node, ast.Assign)
        and any(isinstance(target, ast.Name) and target.id in ['B', 'Z', 'slow_book'] for target in node.targets))]
    additional = ['c_'+identity+suffix for identity in identities for suffix in ['lin', 'gb']]
    for node in ast.walk(tree):
        if isinstance(node, ast.List) and all(isinstance(item, ast.Constant) and isinstance(item.value, str) for item in node.elts):
            values = [item.value for item in node.elts]
            if 'factor' in values and 'c_v2lin' in values:
                node.elts.extend(ast.Constant(value=name) for name in additional)
    ast.fix_missing_locations(tree)
    derived = ast.unparse(tree)
    compile(derived, '<shared refit research>', 'exec')
    return derived


def parse_metrics(log):
    import math
    values = {key: float(value) for key, value in re.findall(
        r'\b(ic_ir|ic_mean|max_drawdown|sharpe_ratio|turnover)=([-+0-9.eE]+)', log)}
    if set(values) != METRICS or not all(math.isfinite(value) for value in values.values()):
        raise ValueError('Expected exactly five finite official metrics')
    return values


def evaluation_phases(plan):
    """Optionally expose every candidate's primary result before regime checks."""
    windows = plan['windows']
    if len({window['id'] for window in windows}) != len(windows):
        raise ValueError('Evaluation window identifiers must be unique')
    if not plan.get('primary_first', False):
        return [windows]
    primary = [window for window in windows if window['id'] == 'PRIMARY24_25']
    if len(primary) != 1:
        raise ValueError('Primary-first scheduling requires one primary window')
    if any(primary[0][key] != plan['calculation_window'][key] for key in ['start', 'end']):
        raise ValueError('Primary window must match the registered calculation interval')
    remaining = [window for window in windows if window['id'] != 'PRIMARY24_25']
    return [primary, remaining] if remaining else [primary]


def validate_inputs(plan):
    texts, namespaces, payloads = {}, {}, {}
    for identity, item in plan['notebooks'].items():
        if sha(item['file']) != item['sha256']:
            raise ValueError('Registered Notebook fingerprint mismatch '+identity)
        texts[identity] = source(item['file'])
        namespaces[identity] = load_entry(Path(item['file']))[0]
    reference = plan['component_entry']
    variants = plan['variants']
    if reference not in variants or not variants or set(plan['parameters']) != set(variants):
        raise ValueError('Register every refit parameter artifact')
    for identity in variants:
        if code_without_payload(texts[identity]) != code_without_payload(texts[reference]):
            raise ValueError('Refit candidates differ outside their registered parameter payloads')
        verify_common_feature_source(texts[identity], texts['M036'])
        item = plan['parameters'][identity]
        if sha(item['file']) != item['sha256']:
            raise ValueError('Registered refit parameter fingerprint mismatch')
        model = json.loads(Path(item['file']).read_text(encoding='utf-8'))
        if model['status'] != 'complete':
            raise ValueError('Complete model training before research')
        expected = dict(features=model['features'], seals=[{key: value for key, value in seal.items()
            if key in ['seal', 'linear', 'trees']} for seal in model['seals']])
        payloads[identity] = model_payload(texts[identity])
        if payloads[identity] != expected:
            raise ValueError('Candidate embeds different refit parameters')
    if base_prefix(texts[reference]) != texts['M008'].strip():
        raise ValueError('Refit embedded baseline differs from M008')
    cache = plan['full_cache']
    for key, expected_key in [('file', 'sha256'), ('manifest', 'manifest_sha256'), ('plan', 'plan_sha256')]:
        if sha(cache[key]) != cache[expected_key]:
            raise ValueError('Registered full-v3 cache provenance differs '+key)
    parent_plan = json.loads(Path(cache['plan']).read_text(encoding='utf-8'))
    manifest = json.loads(Path(cache['manifest']).read_text(encoding='utf-8'))
    if parent_plan['calculation_window'] != plan['calculation_window']:
        raise ValueError('Full-v3 cache calculation interval differs')
    if parent_plan['notebooks']['M036']['sha256'] != plan['notebooks']['M036']['sha256']:
        raise ValueError('Full-v3 cached implementation differs')
    expected_context = dict(component_notebook_sha256=plan['notebooks']['M036']['sha256'],
        baseline_notebook_sha256=plan['notebooks']['M008']['sha256'], **plan['calculation_window'])
    if manifest['context'] != expected_context or manifest['files']['components']['sha256'] != cache['sha256']:
        raise ValueError('Full-v3 cache manifest differs from registered bytes or sources')
    baseline = plan['baseline_cache']
    if sha(baseline['file']) != baseline['sha256'] or parent_plan['baseline_cache_reuse']['file_sha256'] != baseline['sha256']:
        raise ValueError('Baseline cache differs from the registered full-v3 research source')
    return texts, namespaces, payloads


def run(plan_path):
    import dai
    import pandas as pd
    import psutil
    from bigmodule import M
    from threadpoolctl import threadpool_limits

    plan = json.loads(Path(plan_path).read_text(encoding='utf-8'))
    if sha(__file__) != plan['script_sha256']:
        raise ValueError('Research script differs from registered source')
    state_path = Path(plan['plan_id']+'.state.json')
    if state_path.exists():
        state = json.loads(state_path.read_text(encoding='utf-8'))
        if state['plan_sha256'] != sha(plan_path):
            raise ValueError('Refit research plan changed')
        if state['status'] == 'complete':
            return
        if psutil.pid_exists(state['pid']) and abs(psutil.Process(state['pid']).create_time()-state['process_created']) < .01:
            raise RuntimeError('Existing refit research remains alive')
    else:
        state = dict(plan_id=plan['plan_id'], plan_sha256=sha(plan_path), completed=[], started_at=stamp())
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
                time.sleep(min(30, 2**min(attempt, 5)))
    try:
        texts, namespaces, payloads = validate_inputs(plan)
        reference = plan['component_entry']
        namespace = dict(namespaces[reference])
        derived = derive_shared_component_source(texts[reference], plan['variants'])
        namespace['MULTI_REFIT_PAYLOADS'] = payloads
        exec(compile(derived, '<registered shared refit research>', 'exec'), namespace)
        first, last = [plan['calculation_window'][key] for key in ['start', 'end']]
        context = dict(derived_source_sha256=hashlib.sha256(derived.encode()).hexdigest(),
            notebook_sha256={key: plan['notebooks'][key]['sha256'] for key in plan['variants']}, start=first, end=last)
        key = hashlib.sha256(json.dumps(context, sort_keys=True).encode()).hexdigest()[:16]
        cache = Path(plan.get('cache_directory', '.zr-refit-cache'))/key
        cache.mkdir(parents=True, exist_ok=True)
        target, manifest_path = cache/'refit-components.parquet', cache/'components.json'
        with threadpool_limits(limits=1):
            if target.exists():
                manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
                if manifest['context'] != context or manifest['sha256'] != sha(target):
                    raise ValueError('Shared refit cache differs from its source and byte manifest')
            else:
                state.update(phase='shared_refit_features', updated_at=stamp())
                save(state_path, state)
                begin = time.perf_counter()
                refits = retry(lambda: namespace['shared_refit_components_main'](plan['datasources'], first, last))
                columns = ['date', 'instrument']+['c_'+identity+suffix for identity in plan['variants'] for suffix in ['lin', 'gb']]
                refits = refits[columns]
                if refits.duplicated(['date', 'instrument']).any():
                    raise ValueError('Duplicate shared refit output keys')
                temporary = target.with_suffix('.tmp.parquet')
                refits.to_parquet(temporary, index=False)
                temporary.replace(target)
                manifest = dict(context=context, sha256=sha(target), rows=len(refits),
                    sections=int(refits.date.nunique()), compute_seconds=time.perf_counter()-begin)
                save(manifest_path, manifest)
                del refits
                gc.collect()
            base = pd.read_parquet(plan['baseline_cache']['file'])
            full = pd.read_parquet(plan['full_cache']['file'])
            refits = pd.read_parquet(target)
            joined = full.merge(refits, on=['date', 'instrument'], how='outer', validate='one_to_one', indicator=True)
            if joined.empty or not joined['_merge'].eq('both').all():
                raise ValueError('Refit and full-v3 component source grids differ')
            state['component_cache_provenance'] = dict(baseline_file_sha256=plan['baseline_cache']['sha256'],
                full_components_file_sha256=plan['full_cache']['sha256'], refit_components=manifest,
                common_feature_source_equal=True, source_component_standardization='same raw source grid; before official pool merge',
                parameters_sha256={key: item['sha256'] for key, item in plan['parameters'].items()})
            save(state_path, state)
            pool = retry(lambda: dai.query('SELECT date, instrument FROM cpt_gifp_2026_instruments', filters={'date':[first,last]}).df())
            pool['instrument'] = pool.instrument.astype(str)
            for phase_windows in evaluation_phases(plan):
                for identity in plan['candidates']:
                    if identity == 'M008':
                        factor = base.copy()
                    elif identity == 'M036':
                        factor = namespaces['M036']['blend_components'](base, full, namespaces['M036']['BLEND_SPEC'])
                    else:
                        components = joined[['date', 'instrument']+['c_'+name for name in FIELDS]
                            +['c_'+identity+suffix for suffix in ['lin','gb']]].rename(
                                columns={'c_'+identity+'lin':'c_v2lin', 'c_'+identity+'gb':'c_v2gb'})
                        assembled_path = cache/(identity+'-components.parquet')
                        registered = manifest.setdefault('assembled', {}).get(identity)
                        if assembled_path.exists():
                            if not registered or registered['sha256'] != sha(assembled_path):
                                raise ValueError('Unregistered or modified assembled refit components')
                        else:
                            components.to_parquet(assembled_path, index=False)
                            manifest['assembled'][identity] = dict(sha256=sha(assembled_path), rows=len(components))
                            save(manifest_path, manifest)
                        state.setdefault('comparison_components', {})[identity] = dict(
                            base=str(Path(plan['baseline_cache']['file']).resolve()),
                            components=str(assembled_path.resolve()), base_sha256=plan['baseline_cache']['sha256'],
                            components_sha256=manifest['assembled'][identity]['sha256'], start=first, end=last)
                        save(state_path, state)
                        factor = namespaces[identity]['blend_refit_components'](base, components)
                    namespaces['M008']['validate_factor'](factor, pool, first, last)
                    for window in phase_windows:
                        if not pd.Timestamp(first) <= pd.Timestamp(window['start']) <= pd.Timestamp(window['end']) <= pd.Timestamp(last):
                            raise ValueError('Research window falls outside the registered calculation range')
                        case_id = identity+'-'+window['id']
                        if any(case['case_id'] == case_id for case in state['completed']):
                            continue
                        state.update(phase='official_evaluation', current_case=case_id, updated_at=stamp())
                        save(state_path, state)
                        part = factor.loc[factor.date.between(window['start'],window['end'])].copy()
                        begin = time.perf_counter()
                        def evaluate():
                            capture = io.StringIO()
                            with contextlib.redirect_stdout(Tee(sys.stdout,capture)), contextlib.redirect_stderr(Tee(sys.stderr,capture)):
                                output = M.gifp_eval.v1(factor_data=part, show=False)
                            return parse_metrics(capture.getvalue())
                        metrics = retry(evaluate)
                        counts = part.groupby('date').size()
                        state['completed'].append(dict(case_id=case_id, experiment=identity, start=window['start'], end=window['end'],
                            role=window['role'], notebook_sha256=plan['notebooks'][identity]['sha256'],
                            component_source_notebook_sha256=plan['notebooks'][reference]['sha256'], metrics=metrics,
                            rows=len(part), sections=len(counts), min_rows_per_section=int(counts.min()),
                            evaluation_seconds=time.perf_counter()-begin, completed_at=stamp()))
                        save(state_path,state)
                        print('CASE_COMPLETED',json.dumps(state['completed'][-1]),flush=True)
                        del part
                        gc.collect()
                    del factor
                    gc.collect()
        expected = {identity+'-'+window['id'] for identity in plan['candidates'] for window in plan['windows']}
        if len(state['completed']) != len(expected) or {case['case_id'] for case in state['completed']} != expected:
            raise ValueError('Research does not account for every registered case')
        state.update(status='complete', completed_at=stamp())
        save(state_path,state)
    except Exception as error:
        state.update(status='failed',error_type=type(error).__name__,error=str(error),traceback=traceback.format_exc())
        save(state_path,state)
        raise


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('plan')
    run(parser.parse_args().plan)
