"""Dynamic M060 native-capture provenance and fixed M062 robust replay contracts."""

import ast
import hashlib
import json
from pathlib import Path
import re
from datetime import datetime

from run_full135_research import sha, source
from run_shared_m055_capture import SCOPE, KEYS, COMPONENTS, checked, frame_contract, bounded_provider
from shared_robust_m061 import DESIGN, WINDOWS, MAIN, comparison

REQUESTS = [dict(id='EARLY_RANK_MODEL_2023', start='2023-01-03 00:00:00', end='2023-01-06 23:59:59',
                 prefix_end='2023-01-04 23:59:59', suffix_start='2023-01-05 10:00:00'),
            dict(id='FIRST_AVAILABLE_MODEL_2024', start='2024-02-01 00:00:00', end='2024-02-08 23:59:59',
                 prefix_end='2024-02-05 23:59:59', suffix_start='2024-02-07 10:00:00'),
            dict(id='YEAR_PARAMETER_TRANSITION_2025', start='2025-01-26 00:00:00', end='2025-02-14 23:59:59',
                 prefix_end='2025-01-27 23:59:59', suffix_start='2025-02-07 10:00:00')]


def source_proof(parent, candidate, helper, parent_sha):
    function = next(n for n in ast.parse(helper).body if isinstance(n, ast.FunctionDef) and n.name == 'robust_opinion_blend')
    if candidate != parent + '\n\n' + ast.get_source_segment(helper, function) + '\n' + MAIN:
        raise ValueError('M062 changed its complete actual M060 parent, fixed helper or packaged main')
    return dict(parent_notebook_sha256=parent_sha, complete_parent_source_equal=True,
        parent_source_sha256=hashlib.sha256(parent.encode()).hexdigest(), actual_packaged_main_used=True,
        combination_function_ast_sha256=hashlib.sha256(ast.dump(function, include_attributes=False).encode()).hexdigest(), design=DESIGN)


def native_contract(native_plan, state, parent_sha):
    """Check actual complete parent validation and the noncircular capture linkage."""
    import math
    if (native_plan['experiment'] != 'M060' or native_plan['notebook_sha256'] != parent_sha
            or state['status'] != 'complete' or state['notebook_sha256'] != parent_sha
            or state['script_sha256'] != native_plan['script_sha256']):
        raise ValueError('Actual complete M060 native source validation is required')
    scope = state['scope']; years = scope['yearly_coverage']
    if (any(scope[k] != SCOPE[k] for k in SCOPE) or scope['sections'] != 19376
            or not scope['coverage_validated'] or scope['output_columns'] != KEYS + ['factor']
            or {p['year'] for p in years} != set(range(2021, 2026))
            or sum(p['rows'] for p in years) != scope['rows'] or sum(p['sections'] for p in years) != 19376):
        raise ValueError('Complete actual M060 five-year point-in-time coverage is required')
    if len(native_plan['requests']) != 3 or len(state['completed']) != 3:
        raise ValueError('All three actual parent request checks are required')
    for actual, request in zip(state['completed'], native_plan['requests']):
        if (actual['request_id'] != request['id'] or any(actual[k] != request[k] for k in ['start', 'end'])
                or [p['request'] for p in actual['checks']] != ['prefix', 'intraday_suffix']):
            raise ValueError('The actual parent request boundaries differ')
        for item in actual['checks']: comparison(item)
    comparison(scope['scored_input_comparison'])
    if not scope['scored_input_comparison']['keys_equal']: raise ValueError('Parent scored-input keys differ')
    for key, item in scope.items():
        if key.endswith('_comparison') and isinstance(item, dict) and 'max_absolute_difference' in item:
            comparison(item)
    if len(state['evaluations']) != len(native_plan['scope']['evaluations']):
        raise ValueError('Actual parent official metric reproduction is incomplete')
    for actual, expected in zip(state['evaluations'], native_plan['scope']['evaluations']):
        if any(actual[k] != expected[k] for k in ['case_id', 'start', 'end']): raise ValueError('Parent evaluation intervals differ')
        if set(actual['metrics']) != set(expected['expected_metrics']) or any(
                not math.isfinite(actual['metrics'][k]) or abs(actual['metrics'][k] - v) > 1e-5
                for k, v in expected['expected_metrics'].items()):
            raise ValueError('Actual parent five-metric reproduction failed')
    link = state['native_capture']; manifest = link['manifest']
    unlinked = dict(state); unlinked.pop('native_capture')
    digest = hashlib.sha256(json.dumps(unlinked, indent=2, ensure_ascii=False).encode('utf-8')).hexdigest()
    encoded_manifest = json.dumps(manifest, indent=2, ensure_ascii=False).encode('utf-8')
    directory = Path('.native-m060-capture') / native_plan['plan_id']
    if (manifest['capture_kind'] != 'actual_complete_native_m060_calls'
            or manifest['plan_id'] != native_plan['plan_id']
            or manifest['native_state_hash_role'] != 'complete_validation_state_before_capture_link'
            or link['manifest_sha256'] != hashlib.sha256(encoded_manifest).hexdigest()
            or link['manifest_file'] != (directory / 'manifest.json').as_posix()
            or manifest['native_validation_state_sha256'] != digest
            or manifest['plan_sha256'] != state['plan_sha256'] or manifest['script_sha256'] != state['script_sha256']
            or manifest['notebook_sha256'] != parent_sha or manifest['scope'] != SCOPE
            or manifest['datasources'] != native_plan['datasources']):
        raise ValueError('Actual parent native capture linkage differs')
    columns = {'base': KEYS + ['factor'], 'components': KEYS + ['factor'] + COMPONENTS, 'factor': KEYS + ['factor']}
    callables = {'base': '_base_main', 'components': 'tree_components_main', 'factor': 'main'}
    if set(manifest['files']) != set(columns): raise ValueError('All actual parent native call captures are required')
    for key, item in manifest['files'].items():
        if (item['output_columns'] != columns[key] or item['source_callable'] != callables[key]
                or item['file'] != (directory / (key + '.parquet')).as_posix()
                or not re.fullmatch('[0-9a-f]{64}', item['sha256'])
                or item['call_start'] != SCOPE['start'] or item['call_end'] != SCOPE['end']
                or any(not isinstance(item[k], int) or isinstance(item[k], bool) or item[k] <= 0 for k in ['rows', 'sections'])
                or item['rows'] < item['sections']):
            raise ValueError('Actual parent captured source callable or scope differs')
        first, last = map(datetime.fromisoformat, [item['first_date'], item['last_date']])
        if not datetime.fromisoformat(SCOPE['start']) <= first <= last <= datetime.fromisoformat(SCOPE['end']):
            raise ValueError('Actual captured timestamps exceed the parent native scope')
    if any(manifest['files']['factor'][k] != scope[k] for k in ['rows', 'sections']):
        raise ValueError('Captured actual native parent output differs from native coverage')
    if manifest['files']['base']['sections'] != 19376 or datetime.fromisoformat(manifest['files']['components']['first_date']) < datetime(2022, 2, 1):
        raise ValueError('Actual captured base/model availability differs')
    return manifest


def validate_plan(plan):
    if (plan['candidate'] != 'M062' or plan['design'] != DESIGN or plan['windows'] != WINDOWS
            or plan['datasources'] != {'bar1m': 'cpt_gifp_2026_stock_bar1m'}):
        raise ValueError('Register the fixed M062 algorithm on its actual M060 parent')
    for name, digest in plan['sources'].items():
        if sha(name) != digest: raise ValueError('M062 registered source changed: ' + name)
    parent_path = checked(plan['parent_notebook']); candidate_path = checked(plan['candidate_notebook'])
    helper = checked(plan['combination_helper']).read_text(encoding='utf-8')
    proof = source_proof(source(parent_path), source(candidate_path), helper, plan['parent_notebook']['sha256'])
    native_plan = json.loads(checked(plan['native_parent']['plan']).read_bytes())
    state_path = Path(plan['native_parent']['state']); state = json.loads(state_path.read_bytes())
    if state['plan_sha256'] != plan['native_parent']['plan']['sha256']: raise ValueError('Actual M060 native plan changed')
    manifest = native_contract(native_plan, state, plan['parent_notebook']['sha256'])
    link = state['native_capture']
    manifest_path = state_path.parent / link['manifest_file']
    if json.loads(manifest_path.read_bytes()) != manifest:
        raise ValueError('Actual parent capture manifest bytes differ')
    if manifest['notebook_source_sha256'] != hashlib.sha256(source(parent_path).encode()).hexdigest():
        raise ValueError('Captured actual parent source differs')
    files = {key: dict(item, file=(state_path.parent / item['file']).as_posix()) for key, item in manifest['files'].items()}
    for item in files.values(): checked(item)
    # Adapt the actual-native capture to the same small replay flow used by M061.
    capture = dict(native_parent=dict(plan_sha256=state['plan_sha256'], state_sha256=sha(state_path),
        notebook_sha256=plan['parent_notebook']['sha256'], manifest_sha256=link['manifest_sha256'],
        validation_kind='actual_parent_native_five_year_call'),
        files=dict(base=files['base'], components=files['components'], M060=files['factor']),
        coverage=state['scope'])
    return dict(parent_notebook=plan['parent_notebook']), capture, sha(state_path), proof


def research_records(plan, state, capture, capture_hash, proof):
    import math
    metrics = {'ic_mean', 'ic_ir', 'sharpe_ratio', 'turnover', 'max_drawdown'}
    if (state['status'] != 'complete' or state['capture_state_sha256'] != capture_hash
            or state['source_proof'] != proof or state['parent_native'] != capture['native_parent']
            or state['validation_kind'] != 'shared_kernel_replay'):
        raise ValueError('Complete exact M062 shared-kernel source evidence is required')
    comparison(state['parent_packaged_replay_comparison'])
    if state['parent_packaged_replay_comparison']['rows'] != capture['coverage']['rows']:
        raise ValueError('Actual parent packaged replay comparison must cover all five years')
    candidate = state['factor_caches']['M062']; parent = state['factor_caches']['M060']
    if (candidate['notebook_sha256'] != plan['candidate_notebook']['sha256'] or not candidate['coverage_validated']
            or candidate['sections'] != 19376 or candidate['rows'] != capture['coverage']['rows']
            or candidate['yearly_coverage'] != capture['coverage']['yearly_coverage']
            or any(parent[k] != capture['files']['M060'][k] for k in ['file', 'sha256', 'rows', 'sections'])
            or parent['notebook_sha256'] != plan['parent_notebook']['sha256']):
        raise ValueError('Exact actual-parent and robust replay five-year coverage differs')
    expected = [(identity, w) for w in WINDOWS for identity in ['M060', 'M062']]
    if len(state['completed']) != len(expected): raise ValueError('All ten paired actual official cases are required')
    for actual, (identity, window) in zip(state['completed'], expected):
        factor = state['factor_caches'][identity]
        if (actual['case_id'] != identity + '-' + window['id'] or actual['experiment'] != identity
                or any(actual[k] != window[k] for k in ['start', 'end'])
                or actual['factor_sha256'] != factor['sha256'] or actual['notebook_sha256'] != factor['notebook_sha256']
                or set(actual['metrics']) != metrics or not all(math.isfinite(v) for v in actual['metrics'].values())):
            raise ValueError('Actual M062 paired score input lineage differs')
    return candidate
