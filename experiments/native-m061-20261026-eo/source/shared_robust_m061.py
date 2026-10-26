"""Source and aggregate evidence contracts for the fixed robust M061 experiment."""

import ast
import hashlib
import json
from pathlib import Path

from run_full135_research import sha, source
from run_shared_m055_capture import PARENT_SHA, SCOPE, KEYS, checked, frame_contract, bounded_provider
from run_shared_consensus_research import validated_capture


CANDIDATE_SHA = '5ce3937073bd31c40188c2dc1052d9e20c12cb13135d8e913ae0b4f2a1db2c8d'
WINDOWS = [dict(id='PRIMARY24_25', start='2024-01-01 00:00:00', end=SCOPE['end'])]
WINDOWS += [dict(id='H%d_%d' % (year, half), start='%d-%s 00:00:00' % (year, '01-01' if half == 1 else '07-01'),
                 end=('%d-06-30 23:59:59' % year if half == 1 else
                      SCOPE['end'] if year == 2025 else '%d-12-31 23:59:59' % year))
            for year in [2024, 2025] for half in [1, 2]]
REQUESTS = [dict(id='PRE_MODEL_2021', start='2021-01-04 00:00:00', end='2021-01-08 23:59:59',
                 prefix_end='2021-01-05 23:59:59', suffix_start='2021-01-07 10:00:00'),
            dict(id='FIRST_EARLY_MODEL_2022', start='2022-02-01 00:00:00', end='2022-02-10 23:59:59',
                 prefix_end='2022-02-04 23:59:59', suffix_start='2022-02-08 10:00:00'),
            dict(id='EARLY_TO_ORIGINAL_2024', start='2024-01-26 00:00:00', end='2024-02-08 23:59:59',
                 prefix_end='2024-01-31 23:59:59', suffix_start='2024-02-07 10:00:00')]
DESIGN = dict(center='median of six current standardized opinions', mad_multiplier=1.4826,
    radius_multiplier=1.5, minimum_radius=.5, weights=[.5, 1., 1., 1., 1., .5],
    cross_sectional_standardization_passes=2, cross_sectional_clip=3., base_weight=1.)
MAIN = '''
def main(datasources,start_date,end_date):
    start,end = _bounds(start_date,end_date)
    base = _base_main(datasources,start.normalize(),end)
    components = tree_components_main(datasources,start.normalize(),end)
    result = robust_opinion_blend(base,components)
    return result.loc[result.date.ge(start) & result.date.le(end)].reset_index(drop=True)
'''


def source_proof(parent, candidate, helper):
    function = next(n for n in ast.parse(helper).body if isinstance(n, ast.FunctionDef) and n.name == 'robust_opinion_blend')
    if candidate != parent + '\n\n' + ast.get_source_segment(helper, function) + '\n' + MAIN:
        raise ValueError('M061 changed the complete parent kernel, fixed helper or packaged main')
    return dict(parent_notebook_sha256=PARENT_SHA, complete_parent_source_equal=True,
        parent_source_sha256=hashlib.sha256(parent.encode()).hexdigest(), actual_packaged_main_used=True,
        combination_function_ast_sha256=hashlib.sha256(ast.dump(function, include_attributes=False).encode()).hexdigest(), design=DESIGN)


def validate_plan(plan):
    if (plan['candidate'] != 'M061' or plan['windows'] != WINDOWS or plan['design'] != DESIGN
            or plan['candidate_notebook']['sha256'] != CANDIDATE_SHA
            or plan['datasources'] != {'bar1m': 'cpt_gifp_2026_stock_bar1m'}
            or plan.get('early_primary') is not None):
        raise ValueError('Register the fixed M061 algorithm and five paired late windows')
    for name, digest in plan['sources'].items():
        if sha(name) != digest: raise ValueError('Robust experiment source changed: ' + name)
    registration, capture, capture_hash = validated_capture(plan)
    helper = checked(plan['combination_helper']).read_text(encoding='utf-8')
    proof = source_proof(source(checked(registration['parent_notebook'])), source(checked(plan['candidate_notebook'])), helper)
    return registration, capture, capture_hash, proof


def comparison(item):
    if item['rows'] <= 0 or not 0 <= item['max_absolute_difference'] <= 1e-7:
        raise ValueError('Actual robust replay/native equality comparison failed')


def research_records(plan, state, capture, capture_hash, proof):
    import math
    metrics = {'ic_mean', 'ic_ir', 'sharpe_ratio', 'turnover', 'max_drawdown'}
    if (state['status'] != 'complete' or state['capture_state_sha256'] != capture_hash
            or state['validation_kind'] != 'shared_kernel_replay' or state['source_proof'] != proof
            or state['parent_native'] != capture['native_parent']):
        raise ValueError('Complete exact M061 shared-kernel evidence is required')
    coverage = state['factor_caches']['M061']
    parent = state['factor_caches']['M055']
    if (not coverage['coverage_validated'] or coverage['sections'] != 19376
            or coverage['notebook_sha256'] != CANDIDATE_SHA
            or coverage['rows'] != capture['coverage']['rows']
            or coverage['yearly_coverage'] != capture['coverage']['yearly_coverage']
            or any(parent[key] != capture['files']['M055'][key] for key in ['file', 'sha256', 'rows', 'sections'])
            or parent['notebook_sha256'] != PARENT_SHA):
        raise ValueError('Exact complete robust/reference source coverage is required')
    expected = [(identity, w) for w in WINDOWS for identity in ['M055', 'M061']]
    if len(state['completed']) != len(expected): raise ValueError('All ten paired official cases are required')
    for record, (identity, window) in zip(state['completed'], expected):
        factor = state['factor_caches'][identity]
        if (record['case_id'] != identity + '-' + window['id'] or record['experiment'] != identity
                or any(record[k] != window[k] for k in ['start', 'end'])
                or record['factor_sha256'] != factor['sha256'] or record['notebook_sha256'] != factor['notebook_sha256']
                or record['rows'] <= 0 or record['sections'] <= 0 or set(record['metrics']) != metrics
                or not all(math.isfinite(v) for v in record['metrics'].values())):
            raise ValueError('Actual robust paired official metrics or scored factor lineage differs')
    return coverage
