"""Source and aggregate evidence contracts for the fixed trimmed M063 experiment."""

import ast
import hashlib
import json
from pathlib import Path

from run_full135_research import sha, source
from run_shared_m055_capture import PARENT_SHA, SCOPE, KEYS, checked, frame_contract, bounded_provider
from run_shared_consensus_research import validated_capture


CANDIDATE_SHA = '84097b8e060246215dd0a9005d702a0e50f0bab529dcb8127683d5ae86432ace'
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
DESIGN = dict(head_transform='per-date average-tie percentile (rank-.5)/finite_count', head_columns=['c_lin','c_gb','c_clf5','c_clf12','c_clf25','c_book'], stock_pool='discard minimum and maximum head percentiles; mean central four', cross_sectional_standardization_passes=2, cross_sectional_clip=3., base_weight=1., final_output_standardization_passes=2, fallback='M055 standardized M008 base before model availability')
MAIN = '''
def main(datasources,start_date,end_date):
    start,end = _bounds(start_date,end_date)
    base = _base_main(datasources,start.normalize(),end)
    components = tree_components_main(datasources,start.normalize(),end)
    result = trimmed_opinion_blend(base,components)
    return result.loc[result.date.ge(start) & result.date.le(end)].reset_index(drop=True)
'''


def source_proof(parent, candidate, helper):
    function = next(n for n in ast.parse(helper).body if isinstance(n, ast.FunctionDef) and n.name == 'trimmed_opinion_blend')
    if candidate != parent + '\n\n' + ast.get_source_segment(helper, function) + '\n' + MAIN:
        raise ValueError('M063 changed the complete parent kernel, fixed helper or packaged main')
    return dict(parent_notebook_sha256=PARENT_SHA, complete_parent_source_equal=True,
        parent_source_sha256=hashlib.sha256(parent.encode()).hexdigest(), actual_packaged_main_used=True,
        combination_function_ast_sha256=hashlib.sha256(ast.dump(function, include_attributes=False).encode()).hexdigest(), design=DESIGN)


def validate_plan(plan):
    if (plan['candidate'] != 'M063' or plan['windows'] != WINDOWS or plan['design'] != DESIGN
            or plan['candidate_notebook']['sha256'] != CANDIDATE_SHA
            or plan['datasources'] != {'bar1m': 'cpt_gifp_2026_stock_bar1m'}
            or plan.get('early_primary') is not None):
        raise ValueError('Register the fixed M063 algorithm and five paired late windows')
    for name, digest in plan['sources'].items():
        if sha(name) != digest: raise ValueError('Trimmed experiment source changed: ' + name)
    registration, capture, capture_hash = validated_capture(plan)
    helper = checked(plan['combination_helper']).read_text(encoding='utf-8')
    proof = source_proof(source(checked(registration['parent_notebook'])), source(checked(plan['candidate_notebook'])), helper)
    return registration, capture, capture_hash, proof


def comparison(item):
    if item['rows'] <= 0 or not 0 <= item['max_absolute_difference'] <= 1e-7:
        raise ValueError('Actual trimmed replay/native equality comparison failed')


def research_records(plan, state, capture, capture_hash, proof):
    import math
    metrics = {'ic_mean', 'ic_ir', 'sharpe_ratio', 'turnover', 'max_drawdown'}
    if (state['status'] != 'complete' or state['capture_state_sha256'] != capture_hash
            or state['validation_kind'] != 'shared_kernel_replay' or state['source_proof'] != proof
            or state['parent_native'] != capture['native_parent']):
        raise ValueError('Complete exact M063 shared-kernel evidence is required')
    coverage = state['factor_caches']['M063']
    parent = state['factor_caches']['M055']
    if (not coverage['coverage_validated'] or coverage['sections'] != 19376
            or coverage['notebook_sha256'] != CANDIDATE_SHA
            or coverage['rows'] != capture['coverage']['rows']
            or coverage['yearly_coverage'] != capture['coverage']['yearly_coverage']
            or any(parent[key] != capture['files']['M055'][key] for key in ['file', 'sha256', 'rows', 'sections'])
            or parent['notebook_sha256'] != PARENT_SHA):
        raise ValueError('Exact complete trimmed/reference source coverage is required')
    expected = [(identity, w) for w in WINDOWS for identity in ['M055', 'M063']]
    if len(state['completed']) != len(expected): raise ValueError('All ten paired official cases are required')
    for record, (identity, window) in zip(state['completed'], expected):
        factor = state['factor_caches'][identity]
        if (record['case_id'] != identity + '-' + window['id'] or record['experiment'] != identity
                or any(record[k] != window[k] for k in ['start', 'end'])
                or record['factor_sha256'] != factor['sha256'] or record['notebook_sha256'] != factor['notebook_sha256']
                or record['rows'] <= 0 or record['sections'] <= 0 or set(record['metrics']) != metrics
                or not all(math.isfinite(v) for v in record['metrics'].values())):
            raise ValueError('Actual trimmed paired official metrics or scored factor lineage differs')
    return coverage
