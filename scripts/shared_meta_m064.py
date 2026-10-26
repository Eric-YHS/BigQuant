"""Dynamic accepted meta-model source and shared-kernel evidence for M064."""

import json
from pathlib import Path

from run_full135_research import sha, source
from run_shared_m055_capture import PARENT_SHA, SCOPE, KEYS, checked, frame_contract, bounded_provider
from run_shared_consensus_research import validated_capture
from shared_robust_m061 import WINDOWS, comparison


REQUESTS = [dict(id='PARENT_FALLBACK_2023', start='2023-01-03 00:00:00', end='2023-01-06 23:59:59',
                 prefix_end='2023-01-04 23:59:59', suffix_start='2023-01-05 10:00:00'),
            dict(id='FIRST_META_MODEL_2024', start='2024-02-01 00:00:00', end='2024-02-08 23:59:59',
                 prefix_end='2024-02-05 23:59:59', suffix_start='2024-02-07 10:00:00'),
            dict(id='YEAR_META_TRANSITION_2025', start='2025-01-26 00:00:00', end='2025-02-14 23:59:59',
                 prefix_end='2025-01-27 23:59:59', suffix_start='2025-02-07 10:00:00')]


def model_source_proof(plan):
    from build_meta_stack_candidate import source_proof
    from import_zr_meta_stack import validate_model
    parent = checked(plan['parent_notebook']); candidate = checked(plan['candidate_notebook'])
    helper = checked(plan['combination_helper']).read_text(encoding='utf-8')
    model = json.loads(checked(plan['model']).read_bytes())
    training = json.loads(checked(plan['accepted_training']).read_bytes())
    audits = validate_model(model)
    if (sha(parent) != PARENT_SHA or training['status'] != 'complete'
            or training.get('model_sha256', training.get('parameters_sha256')) != plan['model']['sha256']
            or training['plan_sha256'] != plan['training_plan']['sha256'] or training['seals'] != audits
            or any(training[key] != model[key] for key in ['features', 'params', 'design', 'provenance', 'input_audit'])):
        raise ValueError('Actual accepted meta parameters, training and parent source differ')
    checked(plan['training_plan'])
    return source_proof(source(parent), source(candidate), model, helper)


def validate_plan(plan):
    if (plan['candidate'] != 'M064' or plan['windows'] != WINDOWS
            or plan['datasources'] != {'bar1m': 'cpt_gifp_2026_stock_bar1m'}):
        raise ValueError('Register the actual accepted M064 and all five paired windows')
    for name, digest in plan['sources'].items():
        if sha(name) != digest: raise ValueError('M064 registered source changed: ' + name)
    registration, capture, capture_hash = validated_capture(plan)
    model = json.loads(checked(plan['model']).read_bytes())
    if (model['provenance']['capture_state']['sha256'] != capture_hash
            or model['provenance']['capture_plan']['sha256'] != plan['capture_plan']['sha256']
            or model['provenance']['opinion_files'] != {key: capture['files'][key] for key in ['base', 'components']}):
        raise ValueError('Accepted causal meta opinions differ from this exact complete parent capture')
    return registration, capture, capture_hash, model_source_proof(plan)


def research_records(plan, state, capture, capture_hash, proof):
    import math
    metrics = {'ic_mean', 'ic_ir', 'sharpe_ratio', 'turnover', 'max_drawdown'}
    if (state['status'] != 'complete' or state['capture_state_sha256'] != capture_hash
            or state['source_proof'] != proof or state['parent_native'] != capture['native_parent']
            or state['validation_kind'] != 'shared_kernel_replay'):
        raise ValueError('Complete exact accepted M064 shared replay evidence is required')
    comparison(state['parent_packaged_replay_comparison'])
    if state['parent_packaged_replay_comparison']['rows'] != capture['coverage']['rows']:
        raise ValueError('Parent packaged replay equality must cover all five years')
    factor = state['factor_caches']['M064']; parent = state['factor_caches']['M055']
    if (not factor['coverage_validated'] or factor['sections'] != 19376
            or factor['notebook_sha256'] != plan['candidate_notebook']['sha256']
            or factor['rows'] != capture['coverage']['rows'] or factor['yearly_coverage'] != capture['coverage']['yearly_coverage']
            or any(parent[k] != capture['files']['M055'][k] for k in ['file', 'sha256', 'rows', 'sections'])
            or parent['notebook_sha256'] != PARENT_SHA):
        raise ValueError('Actual meta-model/reference complete coverage or source differs')
    expected = [(identity, window) for window in WINDOWS for identity in ['M055', 'M064']]
    if len(state['completed']) != len(expected): raise ValueError('All ten actual paired meta-model evaluations are required')
    for actual, (identity, window) in zip(state['completed'], expected):
        item = state['factor_caches'][identity]
        if (actual['case_id'] != identity + '-' + window['id'] or actual['experiment'] != identity
                or any(actual[k] != window[k] for k in ['start', 'end'])
                or actual['notebook_sha256'] != item['notebook_sha256'] or actual['factor_sha256'] != item['sha256']
                or set(actual['metrics']) != metrics or not all(math.isfinite(v) for v in actual['metrics'].values())):
            raise ValueError('Actual meta-model paired metrics or scored-input lineage differs')
    return factor
