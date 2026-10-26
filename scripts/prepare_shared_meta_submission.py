"""Prepare actual M064 after accepted model regeneration and complete shared/native gates."""

import argparse
import json
from pathlib import Path

from build_meta_delivery_plans import actual_model
from run_full135_research import sha
from run_shared_m055_capture import native_evidence, SCOPE, KEYS
from shared_meta_m064 import REQUESTS, WINDOWS, research_records, comparison

ROOT = Path(__file__).resolve().parents[1]


def request_gates(plan, state, research, research_hash, proof, candidate_sha):
    if (state['status'] != 'complete' or state['research_state_sha256'] != research_hash
            or state['source_proof'] != proof or state['notebook_sha256'] != candidate_sha
            or state['scored_factor'] != research['factor_caches']['M064']
            or state['validation_kind'] != 'actual_short_native_requests_plus_shared_kernel_five_year_replay'
            or plan['requests'] != REQUESTS or plan['absolute_tolerance'] != 1e-7 or len(state['requests']) != 3):
        raise ValueError('Complete exact actual M064 request evidence is required')
    for actual, expected in zip(state['requests'], REQUESTS):
        if (actual['request_id'] != expected['id'] or any(actual[k] != expected[k] for k in ['start', 'end'])
                or actual['rows'] <= 0 or not actual['coverage_validated']
                or [p['request'] for p in actual['checks']] != ['prefix', 'intraday_suffix']):
            raise ValueError('Every actual meta-model request and causal overlap is required')
        comparison(actual['scored_input_comparison'])
        for item in actual['checks']: comparison(item)


def freeze(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() and path.read_bytes() != data: raise ValueError('Existing immutable M064 artifact differs')
    if not path.exists(): path.write_bytes(data)


def prepare(args):
    paths = {key: ROOT / 'configs' / name for key, name in [
        ('capture', 'shared_m055_capture_ef_plan.json'), ('research', 'shared_meta_m064_ez_plan.json'),
        ('checks', 'shared_meta_m064_fa_plan.json')]}
    plans = {key: json.loads(path.read_bytes()) for key, path in paths.items()}
    state_paths = {key: Path(getattr(args, key + '_state')) for key in ['capture', 'research', 'checks', 'parent_native']}
    states = {key: json.loads(state_paths[key].read_bytes()) for key in ['capture', 'research', 'checks']}
    for key in paths:
        if states[key]['plan_sha256'] != sha(paths[key]): raise ValueError('Meta-model source evidence belongs to another frozen plan')
        for name, digest in plans[key]['sources'].items():
            if sha(ROOT / 'scripts' / name) != digest: raise ValueError('Frozen model delivery source changed: ' + name)
    research = plans['research']
    if (research['windows'] != WINDOWS or research['capture_plan']['sha256'] != sha(paths['capture'])
            or plans['checks']['research_plan']['sha256'] != sha(paths['research'])):
        raise ValueError('Complete shared meta-model plan linkage differs')
    native = native_evidence(dict(plan=dict(file=str(ROOT / 'configs/full135_native_m055_dx_plan.json'),
        sha256=plans['capture']['native_parent']['plan']['sha256']), state=str(state_paths['parent_native'])))
    capture = states['capture']
    if capture['status'] != 'complete' or capture['native_parent'] != native: raise ValueError('Complete exact actual parent capture evidence is required')
    coverage = capture['coverage']; years = coverage['yearly_coverage']
    if (not coverage['coverage_validated'] or coverage['sections'] != 19376 or coverage['output_columns'] != KEYS + ['factor']
            or {p['year'] for p in years} != set(range(2021, 2026))
            or sum(p['rows'] for p in years) != coverage['rows'] or sum(p['sections'] for p in years) != 19376):
        raise ValueError('Complete five-year PIT shared coverage is required')
    expected = [('early_scored', '2022-01-01 00:00:00', '2023-12-31 23:59:59'),
                ('late_scored', '2024-02-01 00:00:00', SCOPE['end'])]
    if [(p['label'], p['start'], p['end']) for p in capture['comparisons']] != expected:
        raise ValueError('Both complete scored parent comparisons are required')
    for item in capture['comparisons']:
        comparison(item)
        if not item['keys_equal']: raise ValueError('Actual parent scored keys differ')
    parameters = ROOT / 'experiments/zr-meta-stack-fit-20261026-ey/parameters.json'
    training_plan = ROOT / 'configs/zr_meta_stack_training_plan.json'; notebook = ROOT / 'notebooks/candidates/M064/factor.ipynb'
    model, accepted_training, proof = actual_model(parameters, training_plan, notebook)
    if (sha(parameters) != research['model']['sha256'] or sha(accepted_training) != research['accepted_training']['sha256']
            or sha(training_plan) != research['training_plan']['sha256'] or sha(notebook) != research['candidate_notebook']['sha256']
            or proof != research['source_proof']): raise ValueError('Actual causal model acceptance or complete package regeneration differs')
    factor = research_records(research, states['research'], capture, sha(state_paths['capture']), proof)
    request_gates(plans['checks'], states['checks'], states['research'], sha(state_paths['research']), proof, sha(notebook))
    public = dict(plan_id=research['plan_id'], candidate='M064', status='complete', notebook_sha256=sha(notebook),
        validation_kind='actual_short_native_requests_plus_shared_kernel_five_year_replay', source_proof=proof,
        model_sha256=sha(parameters), accepted_training_sha256=sha(accepted_training), parent_native=native,
        coverage=factor, parent_packaged_replay_comparison=states['research']['parent_packaged_replay_comparison'],
        completed=states['research']['completed'], actual_native_requests=states['checks']['requests'],
        plan_sha256={key: sha(path) for key, path in paths.items()}, state_sha256={key: sha(path) for key, path in state_paths.items()})
    encoded = (json.dumps(public, ensure_ascii=False, indent=2) + '\n').encode('utf-8')
    freeze(ROOT / 'experiments' / research['plan_id'] / 'results.json', encoded)
    destination = ROOT / 'submissions/M064-20261026-prepared'
    freeze(destination / 'M064.ipynb', notebook.read_bytes()); freeze(destination / 'manifest.json', encoded)
    print(str(destination))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ['capture', 'research', 'checks', 'parent-native']: parser.add_argument('--' + key + '-state', required=True)
    prepare(parser.parse_args())
