"""Prepare optional M062 with exact actual-parent native capture and scored evidence."""

import argparse
import json
from pathlib import Path

from build_shared_robust_m062 import accepted_parent
from run_full135_research import sha, source
from shared_robust_m062 import (native_contract, source_proof, research_records, REQUESTS,
    comparison, DESIGN, WINDOWS)


ROOT = Path(__file__).resolve().parents[1]


def request_gates(plan, state, research, research_hash, proof, candidate_sha):
    if (state['status'] != 'complete' or state['research_state_sha256'] != research_hash
            or state['notebook_sha256'] != candidate_sha or state['source_proof'] != proof
            or state['scored_factor'] != research['factor_caches']['M062']
            or state['validation_kind'] != 'actual_short_native_requests_plus_shared_kernel_five_year_replay'
            or plan['requests'] != REQUESTS or plan['absolute_tolerance'] != 1e-7 or len(state['requests']) != 3):
        raise ValueError('Complete exact M062 actual native request evidence is required')
    for actual, expected in zip(state['requests'], REQUESTS):
        if (actual['request_id'] != expected['id'] or any(actual[k] != expected[k] for k in ['start', 'end'])
                or not actual['coverage_validated'] or actual['rows'] <= 0
                or [r['request'] for r in actual['checks']] != ['prefix', 'intraday_suffix']):
            raise ValueError('Every actual M062 request and causal overlap is required')
        comparison(actual['scored_input_comparison'])
        for item in actual['checks']: comparison(item)


def freeze(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() and path.read_bytes() != data: raise ValueError('Existing immutable M062 evidence differs')
    if not path.exists(): path.write_bytes(data)


def prepare(args):
    paths = {key: ROOT / 'configs' / name for key, name in [
        ('research', 'shared_robust_m062_er_plan.json'), ('checks', 'shared_robust_m062_es_plan.json'),
        ('native', 'native_m060_eq_plan.json')]}
    plans = {key: json.loads(path.read_bytes()) for key, path in paths.items()}
    states_path = {key: Path(getattr(args, key + '_state')) for key in ['research', 'checks', 'native']}
    states = {key: json.loads(path.read_bytes()) for key, path in states_path.items()}
    for key in paths:
        if states[key]['plan_sha256'] != sha(paths[key]): raise ValueError('Exact M062 parent/research/check plan hashes differ')
    research = plans['research']
    if (research['windows'] != WINDOWS or research['design'] != DESIGN
            or research['native_parent']['plan']['sha256'] != sha(paths['native'])
            or plans['checks']['research_plan']['sha256'] != sha(paths['research'])):
        raise ValueError('Actual parent and robust plan lineage differs')
    for key in ['research', 'checks']:
        for name, digest in plans[key]['sources'].items():
            if sha(ROOT / 'scripts' / name) != digest: raise ValueError('Registered robust source changed: ' + name)
    parent = ROOT / 'notebooks/candidates/M060/factor.ipynb'; candidate = ROOT / 'notebooks/candidates/M062/factor.ipynb'
    helper = ROOT / 'src/gifp_factor/robust_opinion_blend.py'
    accepted = accepted_parent(parent, ROOT / 'experiments/zr-full135-all-rank-fit-20261026-em/training.json',
        ROOT / 'experiments/zr-full135-all-rank-fit-20261026-em/parameters.json')[2]
    if (accepted != research['accepted_parent_training'] or sha(parent) != research['parent_notebook']['sha256']
            or sha(candidate) != research['candidate_notebook']['sha256'] or sha(helper) != research['combination_helper']['sha256']):
        raise ValueError('Actual accepted parent/candidate/helper bytes differ')
    proof = source_proof(source(parent), source(candidate), helper.read_text(encoding='utf-8'), sha(parent))
    manifest = native_contract(plans['native'], states['native'], sha(parent))
    if manifest['notebook_source_sha256'] != proof['parent_source_sha256']:
        raise ValueError('Actual parent capture source differs from the complete M060 package')
    native_path = Path(research['native_parent']['state'])
    files = {key: dict(item, file=(native_path.parent / item['file']).as_posix()) for key, item in manifest['files'].items()}
    capture = dict(native_parent=dict(plan_sha256=states['native']['plan_sha256'], state_sha256=sha(states_path['native']),
        notebook_sha256=sha(parent), manifest_sha256=states['native']['native_capture']['manifest_sha256'],
        validation_kind='actual_parent_native_five_year_call'),
        files=dict(base=files['base'], components=files['components'], M060=files['factor']), coverage=states['native']['scope'])
    factor = research_records(research, states['research'], capture, sha(states_path['native']), proof)
    request_gates(plans['checks'], states['checks'], states['research'], sha(states_path['research']), proof, sha(candidate))
    public = dict(plan_id=research['plan_id'], status='complete', candidate='M062',
        validation_kind='actual_short_native_requests_plus_shared_kernel_five_year_replay',
        notebook_sha256=sha(candidate), parent_notebook_sha256=sha(parent), accepted_parent_training=accepted,
        source_proof=proof, design=DESIGN, parent_native=capture['native_parent'], actual_parent_capture=manifest,
        parent_packaged_replay_comparison=states['research']['parent_packaged_replay_comparison'], coverage=factor,
        plan_sha256={key: sha(path) for key, path in paths.items()},
        state_sha256={key: sha(path) for key, path in states_path.items()},
        completed=states['research']['completed'], actual_native_requests=states['checks']['requests'])
    encoded = (json.dumps(public, indent=2, ensure_ascii=False) + '\n').encode('utf-8')
    freeze(ROOT / 'experiments' / research['plan_id'] / 'results.json', encoded)
    destination = ROOT / 'submissions/M062-20261026-prepared'
    freeze(destination / 'M062.ipynb', candidate.read_bytes()); freeze(destination / 'manifest.json', encoded)
    print(str(destination))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ['research', 'checks', 'native']: parser.add_argument('--' + key + '-state', required=True)
    prepare(parser.parse_args())
