"""Freeze M063 after paired official research, shared coverage and real request checks."""

import argparse
import json
from pathlib import Path

from run_full135_research import sha, source
from run_shared_m055_capture import native_evidence, SCOPE, LATE, KEYS, PARENT_SHA
from shared_trimmed_m063 import (CANDIDATE_SHA, DESIGN, WINDOWS, REQUESTS, source_proof,
    comparison, research_records)


ROOT = Path(__file__).resolve().parents[1]


def aggregate_gates(capture, research_plan, research, checks_plan, checks, native, proof,
                    capture_hash, research_hash):
    if (capture['status'] != 'complete' or capture['native_parent'] != native
            or capture['validation_kind'] != 'shared_kernel_replay'):
        raise ValueError('Complete exact parent native and shared capture evidence is required')
    coverage = capture['coverage']; years = coverage['yearly_coverage']
    if (not coverage['coverage_validated'] or coverage['sections'] != 19376
            or coverage['output_columns'] != KEYS + ['factor']
            or {p['year'] for p in years} != set(range(2021, 2026))
            or sum(p['rows'] for p in years) != coverage['rows'] or sum(p['sections'] for p in years) != 19376):
        raise ValueError('Complete point-in-time five-year shared coverage is required')
    expected = [('early_scored', '2022-01-01 00:00:00', '2023-12-31 23:59:59'),
                ('late_scored', LATE['start'], LATE['end'])]
    if [(p['label'], p['start'], p['end']) for p in capture['comparisons']] != expected:
        raise ValueError('Both full scored parent comparisons are required')
    for item in capture['comparisons']:
        comparison(item)
        if not item['keys_equal']: raise ValueError('Parent scored input keys differ')
    if research_plan['windows'] != WINDOWS or research_plan['design'] != DESIGN:
        raise ValueError('The preregistered fixed algorithm and all paired windows are required')
    factor = research_records(research_plan, research, capture, capture_hash, proof)
    if (checks['status'] != 'complete' or checks['research_state_sha256'] != research_hash
            or checks['source_proof'] != proof or checks['notebook_sha256'] != CANDIDATE_SHA
            or checks['scored_factor'] != factor
            or checks['validation_kind'] != 'actual_short_native_requests_plus_shared_kernel_five_year_replay'
            or checks_plan['requests'] != REQUESTS or checks_plan['absolute_tolerance'] != 1e-7
            or len(checks['requests']) != 3):
        raise ValueError('Complete exact M063 actual request evidence is required')
    for actual, request in zip(checks['requests'], REQUESTS):
        if (actual['request_id'] != request['id'] or any(actual[k] != request[k] for k in ['start', 'end'])
                or actual['rows'] <= 0 or not actual['coverage_validated']
                or [p['request'] for p in actual['checks']] != ['prefix', 'intraday_suffix']):
            raise ValueError('Every actual M063 request and causal overlap is required')
        comparison(actual['scored_input_comparison'])
        for item in actual['checks']: comparison(item)
    return factor


def freeze(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() and path.read_bytes() != data: raise ValueError('Retain the existing immutable artifact: ' + str(path))
    if not path.exists(): path.write_bytes(data)


def prepare(args):
    plans = {key: ROOT / 'configs' / name for key, name in [
        ('capture', 'shared_m055_capture_ef_plan.json'), ('research', 'shared_trimmed_m063_et_plan.json'),
        ('checks', 'shared_trimmed_m063_eu_plan.json')]}
    plan = {key: json.loads(path.read_bytes()) for key, path in plans.items()}
    paths = {key: Path(getattr(args, key + '_state')) for key in ['capture', 'research', 'checks', 'parent_native']}
    states = {key: json.loads(paths[key].read_bytes()) for key in ['capture', 'research', 'checks']}
    for key in plans:
        if states[key]['plan_sha256'] != sha(plans[key]): raise ValueError('Aggregate state plan fingerprint differs')
        for name, digest in plan[key]['sources'].items():
            if sha(ROOT / 'scripts' / name) != digest: raise ValueError('Frozen runner source differs: ' + name)
    if (plan['research']['capture_plan']['sha256'] != sha(plans['capture'])
            or plan['checks']['research_plan']['sha256'] != sha(plans['research'])):
        raise ValueError('The frozen shared plan chain differs')
    native = native_evidence(dict(plan=dict(file=str(ROOT / 'configs/full135_native_m055_dx_plan.json'),
        sha256=plan['capture']['native_parent']['plan']['sha256']), state=str(paths['parent_native'])))
    notebook = ROOT / 'notebooks/candidates/M063/factor.ipynb'; parent = ROOT / 'notebooks/candidates/M055/factor.ipynb'
    helper = ROOT / 'src/gifp_factor/trimmed_opinion_blend.py'
    if (sha(notebook) != CANDIDATE_SHA or sha(parent) != PARENT_SHA
            or sha(helper) != plan['research']['combination_helper']['sha256']):
        raise ValueError('Actual complete packaged M063 source differs')
    proof = source_proof(source(parent), source(notebook), helper.read_text(encoding='utf-8'))
    factor = aggregate_gates(states['capture'], plan['research'], states['research'], plan['checks'], states['checks'],
        native, proof, sha(paths['capture']), sha(paths['research']))
    public = dict(plan_id=plan['research']['plan_id'], status='complete', candidate='M063',
        validation_kind='shared_kernel_replay', candidate_notebook_sha256=CANDIDATE_SHA, design=DESIGN,
        plan_sha256={key: sha(path) for key, path in plans.items()}, state_sha256={key: sha(path) for key, path in paths.items()},
        parent_native=native, source_proof=proof, coverage=factor, completed=states['research']['completed'],
        parent_scored_input_comparisons=states['capture']['comparisons'], actual_native_requests=states['checks']['requests'])
    encode = lambda item: (json.dumps(item, ensure_ascii=False, indent=2) + '\n').encode('utf-8')
    freeze(ROOT / 'experiments' / plan['research']['plan_id'] / 'results.json', encode(public))
    destination = ROOT / 'submissions/M063-20261026-prepared'
    freeze(destination / 'M063.ipynb', notebook.read_bytes())
    freeze(destination / 'manifest.json', encode(dict(public, validation_kind='actual_short_native_requests_plus_shared_kernel_five_year_replay')))
    print(str(destination))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ['capture', 'research', 'checks', 'parent-native']: parser.add_argument('--' + key + '-state', required=True)
    prepare(parser.parse_args())
