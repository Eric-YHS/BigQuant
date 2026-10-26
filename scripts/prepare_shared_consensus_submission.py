"""Prepare exact consensus Notebooks after shared-kernel, official and native-request gates."""

import argparse
import json
import math
from pathlib import Path
import re

from run_full135_research import sha, source
from run_shared_m055_capture import native_evidence, PARENT_SHA, SCOPE, KEYS, LATE
from run_shared_consensus_research import CANDIDATE_SHA, SPECS, WINDOWS, packaged_source_proof
from run_shared_consensus_checks import REQUESTS


ROOT = Path(__file__).resolve().parents[1]
METRICS = {'ic_mean', 'ic_ir', 'sharpe_ratio', 'turnover', 'max_drawdown'}


def comparison(item):
    if item['rows'] <= 0 or not 0 <= item['max_absolute_difference'] <= 1e-7:
        raise ValueError('An actual source/input or request comparison failed')


def evidence(candidate, capture_plan, capture, research_plan, research, checks_plan, checks, native_proof,
             capture_hash, research_hash):
    """Validate aggregate evidence without transporting any cloud factor rows."""
    if candidate not in SPECS: raise ValueError('Register M057 or M058')
    if (capture['status'] != 'complete' or capture['native_parent'] != native_proof
            or capture['validation_kind'] != 'shared_kernel_replay'):
        raise ValueError('Complete matching parent and shared capture evidence is required')
    coverage = capture['coverage']
    if (not coverage['coverage_validated'] or coverage['sections'] != 19376
            or coverage['output_columns'] != KEYS + ['factor']
            or {r['year'] for r in coverage['yearly_coverage']} != set(range(2021, 2026))
            or sum(r['sections'] for r in coverage['yearly_coverage']) != 19376
            or sum(r['rows'] for r in coverage['yearly_coverage']) != coverage['rows']):
        raise ValueError('Exact full five-year point-in-time coverage is required')
    expected_comparisons = [('early_scored', '2022-01-01 00:00:00', '2023-12-31 23:59:59'),
                            ('late_scored', LATE['start'], LATE['end'])]
    if [(r['label'], r['start'], r['end']) for r in capture['comparisons']] != expected_comparisons:
        raise ValueError('The complete original scored input intervals are required')
    for item in capture['comparisons']:
        comparison(item)
        if not item['keys_equal']: raise ValueError('Scored input keys differ')
    if (research['status'] != 'complete' or research['validation_kind'] != 'shared_kernel_replay'
            or research['capture_state_sha256'] != capture_hash
            or checks['status'] != 'complete' or checks['research_state_sha256'] != research_hash
            or checks['validation_kind'] != 'actual_short_native_requests_plus_shared_kernel_five_year_replay'):
        raise ValueError('Exact completed research and actual request evidence is required')
    if (research_plan['windows'] != WINDOWS or checks_plan['requests'] != REQUESTS
            or checks_plan['absolute_tolerance'] != 1e-7):
        raise ValueError('Keep the registered official windows and all actual request boundaries')
    expected = [(identity, window) for identity in research_plan['candidates'] for window in WINDOWS]
    if len(research['completed']) != len(expected): raise ValueError('All twenty actual official research records are required')
    for record, (identity, window) in zip(research['completed'], expected):
        factor = research['factor_caches'][identity]
        if (record['experiment'] != identity or record['case_id'] != identity + '-' + window['id']
                or any(record[k] != window[k] for k in ['start', 'end'])
                or record['notebook_sha256'] != CANDIDATE_SHA[identity]
                or record['factor_sha256'] != factor['sha256']
                or set(record['metrics']) != METRICS or not all(math.isfinite(v) for v in record['metrics'].values())
                or record['rows'] <= 0 or record['sections'] <= 0):
            raise ValueError('Actual official metrics or exact scored factor lineage differs')
    for identity in SPECS:
        factor = research['factor_caches'][identity]
        actual = checks['candidates'][identity]
        if (factor['notebook_sha256'] != CANDIDATE_SHA[identity] or not factor['coverage_validated']
                or factor['sections'] != 19376 or factor['rows'] != coverage['rows']
                or factor['yearly_coverage'] != coverage['yearly_coverage']
                or not re.fullmatch('[0-9a-f]{64}', factor['sha256'])
                or actual['notebook_sha256'] != CANDIDATE_SHA[identity] or actual['scored_factor'] != factor
                or actual['full_scope_validation_kind'] != 'shared_kernel_replay'
                or len(actual['requests']) != 3):
            raise ValueError('Exact scored replay/native source coverage differs')
        for request, registered in zip(actual['requests'], REQUESTS):
            if (request['request_id'] != registered['id'] or any(request[k] != registered[k] for k in ['start', 'end'])
                    or not request['coverage_validated'] or request['rows'] <= 0
                    or [c['request'] for c in request['checks']] != ['prefix', 'intraday_suffix']):
                raise ValueError('All three actual native request and overlap checks are required')
            comparison(request['scored_input_comparison'])
            for item in request['checks']: comparison(item)
    return [r for r in research['completed'] if r['experiment'] == candidate]


def prepare(args):
    paths = {key: Path(getattr(args, key)) for key in ['capture_state', 'research_state', 'checks_state', 'parent_native_state']}
    plans = {key: ROOT / 'configs' / name for key, name in [
        ('capture', 'shared_m055_capture_ef_plan.json'), ('research', 'shared_consensus_research_eg_plan.json'),
        ('checks', 'shared_consensus_checks_eh_plan.json')]}
    registered = {key: json.loads(path.read_bytes()) for key, path in plans.items()}
    states = {key: json.loads(paths[key + '_state'].read_bytes()) for key in ['capture', 'research', 'checks']}
    for key in ['capture', 'research', 'checks']:
        if states[key]['plan_sha256'] != sha(plans[key]): raise ValueError('Aggregate state belongs to a different frozen plan')
    if registered['research']['capture_plan']['sha256'] != sha(plans['capture']) or registered['checks']['research_plan']['sha256'] != sha(plans['research']):
        raise ValueError('Frozen shared plan linkage differs')
    for plan in registered.values():
        for name, digest in plan['sources'].items():
            if sha(ROOT / 'scripts' / name) != digest: raise ValueError('Registered runner source changed: ' + name)
    proof = native_evidence(dict(plan=dict(file=str(ROOT / 'configs/full135_native_m055_dx_plan.json'),
        sha256=registered['capture']['native_parent']['plan']['sha256']), state=str(paths['parent_native_state'])))
    rows = evidence(args.candidate, registered['capture'], states['capture'], registered['research'], states['research'],
        registered['checks'], states['checks'], proof, sha(paths['capture_state']), sha(paths['research_state']))
    parent = ROOT / 'notebooks/candidates/M055/factor.ipynb'
    if sha(parent) != PARENT_SHA: raise ValueError('Complete parent source changed')
    helper = ROOT / 'src/gifp_factor/consensus_blend.py'
    if sha(helper) != registered['research']['combination_helper']['sha256']: raise ValueError('Registered pure helper changed')
    for identity in SPECS:
        notebook = ROOT / ('notebooks/candidates/' + identity + '/factor.ipynb')
        if sha(notebook) != CANDIDATE_SHA[identity]: raise ValueError('Candidate source changed')
        actual_proof = packaged_source_proof(source(parent), source(notebook), identity, helper.read_text(encoding='utf-8'))
        if (states['research']['source_proofs'][identity] != actual_proof
                or states['checks']['source_proofs'][identity] != actual_proof):
            raise ValueError('Recorded actual packaged main proof differs')
    destination = ROOT / ('submissions/' + args.candidate + '-20261026-prepared')
    manifest = dict(candidate=args.candidate, notebook_sha256=CANDIDATE_SHA[args.candidate],
        validation_kind='actual_short_native_requests_plus_shared_kernel_five_year_replay',
        parent_notebook_sha256=PARENT_SHA, parent_native=proof,
        plan_sha256={key: sha(path) for key, path in plans.items()},
        state_sha256={key: sha(path) for key, path in paths.items()},
        official_research_metrics=rows, coverage=states['research']['factor_caches'][args.candidate],
        source_proof=states['research']['source_proofs'][args.candidate],
        actual_native_requests=states['checks']['candidates'][args.candidate]['requests'])
    aggregate_directory = ROOT / 'experiments' / registered['research']['plan_id']
    aggregate_directory.mkdir(parents=True, exist_ok=True)
    aggregate = dict(plan_id=registered['research']['plan_id'], status='complete',
        validation_kind='shared_kernel_replay', parent_native=proof,
        plan_sha256=manifest['plan_sha256'], state_sha256=manifest['state_sha256'],
        completed=states['research']['completed'], factor_caches=states['research']['factor_caches'],
        source_proofs=states['research']['source_proofs'], parent_comparisons=states['capture']['comparisons'],
        actual_native_requests={identity: item['requests'] for identity, item in states['checks']['candidates'].items()})
    aggregate_path = aggregate_directory / 'results.json'
    aggregate_bytes = (json.dumps(aggregate, indent=2, ensure_ascii=False) + '\n').encode('utf-8')
    if aggregate_path.exists() and aggregate_path.read_bytes() != aggregate_bytes:
        raise ValueError('Accepted aggregate evidence differs; preserve the existing record')
    if not aggregate_path.exists(): aggregate_path.write_bytes(aggregate_bytes)
    destination.mkdir(parents=True, exist_ok=True)
    files = {args.candidate + '.ipynb': (ROOT / ('notebooks/candidates/' + args.candidate + '/factor.ipynb')).read_bytes(),
             'manifest.json': (json.dumps(manifest, indent=2, ensure_ascii=False) + '\n').encode('utf-8')}
    for name, data in files.items():
        path = destination / name
        if path.exists() and path.read_bytes() != data: raise ValueError('Prepared artifact differs; retain existing immutable packet')
        if not path.exists(): path.write_bytes(data)
    print(str(destination))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--candidate', choices=sorted(SPECS), required=True)
    for key in ['capture-state', 'research-state', 'checks-state', 'parent-native-state']:
        parser.add_argument('--' + key, required=True)
    prepare(parser.parse_args())
