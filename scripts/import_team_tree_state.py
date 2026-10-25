"""Verify and import aggregate component comparisons from the GIFP workspace."""

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path


def import_state(path):
    root = Path(__file__).resolve().parents[1]
    state = json.loads(Path(path).read_text(encoding='utf-8'))
    plans = [(p, json.loads(p.read_text(encoding='utf-8'))) for p in (root / 'configs').glob('*.json')]
    matches = [(p, value) for p, value in plans if value.get('plan_id') == state['plan_id']]
    if len(matches) != 1:
        raise ValueError('Expected one matching research plan')
    plan_path, plan = matches[0]
    if hashlib.sha256(plan_path.read_bytes()).hexdigest() != state['plan_sha256']:
        raise ValueError('Research plan fingerprint mismatch')
    metrics = ['ic_mean', 'ic_ir', 'sharpe_ratio', 'turnover', 'max_drawdown']
    allowed = ['case_id', 'experiment', 'start', 'end', 'role', 'notebook_sha256',
               'component_source_notebook_sha256', 'metrics', 'rows', 'sections',
               'min_rows_per_section', 'evaluation_seconds', 'completed_at']
    cases = []
    seen = set()
    expected = {identity + '-' + w['id'] for identity in plan['candidates'] for w in plan['windows']}
    for case in state['completed']:
        if case['case_id'] in seen or case['case_id'] not in expected:
            raise ValueError('Unexpected or duplicate research case')
        seen.add(case['case_id'])
        for identity, key in [(case['experiment'], 'notebook_sha256'), (plan['component_entry'], 'component_source_notebook_sha256')]:
            notebook = root / f'notebooks/candidates/{identity}/factor.ipynb'
            if hashlib.sha256(notebook.read_bytes()).hexdigest() != case[key]:
                raise ValueError('Evaluated source hash differs from local candidate')
        if set(case['metrics']) != set(metrics) or not all(math.isfinite(case['metrics'][key]) for key in metrics):
            raise ValueError('Expected all five finite official metrics')
        cases.append({key: case[key] for key in allowed})
    if state['status'] == 'complete' and seen != expected:
        raise ValueError('Completed state lacks planned cases')
    public = {key: state[key] for key in ['plan_id', 'plan_sha256', 'status']}
    public['completed'] = cases
    if 'component_cache_provenance' in state:
        public['component_cache_provenance'] = state['component_cache_provenance']
    if state['status'] == 'failed':
        public['failure'] = {'type': state.get('error_type'), 'message': state.get('error', '').splitlines()[0]}
    folder = root / 'experiments' / state['plan_id']
    folder.mkdir(exist_ok=True)
    (folder / 'results.json').write_text(json.dumps(public, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
    fields = ['case_id', 'experiment', *metrics, 'rows', 'sections', 'notebook_sha256']
    with (folder / 'metrics.csv').open('w', encoding='utf-8', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for case in cases:
            writer.writerow({**{key: case[key] for key in fields if key in case}, **case['metrics']})
    print(json.dumps({'plan_id': state['plan_id'], 'status': state['status'], 'cases': len(cases)}))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('state')
    import_state(parser.parse_args().state)
