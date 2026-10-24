"""Verify diagnostic inputs and import annual clock-time aggregates."""

import hashlib
import json
from pathlib import Path
import sys


root = Path(__file__).resolve().parents[1]
state = json.loads(Path(sys.argv[1]).read_text(encoding='utf-8'))
plan_path = root / 'configs/intraday_diagnostics_plan.json'
plan = json.loads(plan_path.read_text(encoding='utf-8'))
for relative, key in [('configs/intraday_diagnostics_plan.json', 'plan_sha256'),
                      ('scripts/run_intraday_diagnostics.py', 'script_sha256'),
                      ('src/gifp_factor/statistics.py', 'statistics_sha256'),
                      (f"notebooks/candidates/{plan['experiment']}/factor.ipynb", 'notebook_sha256')]:
    if hashlib.sha256((root / relative).read_bytes()).hexdigest() != state[key]:
        raise ValueError(f'Diagnostic input fingerprint mismatch: {relative}')
if state['plan_id'] != plan['plan_id'] or state['settings'] != plan['settings']:
    raise ValueError('Diagnostic plan mismatch')
if state['status'] == 'complete' and sorted(item['year'] for item in state['years']) != [item['year'] for item in plan['years']]:
    raise ValueError('Incomplete diagnostic years')
for item in state['years']:
    if len(item['time_of_day']) != 16 or len({cell['time'] for cell in item['time_of_day']}) != 16:
        raise ValueError('Expected sixteen unique clock-time cells')
keys = ['plan_id', 'status', 'plan_sha256', 'script_sha256', 'statistics_sha256', 'notebook_sha256',
        'experiment', 'scope', 'label_usage', 'settings', 'years']
public = {key: state[key] for key in keys}
folder = root / 'experiments' / plan['plan_id']
(folder / 'results.json').write_text(json.dumps(public, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
print(json.dumps(dict(status=state['status'], completed_years=len(state['years']))))
