"""Verify the audit implementation and import only aggregate quality counts."""

import hashlib
import json
from pathlib import Path
import sys


root = Path(__file__).resolve().parents[1]
state = json.loads(Path(sys.argv[1]).read_text(encoding='utf-8'))
if state['script_sha256'] != hashlib.sha256((root / 'scripts/run_deep_book_quality.py').read_bytes()).hexdigest():
    raise ValueError('Audit implementation changed')
if state['plan_id'] != 'deep-book-quality-20261023-r':
    raise ValueError('Unexpected audit identifier')
if state['status'] == 'complete' and sorted(record['year'] for record in state['years']) != list(range(2021, 2026)):
    raise ValueError('Incomplete audit years')
for record in state['years']:
    counts = record['counts']
    if counts['eligible_minutes'] <= 0 or any(not isinstance(value, int) or value < 0 or value > counts['eligible_minutes'] for value in counts.values()):
        raise ValueError('Invalid aggregate counts')
keys = ['plan_id', 'status', 'script_sha256', 'scope', 'years']
public = {key: state[key] for key in keys}
folder = root / 'experiments' / state['plan_id']
(folder / 'results.json').write_text(json.dumps(public, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
print(json.dumps(dict(status=state['status'], completed_years=len(state['years']))))
