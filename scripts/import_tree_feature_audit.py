"""Import source-checked aggregate feature availability from the GIFP space."""

import argparse
import hashlib
import json
from pathlib import Path

from audit_tree_feature_availability import embedded_spec, monthly_windows, summarize


def import_summary(path):
    root = Path(__file__).resolve().parents[1]
    plan_path = root / 'configs/tree_feature_availability_plan.json'
    plan = json.loads(plan_path.read_text(encoding='utf-8'))
    state = json.loads(Path(path).read_text(encoding='utf-8'))
    if state['plan_id'] != plan['plan_id'] or state['status'] != 'complete':
        raise ValueError('Complete the registered feature audit first')
    source = root / 'experiments' / plan['plan_id'] / 'source'
    for filename, key in [('audit_tree_feature_availability.py', 'script_sha256'),
                          ('M031.ipynb', 'candidate_sha256'), ('feat.py', 'feature_source_sha256')]:
        if hashlib.sha256((source / filename).read_bytes()).hexdigest() != state['provenance'][key]:
            raise ValueError('Feature audit source fingerprint mismatch')
        if state['provenance'][key] != plan[key]:
            raise ValueError('Feature audit differs from registered source')
    if any(state['provenance'][key] != plan[key] for key in ['start', 'end']):
        raise ValueError('Feature audit range differs from registered scope')
    if state['provenance']['bar1m'] != plan['datasources']['bar1m']:
        raise ValueError('Feature audit data mapping differs')
    expected = [(str(first.date()), str(last.date())) for first, last in monthly_windows(plan['start'], plan['end'])]
    actual = [(item['start'], item['end']) for item in state['months']]
    if actual != expected:
        raise ValueError('Feature audit monthly coverage is incomplete or duplicated')
    names = state['months'][0]['feature_names']
    if len(names) != 136 or len(set(names)) != 136 or len(state['actual_features']) != 135:
        raise ValueError('Feature audit catalogue differs from registered construction')
    if state['actual_features'] != embedded_spec(source / 'M031.ipynb')['actual_features']:
        raise ValueError('Feature audit model names differ from the source candidate')
    if [name for name in names if name != 'abuy_l5'] != state['actual_features']:
        raise ValueError('Feature audit construction differs from the registered 136 names')
    for month in state['months']:
        if month['feature_names'] != names or set(month['finite_counts']) != set(names):
            raise ValueError('Feature audit catalogue changes between months')
        total = month['present_rows']
        if not isinstance(total, int) or isinstance(total, bool) or total <= 0:
            raise ValueError('Invalid feature availability denominator')
        if any(not isinstance(value, int) or isinstance(value, bool) or not 0 <= value <= total
               for value in month['finite_counts'].values()):
            raise ValueError('Invalid finite feature counts')
    recalculated = summarize(state['months'], state['actual_features'])
    if recalculated != state['scopes']:
        raise ValueError('Feature audit scope summaries differ from monthly counts')
    matches = all(recalculated[str(year)]['selected_order_matches_actual'] for year in [2024, 2025, 2026])
    if state['all_prefix_lists_match'] is not matches:
        raise ValueError('Feature audit prefix conclusion differs from counts')
    public = {key: state[key] for key in ['plan_id', 'provenance', 'status', 'months',
                                        'actual_features', 'scopes', 'all_prefix_lists_match', 'equivalence']}
    target = source.parent / 'summary.json'
    target.write_text(json.dumps(public, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print(json.dumps({'plan_id': plan['plan_id'], 'months': len(state['months']),
                      'all_prefix_lists_match': matches, 'path': str(target)}, ensure_ascii=False))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('summary')
    import_summary(parser.parse_args().summary)
