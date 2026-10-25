"""Verify cloud aggregate state and record fixed-regime successor comparisons."""

import argparse
import hashlib
import json
import math
from pathlib import Path
import re

METRICS = ('ic_mean', 'ic_ir', 'sharpe_ratio', 'turnover', 'max_drawdown')
ROOT = Path(__file__).resolve().parents[1]


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def baseline_dominates(baseline, candidate):
    return (all(baseline[key] >= candidate[key] for key in METRICS[:3])
            and all(baseline[key] <= candidate[key] for key in METRICS[3:])
            and any(baseline[key] != candidate[key] for key in METRICS))


def positive_integer(value):
    return isinstance(value, int) and not isinstance(value, bool) and value > 0


def verify_state(state, plan, plan_hash, root=ROOT):
    if state['plan_id'] != plan['plan_id'] or state['plan_sha256'] != plan_hash:
        raise ValueError('Research plan identity or fingerprint differs')
    if state['status'] not in {'running', 'failed', 'complete'}:
        raise ValueError('Unexpected research status')
    for filename, digest in plan['source_sha256'].items():
        if sha256(root / 'scripts' / filename) != digest:
            raise ValueError('Registered source differs from local frozen implementation')
    for identity, registered in plan['notebooks'].items():
        if sha256(root / f'notebooks/candidates/{identity}/factor.ipynb') != registered['sha256']:
            raise ValueError('Registered Notebook differs from local candidate: ' + identity)
    windows = {window['id']: window for window in plan['windows']}
    if len(windows) != len(plan['windows']) or 'PRIMARY24_25' not in windows:
        raise ValueError('Expected unique fixed windows and one primary interval')
    identities = ('M008', *plan['candidates'])
    expected = {identity + '-' + window: (identity, window) for identity in identities for window in windows}
    if len(expected) != len(identities) * len(windows):
        raise ValueError('Duplicate candidate identities in plan')
    seen = {}
    records = []
    fields = ('case_id', 'experiment', 'start', 'end', 'role', 'notebook_sha256',
              'component_source_notebook_sha256', 'metrics', 'rows', 'sections',
              'min_rows_per_section', 'evaluation_seconds', 'completed_at')
    for case in state['completed']:
        case_id = case['case_id']
        if case_id not in expected or case_id in seen:
            raise ValueError('Unexpected or duplicate completed case')
        identity, window_id = expected[case_id]
        window = windows[window_id]
        if case['experiment'] != identity or any(case[key] != window[key] for key in ('start', 'end', 'role')):
            raise ValueError('Completed case differs from registered interval or role')
        if case['notebook_sha256'] != plan['notebooks'][identity]['sha256']:
            raise ValueError('Completed case Notebook fingerprint mismatch')
        if case['component_source_notebook_sha256'] != plan['notebooks'][plan['component_entry']]['sha256']:
            raise ValueError('Completed case component source fingerprint mismatch')
        metrics = case['metrics']
        if set(metrics) != set(METRICS) or not all(isinstance(value, (int, float)) and not isinstance(value, bool)
                                                  and math.isfinite(value) for value in metrics.values()):
            raise ValueError('Expected all five finite official metrics')
        if not all(positive_integer(case[key]) for key in ('rows', 'sections', 'min_rows_per_section')):
            raise ValueError('Invalid aggregate row counts')
        if case['rows'] < case['sections'] * case['min_rows_per_section']:
            raise ValueError('Aggregate counts are inconsistent')
        if not math.isfinite(case['evaluation_seconds']) or case['evaluation_seconds'] < 0:
            raise ValueError('Invalid aggregate evaluation duration')
        seen[case_id] = case
        records.append({key: case[key] for key in fields})
    gates = {}
    for identity, outcome in state.get('primary_gates', {}).items():
        if identity not in plan['candidates'] or outcome not in {'baseline_dominated', 'continue_regime_checks'}:
            raise ValueError('Unexpected primary gate')
        baseline, candidate = seen.get('M008-PRIMARY24_25'), seen.get(identity + '-PRIMARY24_25')
        if baseline is None or candidate is None:
            raise ValueError('Primary gate lacks completed paired evaluations')
        rejected = plan['primary_gate'] and baseline_dominates(baseline['metrics'], candidate['metrics'])
        if (outcome == 'baseline_dominated') != rejected:
            raise ValueError('Primary gate disagrees with official metrics')
        gates[identity] = outcome
    skipped = []
    skipped_ids = set()
    for item in state.get('skipped', []):
        case_id = item['case_id']
        if case_id not in expected or case_id in seen or case_id in skipped_ids:
            raise ValueError('Unexpected, duplicate or already evaluated skipped case')
        identity, window = expected[case_id]
        if (identity == 'M008' or window == 'PRIMARY24_25' or gates.get(identity) != 'baseline_dominated'
                or item['reason'] != 'same_window_primary_baseline_pareto_dominance'):
            raise ValueError('Skipped case is not justified by the registered primary gate')
        skipped_ids.add(case_id)
        skipped.append({'case_id': case_id, 'reason': item['reason']})
    if state['status'] == 'complete' and (set(seen) | skipped_ids != set(expected) or set(gates) != set(plan['candidates'])):
        raise ValueError('Completed state lacks planned cases or final gates')
    public = dict(plan_id=plan['plan_id'], plan_sha256=plan_hash, status=state['status'],
                  completed=records, skipped=skipped, primary_gates=gates)
    provenance = state.get('component_cache_provenance')
    if records and provenance is None:
        raise ValueError('Evaluated state lacks component provenance')
    if provenance is not None:
        context = dict(component_notebook_sha256=plan['notebooks'][plan['component_entry']]['sha256'],
                       baseline_notebook_sha256=plan['notebooks']['M008']['sha256'], **plan['calculation_window'])
        if provenance['context'] != context or provenance['source_functions_equal'] is not True:
            raise ValueError('Component cache context or source equality differs')
        for key in ('baseline_file_sha256', 'components_file_sha256'):
            if not re.fullmatch('[0-9a-f]{64}', provenance[key]):
                raise ValueError('Invalid cache fingerprint')
        reuse = plan.get('baseline_cache_reuse')
        if reuse and (provenance['baseline_file_sha256'] != reuse['file_sha256']
                      or provenance['baseline']['file_sha256'] != reuse['file_sha256']
                      or provenance['baseline']['parent_notebook_sha256'] != reuse['notebook_sha256']
                      or provenance['baseline']['source_equal'] is not True
                      or provenance['baseline']['period_equal'] is not True):
            raise ValueError('Reused baseline cache differs from registered evidence')
        component = provenance['full_components']
        if component['sha256'] != provenance['components_file_sha256']:
            raise ValueError('Component cache hashes disagree')
        if not all(positive_integer(component[key]) for key in ('rows', 'sections')):
            raise ValueError('Invalid component aggregate counts')
        public['component_cache_provenance'] = dict(context=context,
            baseline={key: provenance['baseline'][key] for key in ('kind', 'file_sha256', 'parent_notebook_sha256', 'source_equal', 'period_equal')}
                     if reuse else {'kind': provenance['baseline']['kind']},
            full_components={key: component[key] for key in ('sha256', 'rows', 'sections', 'compute_seconds')},
            baseline_file_sha256=provenance['baseline_file_sha256'],
            components_file_sha256=provenance['components_file_sha256'], source_functions_equal=True)
    for key in ('started_at', 'completed_at', 'process_peak_rss_mib'):
        if key in state:
            public[key] = state[key]
    if state['status'] == 'failed':
        public['failure'] = {'type': state.get('error_type', 'unknown')}
    return public


def build_report(public, plan):
    by_id = {case['case_id']: case for case in public['completed']}
    lines = ['# 第十三轮固定比较', '',
             '区间：2024-01-01 至 2025-12-30。成分在完整区间计算和组合，然后切分固定半年。'
             '以下均为复用研究区间的官方模块指标；公榜综合分由实际提交的实时百分位决定。', '',
             '状态：`' + public['status'] + '`。已评估 ' + str(len(public['completed'])) + ' 项；'
             '按主区间门槛跳过 ' + str(len(public['skipped'])) + ' 项。', '']
    labels = ('主区间', '2024 上半年', '2024 下半年', '2025 上半年', '2025 下半年')
    for label, window in zip(labels, plan['windows']):
        lines += ['## ' + label, '', '| 候选 | IC | ICIR | 夏普 | 换手 | 最大回撤 |',
                  '| --- | ---: | ---: | ---: | ---: | ---: |']
        for identity in ('M008', *plan['candidates']):
            case = by_id.get(identity + '-' + window['id'])
            if case:
                lines.append('| ' + identity + ' | ' + ' | '.join(f"{case['metrics'][key]:.6f}" for key in METRICS) + ' |')
        lines.append('')
    lines += ['## 同区间对照', '',
              '| 候选 | 主区间门槛 | 半年已完成 | IC 提高窗口 | ICIR 提高窗口 | 夏普提高窗口 | 换手降低窗口 | 回撤降低窗口 |',
              '| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |']
    for identity in plan['candidates']:
        pairs = [(by_id.get(identity + '-' + window['id']), by_id.get('M008-' + window['id']))
                 for window in plan['windows'] if window['id'] != 'PRIMARY24_25']
        pairs = [(candidate, base) for candidate, base in pairs if candidate and base]
        counts = [sum((candidate['metrics'][key] > base['metrics'][key]) if key in METRICS[:3]
                      else (candidate['metrics'][key] < base['metrics'][key]) for candidate, base in pairs) for key in METRICS]
        gate = public['primary_gates'].get(identity)
        gate_label = {'baseline_dominated': 'M008 五项支配', 'continue_regime_checks': '继续分期比较'}.get(gate, '待完成')
        lines.append('| ' + identity + ' | ' + gate_label + ' | ' + str(len(pairs)) + ' | '
                     + ' | '.join(str(value) for value in counts) + ' |')
    lines += ['', '主区间门槛只淘汰被同区间 M008 五项共同支配的候选。窗口胜出次数用于检查稳定性，'
              '不等于公榜百分位或综合分。半年 IR、夏普和最大回撤分别属于各自窗口，不能将其平均值当作完整区间指标。', '',
              '证据：[`experiments/' + plan['plan_id'] + '/results.json`](../experiments/' + plan['plan_id'] + '/results.json)。', '']
    return '\n'.join(lines)


def import_state(path, report=False):
    state = json.loads(Path(path).read_text(encoding='utf-8'))
    matches = [(path, json.loads(path.read_text(encoding='utf-8'))) for path in (ROOT / 'configs').glob('*.json')]
    matches = [(path, plan) for path, plan in matches if plan.get('plan_id') == state['plan_id']]
    if len(matches) != 1:
        raise ValueError('Expected one matching local research plan')
    plan_path, plan = matches[0]
    public = verify_state(state, plan, sha256(plan_path))
    folder = ROOT / 'experiments' / plan['plan_id']
    folder.mkdir(parents=True, exist_ok=True)
    (folder / 'results.json').write_text(json.dumps(public, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
    if report:
        (ROOT / 'docs/ROUND13_RESULTS.md').write_text(build_report(public, plan), encoding='utf-8')
    print(json.dumps({'plan_id': public['plan_id'], 'status': public['status'],
                      'completed': len(public['completed']), 'skipped': len(public['skipped'])}))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('state')
    parser.add_argument('--report', action='store_true')
    args = parser.parse_args()
    import_state(args.state, args.report)
