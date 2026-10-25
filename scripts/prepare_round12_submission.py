"""Freeze the selected Notebook after native and aggregate checks complete."""

import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
IDENTITY = 'M035'
NATIVE_PLAN = 'current-tree-extension-checks-20261025-by'
RESEARCH_PLAN = 'current-tree-extension-20261025-bx'
METRICS = {'ic_mean', 'ic_ir', 'sharpe_ratio', 'turnover', 'max_drawdown'}


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def prepare(check_only=False):
    audit_plan = json.loads((ROOT/'configs/tree_feature_availability_plan.json').read_text(encoding='utf-8'))
    sources = {
        'native': ROOT/'experiments'/NATIVE_PLAN/'checks.json',
        'research': ROOT/'experiments'/RESEARCH_PLAN/'results.json',
        'feature_audit': ROOT/'experiments'/audit_plan['plan_id']/'summary.json',
    }
    pending = [key for key, path in sources.items() if not path.exists()]
    if pending:
        print(json.dumps({'candidate': IDENTITY, 'status': 'waiting', 'pending': pending}))
        return
    native, research, audit = [json.loads(sources[key].read_text(encoding='utf-8'))
                               for key in ['native', 'research', 'feature_audit']]
    if any(item['status'] != 'complete' for item in [native, research, audit]):
        raise ValueError('Complete all registered checks before freezing')
    native_plan_path = ROOT/'configs/current_tree_extension_checks_plan.json'
    native_plan = json.loads(native_plan_path.read_text(encoding='utf-8'))
    research_plan_path = ROOT/'configs/current_tree_extension_plan.json'
    research_plan = json.loads(research_plan_path.read_text(encoding='utf-8'))
    for item, identity, plan_path in [(native, NATIVE_PLAN, native_plan_path),
                                       (research, RESEARCH_PLAN, research_plan_path)]:
        if item['plan_id'] != identity or item['plan_sha256'] != sha(plan_path):
            raise ValueError('Evidence belongs to another registered plan')
    notebook = ROOT/f'notebooks/candidates/{IDENTITY}/factor.ipynb'
    fingerprint = sha(notebook)
    if native['notebook_sha256'] != fingerprint:
        raise ValueError('Native verification belongs to another Notebook')
    requests = {case['id']: case for case in native_plan['requests']}
    if len(native['completed']) != len(requests) or {case['request_id'] for case in native['completed']} != set(requests):
        raise ValueError('Native request checks are incomplete')
    for case in native['completed']:
        expected = requests[case['request_id']]
        if (case['start'], case['end']) != (expected['start'], expected['end']):
            raise ValueError('Native request dates differ')
        if len(case['checks']) != 2 or {check['request'] for check in case['checks']} != {'prefix', 'intraday_suffix'}:
            raise ValueError('Native overlap checks are incomplete')
        if any(not math.isfinite(check['max_absolute_difference']) or check['max_absolute_difference'] > 1e-7
               for check in case['checks']):
            raise ValueError('Native request boundaries differ')
    scope = native['scope']
    if not scope['coverage_validated'] or scope['output_columns'] != ['date', 'instrument', 'factor']:
        raise ValueError('Native output schema or coverage failed')
    if (scope['start'], scope['end']) != (native_plan['scope']['start'], native_plan['scope']['end']):
        raise ValueError('Native scope dates differ')
    comparison = scope['scored_input_comparison']
    registered_comparison = native_plan['scope']['comparison_components']
    if (comparison['start'], comparison['end']) != (registered_comparison['start'], registered_comparison['end']):
        raise ValueError('Native comparison dates differ')
    if not comparison['keys_equal'] or not math.isfinite(comparison['max_absolute_difference']) or comparison['max_absolute_difference'] > 1e-7:
        raise ValueError('Native output differs from the scored research inputs')
    if audit['all_prefix_lists_match'] is not True or len(audit['months']) != 60:
        raise ValueError('Feature selection differs from causal prefixes')
    if audit['provenance']['candidate_sha256'] != sha(ROOT/'notebooks/candidates/M031/factor.ipynb'):
        raise ValueError('Feature audit belongs to another tree source')
    cases = {case['case_id']: case for case in research['completed']}
    expected_ids = {IDENTITY+'-'+label for label in ['PRIMARY24_25', 'Y2024', 'Y2025']}
    if set(cases) != expected_ids or len(research['completed']) != 3:
        raise ValueError('Expected primary and both annual evaluations')
    if any(case['notebook_sha256'] != fingerprint for case in cases.values()):
        raise ValueError('Research source differs from the selected Notebook')
    windows = {IDENTITY+'-'+window['id']: window for window in research_plan['windows']}
    for case_id, case in cases.items():
        if (case['start'], case['end']) != (windows[case_id]['start'], windows[case_id]['end']):
            raise ValueError('Research evaluation dates differ')
        metrics = case['metrics']
        if set(metrics) != METRICS or any(not isinstance(value, (int, float)) or isinstance(value, bool) or not math.isfinite(value)
                                         for value in metrics.values()):
            raise ValueError('Research evaluation metrics are incomplete')
    primary = cases[IDENTITY+'-PRIMARY24_25']
    if len(native.get('evaluations', [])) != 1:
        raise ValueError('Native official primary reproduction is missing')
    reproduction = native['evaluations'][0]
    if reproduction['case_id'] != primary['case_id'] or set(reproduction['metrics']) != METRICS:
        raise ValueError('Native reproduction metrics are incomplete')
    if (reproduction['start'], reproduction['end']) != (primary['start'], primary['end']):
        raise ValueError('Native reproduction uses a different evaluation window')
    if any(not isinstance(value, (int, float)) or isinstance(value, bool) or not math.isfinite(value) or abs(value-primary['metrics'][key]) > 1e-5
           for key, value in reproduction['metrics'].items()):
        raise ValueError('Native metrics differ from the registered research comparison')
    nb = json.loads(notebook.read_text(encoding='utf-8'))
    if any(cell.get('outputs') or cell.get('execution_count') is not None for cell in nb['cells']):
        raise ValueError('Clear execution outputs before preparing an artifact')
    if check_only:
        print(json.dumps({'candidate': IDENTITY, 'status': 'ready', 'sha256': fingerprint}))
        return
    target = ROOT/f'submissions/{IDENTITY}-20261025-prepared'
    evidence = {key: {'path': path.relative_to(ROOT).as_posix(), 'sha256': sha(path)}
                for key, path in sources.items()}
    if target.exists():
        previous = json.loads((target/'manifest.json').read_text(encoding='utf-8'))
        if previous['notebook_sha256'] != fingerprint or previous['evidence'] != evidence or sha(target/f'{IDENTITY}.ipynb') != fingerprint:
            raise ValueError('Existing prepared artifact differs; allocate a new directory')
        print(json.dumps({'candidate': IDENTITY, 'status': 'ready', 'directory': str(target)}))
        return
    manifest = {
        'experiment': IDENTITY, 'prepared_at_utc': datetime.now(timezone.utc).isoformat(),
        'notebook': f'{IDENTITY}.ipynb', 'notebook_sha256': fingerprint,
        'source_sha256': nb['metadata']['gifp']['source_sha256'],
        'metric_scope': 'research_2024_2025', 'primary_metrics': primary['metrics'],
        'annual_metrics': {str(year): cases[f'{IDENTITY}-Y{year}']['metrics'] for year in [2024, 2025]},
        'native_verification': {'scope': scope, 'requests': native['completed'],
                                'process_peak_rss_mb': native['process_peak_rss_mb']},
        'feature_availability_audit': {'plan_id': audit['plan_id'], 'months': 60,
                                        'all_prefix_lists_match': True, 'equivalence': audit['equivalence']},
        'evidence': evidence,
    }
    target.mkdir(parents=True)
    (target/f'{IDENTITY}.ipynb').write_bytes(notebook.read_bytes())
    (target/'manifest.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2)+'\n', encoding='utf-8')
    readme = f'''# {IDENTITY} 提交文件

在比赛页面选择 `{IDENTITY}.ipynb` 上传。平台调用 `main(datasources, start_date, end_date)`，行情通过 `datasources["bar1m"]` 读取。

2024-01-01 至 2025-12-30 研究指标：IC {primary['metrics']['ic_mean']:.6f}、ICIR {primary['metrics']['ic_ir']:.6f}、夏普 {primary['metrics']['sharpe_ratio']:.6f}、换手 {primary['metrics']['turnover']:.6f}、最大回撤 {primary['metrics']['max_drawdown']:.6f}。综合分由正式提交评测生成。

原生五年调用输出 {scope['rows']:,} 行、{scope['sections']:,} 个截面，耗时 {scope['compute_seconds']/60:.2f} 分钟，峰值 RSS {native['process_peak_rss_mb']/1024:.2f} GiB。三组重叠请求、评分输入与原生调用对照已完成。参数、来源和年度结果见 `manifest.json`。

Notebook SHA-256：`{fingerprint}`。
'''
    (target/'README.md').write_text(readme, encoding='utf-8')
    print(json.dumps({'candidate': IDENTITY, 'status': 'ready', 'directory': str(target)}, ensure_ascii=False))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--check-only', action='store_true')
    prepare(parser.parse_args().check_only)
