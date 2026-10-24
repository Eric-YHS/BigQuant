"""Summarize fixed third-round plans and preserve their completed/failure states."""

import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
PLANS = ['rank-blend-20261023-i', 'window-b005-20261023-j',
         'window-f009-20261023-k', 'window-f010-20261023-l']


def build():
    summary = {'research_role': 'reused_research_comparison', 'plans': []}
    lines = ['# 第三轮评测记录', '',
             '固定定义和选择过程见 [第三轮研究](THIRD_ROUND.md)。各年度按复用研究比较记录；'
             '原始行情、因子与标签保留在平台，以下为官方聚合指标。', '']
    for plan in PLANS:
        path = ROOT / 'experiments' / plan / 'results.json'
        if not path.exists():
            lines.extend([f'## {plan}', '', '等待结果。', ''])
            continue
        result = json.loads(path.read_text(encoding='utf-8'))
        for case in result['completed']:
            notebook = ROOT / f"notebooks/candidates/{case['experiment']}/factor.ipynb"
            if hashlib.sha256(notebook.read_bytes()).hexdigest() != case['notebook_sha256']:
                raise ValueError(f"Notebook mismatch: {case['case_id']}")
        summary['plans'].append(result)
        lines.extend([f'## {plan}', '', f"状态：`{result['status']}`；完成 {len(result['completed'])} 组。", '',
                      '| 案例 | IC | IC IR | 夏普 | 换手 | 最大回撤 |',
                      '| --- | ---: | ---: | ---: | ---: | ---: |'])
        for case in result['completed']:
            metric = case['metrics']
            values = [f"{metric[key]:.5f}" for key in
                      ('ic_mean', 'ic_ir', 'sharpe_ratio', 'turnover', 'max_drawdown')]
            lines.append('| ' + ' | '.join([case['case_id'], *values]) + ' |')
        lines.append('')
        if result.get('failure'):
            failure = result['failure']
            lines.extend([f"失败案例：`{failure['case_id']}`，`{failure['type']}`。", '',
                          '```text', failure.get('coverage_excerpt', failure['message']), '```', ''])
        lines.extend([f"完整记录：[results.json](../experiments/{plan}/results.json)。", ''])
    summary['finished'] = len(summary['plans']) == len(PLANS) and all(
        plan['status'] in ('complete', 'failed') for plan in summary['plans'])
    (ROOT / 'experiments/round3-summary.json').write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    (ROOT / 'docs/THIRD_ROUND_RESULTS.md').write_text('\n'.join(lines), encoding='utf-8')
    print(json.dumps({'finished': summary['finished'],
                      'completed_cases': sum(len(p['completed']) for p in summary['plans'])}))


if __name__ == '__main__':
    build()
