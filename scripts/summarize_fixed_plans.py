"""Build an aggregate comparison document from registered immutable plan results."""

import argparse
import hashlib
import json
from pathlib import Path
import re


def summarize(name, title, plan_ids):
    root = Path(__file__).resolve().parents[1]
    if not re.fullmatch(r'[a-z0-9-]+', name):
        raise ValueError('Invalid summary identifier')
    plans = []
    lines = [f'# {title}', '', '固定定义和研究角色随计划登记，以下保留全部已完成案例与覆盖失败。', '']
    for plan_id in plan_ids:
        if not re.fullmatch(r'[a-z0-9-]+', plan_id):
            raise ValueError('Invalid plan identifier')
        result = json.loads((root / f'experiments/{plan_id}/results.json').read_text(encoding='utf-8'))
        if result['plan_id'] != plan_id:
            raise ValueError('Result identifier mismatch')
        plans.append(result)
        lines.extend([f'## {plan_id}', '', f"状态：`{result['status']}`；完成 {len(result['completed'])} 组。", '',
                      '| 案例 | IC | IC IR | 夏普 | 换手 | 最大回撤 |', '| --- | ---: | ---: | ---: | ---: | ---: |'])
        for case in result['completed']:
            path = root / f"notebooks/candidates/{case['experiment']}/factor.ipynb"
            if hashlib.sha256(path.read_bytes()).hexdigest() != case['notebook_sha256']:
                raise ValueError('Evaluated Notebook mismatch')
            values = [f"{case['metrics'][key]:.5f}" for key in ('ic_mean', 'ic_ir', 'sharpe_ratio', 'turnover', 'max_drawdown')]
            lines.append('| ' + ' | '.join([case['case_id'], *values]) + ' |')
        lines.append('')
        if result.get('failure'):
            failure = result['failure']
            lines.extend([f"失败案例：`{failure['case_id']}`。", '', '```text',
                          failure.get('coverage_excerpt', failure['message']), '```', ''])
        lines.extend([f'完整记录：[results.json](../experiments/{plan_id}/results.json)。', ''])
    summary = dict(finished=all(plan['status'] in ('complete', 'failed') for plan in plans), plans=plans)
    (root / f'experiments/{name}-summary.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    (root / f'docs/{name.upper().replace("-", "_")}_RESULTS.md').write_text('\n'.join(lines), encoding='utf-8')
    print(json.dumps(dict(finished=summary['finished'], completed_cases=sum(len(plan['completed']) for plan in plans))))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--name', required=True)
    parser.add_argument('--title', required=True)
    parser.add_argument('plans', nargs='+')
    args = parser.parse_args()
    summarize(args.name, args.title, args.plans)
