"""Summarize the fixed price-response plans after verifying evaluated artifacts."""

import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def build():
    plans = [json.loads((ROOT / f'experiments/{name}/results.json').read_text(encoding='utf-8'))
             for name in ['impact-reversal-20261023-m', 'stationary-pressure-20261023-n']]
    lines = ['# 第四轮评测记录', '', '定义与登记过程见 [第四轮研究](FOURTH_ROUND.md)。全部年份按复用研究比较记录。', '']
    for plan in plans:
        lines.extend([f"## {plan['plan_id']}", '', f"状态：`{plan['status']}`。", '',
                      '| 案例 | IC | IC IR | 夏普 | 换手 | 最大回撤 |',
                      '| --- | ---: | ---: | ---: | ---: | ---: |'])
        for case in plan['completed']:
            notebook = ROOT / f"notebooks/candidates/{case['experiment']}/factor.ipynb"
            if hashlib.sha256(notebook.read_bytes()).hexdigest() != case['notebook_sha256']:
                raise ValueError('Evaluated Notebook changed')
            metrics = case['metrics']
            values = [f'{metrics[key]:.5f}' for key in ['ic_mean', 'ic_ir', 'sharpe_ratio', 'turnover', 'max_drawdown']]
            lines.append('| ' + ' | '.join([case['case_id'], *values]) + ' |')
        lines.extend(['', f"完整记录：[results.json](../experiments/{plan['plan_id']}/results.json)。", ''])
    summary = dict(finished=all(plan['status'] == 'complete' and len(plan['completed']) == 5 for plan in plans), plans=plans)
    (ROOT / 'experiments/round4-summary.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    (ROOT / 'docs/FOURTH_ROUND_RESULTS.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    print(json.dumps(dict(finished=summary['finished'], completed_cases=sum(len(plan['completed']) for plan in plans))))


if __name__ == '__main__':
    build()
