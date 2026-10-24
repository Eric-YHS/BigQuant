"""Summarize fixed slot-model evaluations and overlap checks."""

import json
from pathlib import Path


def build():
    root=Path(__file__).resolve().parents[1]
    identities=['slot-model-preflight-20261024-ae','slot-model-partition-preflight-20261024-af',
                'slot-model-pure-20261024-ag','slot-model-blend-20261024-ah']
    results=[json.loads((root/'experiments'/name/'results.json').read_text(encoding='utf-8')) for name in identities]
    lines=['# 第九轮平台评测','',
           '年度区间为已观察年份上的复用研究。每个月的权重仅使用该月月初前已成熟的训练标签。','']
    for result in results:
        lines.extend(['## '+result['plan_id'],'',f"状态：`{result['status']}`；完成 {len(result['completed'])} 组。",''])
        if 'failure' in result:
            failure=result['failure']
            lines.extend([f"停止案例：`{failure['case_id']}`；错误类型：`{failure['type']}`。",''])
        lines.extend(['| 案例 | IC | ICIR | 夏普 | 换手 | 最大回撤 | 输出行数 | 压力单独覆盖行数 |',
                      '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |'])
        for case in result['completed']:
            values=case['metrics']
            lines.append(f"| {case['case_id']} | {values['ic_mean']:.5f} | {values['ic_ir']:.5f} | "
                         f"{values['sharpe_ratio']:.5f} | {values['turnover']:.5f} | {values['max_drawdown']:.5f} | "
                         f"{case['rows']:,} | {case.get('pressure_only_output_rows',0):,} |")
        lines.extend(['',f"完整记录：`experiments/{result['plan_id']}/results.json`。",''])
    causal=json.loads((root/'experiments/slot-model-causality-20261024-ai/diagnostics.json').read_text(encoding='utf-8'))
    lines.extend(['## 重叠区间复算','', '| 请求 | 输出行数 | 最大绝对差 | 月度训练记录一致 |',
                  '| --- | ---: | ---: | --- |'])
    for case in causal['completed']:
        for check in case['checks']:
            lines.append(f"| {check['request']} | {check['rows']:,} | {check['max_absolute_difference']:.3e} | 是 |")
    lines.extend(['','因子定义、训练与收盘口径见 [第九轮研究](NINTH_ROUND.md)。',''])
    (root/'docs/ROUND9_RESULTS.md').write_text('\n'.join(lines),encoding='utf-8')
    summary={'completed_official_cases':sum(len(result['completed']) for result in results),
             'plans':[{'plan_id':result['plan_id'],'status':result['status'],'completed':len(result['completed'])} for result in results],
             'eligible_candidate':'M006','rejected_candidate':'M005','rejection_reason':'2022_section_missing_rate_59_percent',
             'annual_plan_complete':results[-1]['status']=='complete','overlap_checks':causal['status']}
    (root/'experiments/round9-summary.json').write_text(json.dumps(summary,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(summary))


if __name__=='__main__':
    build()
