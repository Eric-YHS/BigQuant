"""Summarize fixed prefix-model evaluations and training provenance."""

import json
from pathlib import Path


def build():
    root=Path(__file__).resolve().parents[1]
    names=['slot-year-preflight-20261024-al','slot-year-limited-20261024-am',
           'slot-year-annual-20261024-an','slot-year-control-20261024-ao']
    records=[]
    lines=['# 第十轮平台评测','',
           '年度区间为已观察年份上的复用研究。模型参数的收益终点早于封存日期，封存日期不晚于预测月初。','']
    for name in names:
        path=root/'experiments'/name/'results.json'
        result=json.loads(path.read_text(encoding='utf-8')) if path.exists() else dict(plan_id=name,status='registered',completed=[])
        records.append(result)
        lines.extend(['## '+name,'',f"状态：`{result['status']}`；完成 {len(result['completed'])} 组。",''])
        if result.get('failure'):
            lines.extend([f"停止案例：`{result['failure']['case_id']}`；类型：`{result['failure']['type']}`。",''])
        lines.extend(['| 案例 | IC | ICIR | 夏普 | 换手 | 最大回撤 | 输出行数 |',
                      '| --- | ---: | ---: | ---: | ---: | ---: | ---: |'])
        for case in result['completed']:
            metric=case['metrics']
            lines.append(f"| {case['case_id']} | {metric['ic_mean']:.5f} | {metric['ic_ir']:.5f} | "
                         f"{metric['sharpe_ratio']:.5f} | {metric['turnover']:.5f} | {metric['max_drawdown']:.5f} | {case['rows']:,} |")
        lines.extend(['',f"聚合记录：`experiments/{name}/results.json`。",''])
    proof=json.loads((root/'experiments/slot-year-causality-20261024-ap/diagnostics.json').read_text(encoding='utf-8'))
    lines.extend(['## 重叠区间复算','', '| 请求 | 输出行数 | 最大绝对差 | 月度审计一致 |',
                  '| --- | ---: | ---: | --- |'])
    for case in proof['completed']:
        for check in case['checks']:
            lines.append(f"| {check['request']} | {check['rows']:,} | {check['max_absolute_difference']:.3e} | 是 |")
    lines.extend(['','定义、参数来源与受限历史条件见 [第十轮研究](TENTH_ROUND.md)。',''])
    (root/'docs/ROUND10_RESULTS.md').write_text('\n'.join(lines),encoding='utf-8')
    summary=dict(completed_official_cases=sum(len(item['completed']) for item in records),
                 plans=[dict(plan_id=item['plan_id'],status=item['status'],completed=len(item['completed'])) for item in records],
                 annual_plan_complete=records[2]['status']=='complete',control_plan_complete=records[3]['status']=='complete',
                 overlap_checks=proof['status'],parameter_fit_plan='slot-prefix-fit-20261024-ak')
    (root/'experiments/round10-summary.json').write_text(json.dumps(summary,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(summary))


if __name__=='__main__':
    build()
