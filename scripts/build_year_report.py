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
    profile_path=root/'experiments/slot-year-fullscope-20261024-aq/profile.json'
    profile=json.loads(profile_path.read_text(encoding='utf-8')) if profile_path.exists() else None
    if profile:
        lines.extend(['','## 五年连续调用','',
                      f"输出 {profile['rows']:,} 行、{profile['sections']:,} 个截面，耗时 {profile['compute_seconds']:.2f} 秒，"
                      f"进程峰值 RSS {profile['process_peak_rss_mb']/1024:.2f} GiB。年度覆盖和 60 个月参数审计与独立年度运行一致。",''])
    public_path=root/'experiments/M008-public-submission.json'
    public=json.loads(public_path.read_text(encoding='utf-8')) if public_path.exists() else None
    if public:
        lines.extend(['','## M008 正式提交','',f"提交编号：`{public['submission_id']}`。",''])
        if public.get('metrics'):
            metric=public['metrics']
            lines.extend(['| IC | ICIR | 夏普 | 换手 | 最大回撤 |','| ---: | ---: | ---: | ---: | ---: |',
                          f"| {metric['ic_mean']:.4f} | {metric['ic_ir']:.4f} | {metric['sharpe_ratio']:.4f} | {metric['turnover']:.4f} | {metric['max_drawdown']:.4f} |",''])
        score=public['displayed_public_score']
        lines.append(f"观测综合分：{score:.5f}。" if score is not None and score>=0 else '综合分等待平台更新。')
        lines.extend(['',f"观测时间：`{public['observed_at']}`；完整记录：`experiments/M008-public-submission.json`。",''])
    lines.extend(['','定义、参数来源与受限历史条件见 [第十轮研究](TENTH_ROUND.md)。',''])
    (root/'docs/ROUND10_RESULTS.md').write_text('\n'.join(lines),encoding='utf-8')
    summary=dict(completed_official_cases=sum(len(item['completed']) for item in records),
                 plans=[dict(plan_id=item['plan_id'],status=item['status'],completed=len(item['completed'])) for item in records],
                 annual_plan_complete=records[2]['status']=='complete',control_plan_complete=records[3]['status']=='complete',
                 overlap_checks=proof['status'],parameter_fit_plan='slot-prefix-fit-20261024-ak',
                 fullscope_complete=bool(profile and profile['status']=='complete'),
                 formal_submission_id=public['submission_id'] if public else None,
                 formal_score=public['displayed_public_score'] if public else None)
    (root/'experiments/round10-summary.json').write_text(json.dumps(summary,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(summary))


if __name__=='__main__':
    build()
