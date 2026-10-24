"""Summarize the fixed comparisons used to prepare one next-day submission."""

import json
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from gifp_factor.submission_checks import compare_five


def build():
    root=Path(__file__).resolve().parents[1]
    policy=json.loads((root/'configs/first_submission_20261025_policy.json').read_text(encoding='utf-8'))
    names=list(policy.get('development_plans',['residual-preflight-20261024-as','residual-balanced-preflight-20261024-au']))
    names.extend([policy['baseline_primary_plan']] if policy.get('baseline_primary_plan') else [])
    names.extend(policy.get('candidate_primary_plans',[]))
    names.extend(policy.get('annual_validation_plans',[]))
    lines=['# 明日首份提交的对照结果','',
           '提交日期：2026-10-25。研究区间均为已经观察过的复用区间，模型参数仅使用对应截止前已成熟的信息。','']
    results=[]
    for name in names:
        path=root/'experiments'/name/'results.json'
        result=json.loads(path.read_text(encoding='utf-8')) if path.exists() else dict(plan_id=name,status='registered',completed=[])
        results.append(result)
        lines.extend(['## '+name,'',f"状态：`{result['status']}`；完成 {len(result['completed'])} 组。",'',
                      '| 案例 | IC | ICIR | 夏普 | 换手 | 最大回撤 | 输出行数 |',
                      '| --- | ---: | ---: | ---: | ---: | ---: | ---: |'])
        for case in result['completed']:
            value=case['metrics']
            lines.append(f"| {case['case_id']} | {value['ic_mean']:.5f} | {value['ic_ir']:.5f} | {value['sharpe_ratio']:.5f} | "
                         f"{value['turnover']:.5f} | {value['max_drawdown']:.5f} | {case['rows']:,} |")
        lines.extend(['',f"来源：`experiments/{name}/results.json`。",''])
    primary=[case for result in results for case in result['completed'] if case['role']=='paired_primary_reused_research_period']
    reference=next((case for case in primary if case['experiment']==policy['baseline_experiment']),None)
    comparisons=[compare_five(reference,case) for case in primary if case['experiment']!=policy['baseline_experiment']] if reference else []
    baseline_annual_path=root/'experiments/slot-year-annual-20261024-an/results.json'
    old_annual=json.loads(baseline_annual_path.read_text(encoding='utf-8'))['completed']
    annual_comparisons=[]
    for result in results:
        if result['plan_id'] not in policy.get('annual_validation_plans',[]):
            continue
        for case in result['completed']:
            old=next(item for item in old_annual if item['start']==case['start'] and item['end']==case['end'])
            annual_comparisons.append(compare_five(old,case))
    if comparisons:
        lines.extend(['## 主区间五项门槛','',
                      '| 候选 | IC 提高 | ICIR 提高 | 夏普提高 | 换手降低 | 回撤降低 | 五项共同改善 |',
                      '| --- | --- | --- | --- | --- | --- | --- |'])
        for item in comparisons:
            flags=['是' if item['metrics'][name]['improved'] else '否' for name in
                   ('ic_mean','ic_ir','sharpe_ratio','turnover','max_drawdown')]
            lines.append('| '+item['candidate']+' | '+' | '.join(flags)+' | '+('是' if item['all_five_improved'] else '否')+' |')
        lines.append('')
    if annual_comparisons:
        lines.extend(['## 逐年与 M008 对照','',
                      '| 候选 | 年份 | IC 提高 | ICIR 提高 | 夏普提高 | 换手降低 | 回撤降低 |',
                      '| --- | --- | --- | --- | --- | --- | --- |'])
        for item in sorted(annual_comparisons,key=lambda value:value['start']):
            flags=['是' if item['metrics'][name]['improved'] else '否' for name in
                   ('ic_mean','ic_ir','sharpe_ratio','turnover','max_drawdown')]
            lines.append('| '+item['candidate']+' | '+item['start'][:4]+' | '+' | '.join(flags)+' |')
        lines.extend(['','逐年基准来源：`experiments/slot-year-annual-20261024-an/results.json`。',''])
    lines.extend(['## 首份安排','',
                  f"候选：`{policy['first_candidate']}`。" if policy['first_candidate'] else '候选继续根据固定对照选择。',
                  '', '首份正式反馈归档后，再决定后续四次的优化方向。', '',
                  '方法与时间口径见 [第十一轮研究](ELEVENTH_ROUND.md)。',''])
    (root/'docs/ROUND11_RESULTS.md').write_text('\n'.join(lines),encoding='utf-8')
    summary=dict(submission_date=policy['submission_date'],scope=policy['scope'],
                 selected_candidate=policy['first_candidate'],
                 primary_comparisons=comparisons,
                 annual_comparisons=annual_comparisons,
                 completed_official_cases=sum(len(result['completed']) for result in results),
                 plans=[dict(plan_id=item['plan_id'],status=item['status'],completed=len(item['completed'])) for item in results])
    (root/'experiments/first-submission-20261025-summary.json').write_text(json.dumps(summary,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(summary))


if __name__=='__main__':
    build()
