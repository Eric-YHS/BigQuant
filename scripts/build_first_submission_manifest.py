"""Prepare the single next-day submission after the five-metric gate and checks."""

from datetime import datetime
import hashlib
import json
from pathlib import Path
import shutil
import sys
from zoneinfo import ZoneInfo

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from gifp_factor.submission_checks import compare_five


def build():
    root=Path(__file__).resolve().parents[1]
    def read(relative):
        return json.loads((root/relative).read_text(encoding='utf-8'))
    policy=read('configs/first_submission_20261025_policy.json')
    name=policy['first_candidate']
    if not name or not policy['all_five_required']:
        raise ValueError('Select a candidate under the five-metric requirement')
    baseline=read(f"experiments/{policy['baseline_primary_plan']}/results.json")
    if baseline['status']!='complete' or len(baseline['completed'])!=1:
        raise ValueError('Finish the matched baseline evaluation')
    reference=baseline['completed'][0]
    if reference['experiment']!=policy['baseline_experiment'] or reference['notebook_sha256']!=policy['baseline_notebook_sha256']:
        raise ValueError('Primary baseline differs from the recorded frozen version')
    cases=[]
    for plan in policy['candidate_primary_plans']:
        result=read(f'experiments/{plan}/results.json')
        if result['status']!='complete':
            raise ValueError('Finish the registered primary comparisons')
        cases.extend(item for item in result['completed'] if item['experiment']==name)
    if len(cases)!=1:
        raise ValueError('Expected one selected primary comparison')
    comparison=compare_five(reference,cases[0])
    if not comparison['all_five_improved']:
        raise ValueError('The candidate has not improved all five primary-period metrics')
    folder=root/policy['frozen_directory']
    frozen=read(policy['frozen_directory']+'/manifest.json')
    digest=hashlib.sha256((folder/'factor.ipynb').read_bytes()).hexdigest()
    if frozen['experiment_id']!=name or frozen['notebook_sha256']!=digest or cases[0]['notebook_sha256']!=digest:
        raise ValueError('The selected frozen Notebook differs from the evaluated code')
    annual=read(f"experiments/{policy['selected_annual_plan']}/results.json")
    if annual['status']!='complete' or len(annual['completed'])!=5 or {int(item['start'][:4]) for item in annual['completed']}!=set(range(2021,2026)):
        raise ValueError('Finish all five annual checks')
    if any(item['experiment']!=name or item['notebook_sha256']!=digest for item in annual['completed']):
        raise ValueError('Annual evidence refers to different code')
    causal=read(f"experiments/{policy['selected_causality_plan']}/diagnostics.json")
    scope=read(f"experiments/{policy['selected_scope_plan']}/profile.json")
    if causal['status']!='complete' or scope['status']!='complete' or not scope['annual_coverage_equal'] or not scope['monthly_audit_equal']:
        raise ValueError('Finish overlap and full-request checks')
    if scope['notebook_sha256']!=digest or len(causal['completed'])!=1 or causal['completed'][0]['notebook_sha256']!=digest:
        raise ValueError('Runtime evidence refers to different code')
    workspace=read(policy['workspace_check'])
    if workspace['script_sha256']!=hashlib.sha256((root/'scripts/platform_submission_batch_check.py').read_bytes()).hexdigest():
        raise ValueError('Workspace verification source differs')
    if not workspace['all_equal'] or len(workspace['files'])!=1:
        raise ValueError('Verify the single cloud submission copy')
    copy=workspace['files'][0]
    if copy['experiment']!=name or copy['sha256']!=digest or not copy['metadata_match'] or not copy['expected_match']:
        raise ValueError('The cloud copy differs from the selected frozen file')
    ready=root/'submissions/first-20261025'
    ready.mkdir(exist_ok=True)
    ready_file=ready/copy['filename']
    if ready_file.exists() and hashlib.sha256(ready_file.read_bytes()).hexdigest()!=digest:
        raise ValueError('An earlier delivery copy differs')
    shutil.copyfile(folder/'factor.ipynb',ready_file)
    (ready/'README.md').write_text(
        f'# 2026-10-25 首份提交\n\n在比赛页上传 `{name}.ipynb`。\n\n'
        '五项对照、完整运行检查和提交后的记录步骤见 [首份说明](../../docs/FIRST_SUBMISSION_20261025.md)。\n',encoding='utf-8')
    result=dict(submission_date=policy['submission_date'],prepared_at=datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(),
                experiment=name,notebook=ready_file.relative_to(root).as_posix(),
                frozen_notebook=policy['frozen_directory']+'/factor.ipynb',notebook_sha256=digest,
                cloud_notebook='first_submission_20261025/'+copy['filename'],
                status='prepared_awaiting_official_submission',official_submission_id=None,
                primary_comparison=comparison,comparison_role='previously_observed_research_period',
                annual_plan=policy['selected_annual_plan'],causality_plan=policy['selected_causality_plan'],
                full_scope_plan=policy['selected_scope_plan'],workspace_check=policy['workspace_check'],
                later_four_opportunities=policy['later_four_opportunities'])
    (root/'submissions/first-20261025.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
    lines=[f'# 2026-10-25 首份提交：{name}','',
           f"提交文件：[{name}.ipynb](../{result['notebook']})。比赛空间副本为 `{result['cloud_notebook']}`。",'',
           '在比赛页选择这一份 Notebook 上传。平台直接调用 `main(datasources, start_date, end_date)`。',
           '文件携带完整计算代码、参数与依赖导入，行情通过 `datasources["bar1m"]` 读取。','',
           '## 与 M008 的五项对照','',
           '区间：2024-01-01 至 2025-12-30。使用比赛空间官方 `gifp_eval.v1`，两组均通过覆盖率检查。'
           '这是复用研究区间，正式公榜指标在提交后登记。','',
           '| 指标 | M008 | '+name+' | 变化 |','| --- | ---: | ---: | ---: |']
    for metric,label in [('ic_mean','IC'),('ic_ir','ICIR'),('sharpe_ratio','夏普'),
                         ('turnover','换手'),('max_drawdown','最大回撤')]:
        item=comparison['metrics'][metric]
        percent=100*item['change']/abs(item['baseline'])
        lines.append(f"| {label} | {item['baseline']:.5f} | {item['candidate']:.5f} | {percent:+.2f}% |")
    checks=causal['completed'][0]['checks']
    maximum=max(item['max_absolute_difference'] for item in checks)
    lines.extend(['','## 完整运行','',
        f"五年单次调用输出 {scope['rows']:,} 行、{scope['sections']:,} 个截面，与五个年度调用的覆盖和月度参数记录一致。"
        f"耗时 {scope['compute_seconds']/60:.2f} 分钟，进程峰值 RSS 为 {scope['process_peak_rss_mb']/1024:.2f} GiB。",'',
        f"前缀和日内后缀重叠请求的最大因子差异为 {maximum:g}。云端副本摘要与冻结文件一致。",'',
        f"Notebook SHA-256：`{digest}`。",'',
        '逐年指标、开发区间的取舍和全部主区间对照见 [固定评测结果](ROUND11_RESULTS.md)。'
        '金融逻辑与时间边界见 [第十一轮研究](ELEVENTH_ROUND.md)。','',
        '## 提交后的记录','',
        '保存官方提交编号、五项指标、综合分和排行榜观测时间，再据此安排后续四次机会。',
        '当前状态为准备完成，正式提交编号待登记。',''])
    (root/'docs/FIRST_SUBMISSION_20261025.md').write_text('\n'.join(lines),encoding='utf-8')
    (folder/'README.md').write_text(
        f'# {name} 提交版本\n\n在比赛页选择 `factor.ipynb`。文件与五个年度、两年主区间、重叠请求及五年单次调用使用的代码一致。\n\n'
        '平台调用 `main(datasources, start_date, end_date)`，Notebook 携带完整代码、依赖导入和封存参数。'
        '行情通过 `datasources["bar1m"]` 读取，股票池按历史时点对齐。\n\n'
        '指标与提交安排见 [首份说明](../../docs/FIRST_SUBMISSION_20261025.md)。'
        '版本摘要、依赖与年度记录见 `manifest.json`、`environment.json` 和 `evaluation.json`。\n',encoding='utf-8')
    print(json.dumps(dict(experiment=name,all_five_improved=True,notebook_sha256=digest,status=result['status'])))


if __name__=='__main__':
    build()
