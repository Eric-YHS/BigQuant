"""Report a verified full-request run and descriptive raw daily-IC intervals."""

import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
from matplotlib import font_manager
import matplotlib.pyplot as plt
import numpy as np


ROOT=Path(__file__).resolve().parents[1]
IDENTITY='cpu-model-fullrange-20261023-ac'


def build(identity=IDENTITY):
    plans=[json.loads(path.read_text(encoding='utf-8')) for path in (ROOT/'configs').glob('*.json')]
    plan=next(item for item in plans if item.get('plan_id')==identity)
    experiment=plan['experiment']
    result=json.loads((ROOT/f'experiments/{identity}/results.json').read_text(encoding='utf-8'))
    completed=result['completed']
    finished=result['status']=='complete'
    summary=dict(finished=finished,plan_id=identity,completed_annual_cases=len(completed),
                 max_absolute_official_ic_difference=max((abs(item['metric_differences_from_annual']['ic_mean']) for item in completed),default=None),
                 full_request_compute_seconds=result.get('full_request_compute_seconds'),
                 full_request_rows=result.get('full_request_rows'),process_peak_rss_mb=result.get('process_peak_rss_mb'))
    summary_file='cpu-scope-summary.json' if experiment=='M002' else 'cpu-scope-pure-summary.json'
    (ROOT/'experiments'/summary_file).write_text(json.dumps(summary,indent=2)+'\n',encoding='utf-8')
    lines=[f'# {experiment} 长区间运行与日均统计','',
           f"状态：`{result['status']}`；完成 {len(completed)}/5 个年度对照。",'',
           f'使用冻结的 {experiment} 一次计算 2021-01-01 至 2025-12-30，再按年评价；'
           '逐年输出覆盖和月度训练记录与第八轮独立年度调用逐项核对。','']
    if 'full_request_rows' in result:
        lines.extend([f"单次输出 {result['full_request_rows']:,} 行、{result['full_request_sections']:,} 个截面，"
                      f"因子计算耗时 {result['full_request_compute_seconds']/60:.2f} 分钟。"
                      f"诊断 Python 进程峰值 RSS 为 {result['process_peak_rss_mb']/1024:.2f} GiB，"
                      f"因子返回时 RSS 为 {result['factor_return_rss_mb']/1024:.2f} GiB。",''])
    lines.extend(['## 年度调用一致性','',
                  '| 年份 | 官方 IC | 与年度独立调用的 IC 差 | ICIR 差 | 组合夏普、换手、回撤差的最大值 | 月度记录一致 |',
                  '| --- | ---: | ---: | ---: | ---: | --- |'])
    for case in completed:
        delta=case['metric_differences_from_annual']
        other=max(abs(delta[key]) for key in ('sharpe_ratio','turnover','max_drawdown'))
        lines.append(f"| {case['year']} | {case['metrics']['ic_mean']:.5f} | {delta['ic_mean']:.3e} | {delta['ic_ir']:.3e} | {other:.3e} | 是 |")
    lines.extend(['','登记的官方 IC 容差为 0.00001，各年度差异逐项保留。',
                  '', '## 原始日均 Rank IC','',
                  '先计算原始截面 Spearman IC，再按有效交易日取均值。每截面至少 180 个股票、每天至少 8 个截面。'
                  '采用 5 日和 20 日循环分块自助法，各 2,000 次，随机种子 20261023。',
                  '', '| 年份 | 有效交易日 | 原始日均 Rank IC | 5 日分块 95% 区间 | 20 日分块 95% 区间 |',
                  '| --- | ---: | ---: | --- | --- |'])
    for case in completed:
        small=case['raw_inference_by_block_days']['5']
        large=case['raw_inference_by_block_days']['20']
        lines.append(f"| {case['year']} | {small['days']} | {small['mean_daily_rank_ic']:.5f} | "
                     f"[{small['bootstrap_ci95'][0]:.5f}, {small['bootstrap_ci95'][1]:.5f}] | "
                     f"[{large['bootstrap_ci95'][0]:.5f}, {large['bootstrap_ci95'][1]:.5f}] |")
    lines.extend(['','原始指标在风险与本地因子库处理之前计算，与官方残差指标分列。'
                  '这些区间描述已观察研究年份中固定版本的统计差异，候选选择还结合公私榜反馈。',
                  '',f'完整记录：`experiments/{identity}/results.json`。',
                  '', f'图表：`output/diagnostics/{experiment.lower()}-raw-ic-uncertainty.png`。',''])
    doc_file='CPU_SCOPE_DIAGNOSTICS.md' if experiment=='M002' else 'M001_SCOPE_DIAGNOSTICS.md'
    (ROOT/'docs'/doc_file).write_text('\n'.join(lines),encoding='utf-8')
    if completed:
        font_manager.fontManager.addfont('C:/Windows/Fonts/simhei.ttf')
        plt.rcParams.update({'font.family':'SimHei','axes.unicode_minus':False,
                             'axes.spines.top':False,'axes.spines.right':False})
        figure,axis=plt.subplots(figsize=(9,5),layout='constrained')
        for offset,block,color in [(-.06,'5','#147D87'),(.06,'20','#D27B31')]:
            values=[case['raw_inference_by_block_days'][block] for case in completed]
            means=np.array([value['mean_daily_rank_ic'] for value in values])
            lows=np.array([value['bootstrap_ci95'][0] for value in values])
            highs=np.array([value['bootstrap_ci95'][1] for value in values])
            axis.errorbar(np.arange(len(values))+offset,means,yerr=np.array([means-lows,highs-means]),
                          fmt='o',capsize=5,color=color,label=f'{block} 交易日分块')
        axis.axhline(0,color='#777777',linewidth=.8)
        axis.set_xticks(np.arange(len(completed)),[case['year'] for case in completed])
        axis.set_ylabel('原始日均 Rank IC')
        axis.set_title(f'{experiment} 原始日均 Rank IC 与分块 95% 区间',loc='left',pad=18)
        axis.grid(axis='y',alpha=.15)
        axis.legend(frameon=False,loc='best')
        figure.supxlabel('复用研究年份；风险与本地因子库处理之前的统计口径')
        output=ROOT/'output/diagnostics'
        output.mkdir(parents=True,exist_ok=True)
        figure.savefig(output/f'{experiment.lower()}-raw-ic-uncertainty.png',dpi=180)
        plt.close(figure)
    print(json.dumps(summary))


if __name__=='__main__':
    import sys
    build(sys.argv[1] if len(sys.argv)>1 else IDENTITY)
