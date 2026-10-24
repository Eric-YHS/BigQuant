"""Compare annual official metrics and audited monthly training aggregates."""

import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
from matplotlib import font_manager
import matplotlib.pyplot as plt
import numpy as np

from import_validation_state import check_cpu_months


ROOT=Path(__file__).resolve().parents[1]


def load(plan_id):
    path=ROOT/f'experiments/{plan_id}/results.json'
    return json.loads(path.read_text(encoding='utf-8')) if path.exists() else {'status':'pending','completed':[]}


def verify(case):
    path=ROOT/f"notebooks/candidates/{case['experiment']}/factor.ipynb"
    if hashlib.sha256(path.read_bytes()).hexdigest()!=case['notebook_sha256']:
        raise ValueError('The annual comparison artifact changed')
    check_cpu_months(case)


def build():
    baseline=load('pressure45safe-20261023-d')
    reference=load('baseline-annual-reference-20261023-ab')
    studies={'M001':load('cpu-model-pure-20261023-y'), 'M002':load('cpu-model-blend-20261023-z')}
    cases={'B004':{},'M001':{},'M002':{}}
    for year,identity in [(2021,'B004-Y2021'),(2022,'B004-Y2022'),(2023,'B004-Y2023'),(2025,'B004-HOLDOUT25')]:
        item=next(case for case in baseline['completed'] if case['case_id']==identity)
        cases['B004'][year]=item
    for item in reference['completed']:
        cases['B004'][2024]=item
    for name,result in studies.items():
        for item in result['completed']:
            cases[name][int(item['start'][:4])]=item
    for annual in cases.values():
        for case in annual.values():
            verify(case)
    finished=reference['status']=='complete' and all(item['status']=='complete' for item in studies.values())
    summaries=[]
    for name,result in studies.items():
        for case in result['completed']:
            months=case['cpu_model_audit']
            fitted=[month for month in months if month['trained']]
            summaries.append(dict(experiment=name,year=int(case['start'][:4]),
                trained_months=len(fitted),warmup_months=[month['cutoff'][:7] for month in months if not month['trained']],
                min_training_rows=min((month['training_rows'] for month in fitted),default=0),
                max_training_rows=max((month['training_rows'] for month in fitted),default=0),
                min_training_days=min((month['training_days'] for month in fitted),default=0),
                max_training_days=max((month['training_days'] for month in fitted),default=0)))
    result=dict(finished=finished,model_cases_completed=sum(len(item['completed']) for item in studies.values()),
                model_cases_planned=10,annual={name:{str(year):case for year,case in values.items()} for name,values in cases.items()},
                monthly_audit_summary=summaries)
    (ROOT/'experiments/cpu-annual-comparison.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')

    font_manager.fontManager.addfont('C:/Windows/Fonts/simhei.ttf')
    plt.rcParams.update({'font.family':'SimHei','axes.unicode_minus':False,'axes.spines.top':False,'axes.spines.right':False})
    figure,axes=plt.subplots(2,2,figsize=(12,8),layout='constrained')
    years=list(range(2021,2026))
    x=np.arange(5)
    for axis,(metric,label) in zip(axes.ravel(),[('ic_mean','IC 均值'),('sharpe_ratio','多空夏普'),('turnover','换手率'),('max_drawdown','最大回撤')]):
        for offset,(name,color) in zip([-.25,0,.25],[('B004','#172D4A'),('M001','#147D87'),('M002','#D27B31')]):
            values=[cases[name].get(year,{}).get('metrics',{}).get(metric,np.nan) for year in years]
            axis.bar(x+offset,values,width=.23,color=color,label=name)
        axis.set_xticks(x,years)
        axis.set_title(label,loc='left',pad=12)
        axis.grid(axis='y',alpha=.15)
        axis.set_axisbelow(True)
        axis.axhline(0,color='#AAAAAA',linewidth=.7)
    handles,labels=axes[0,0].get_legend_handles_labels()
    figure.legend(handles,labels,frameon=False,loc='outside right center')
    figure.suptitle('年度官方指标：三档反向压力与月度 CPU 因子',fontsize=17)
    figure.supxlabel('2021-2025 年复用研究比较；空缺表示该年度尚未完成' if not finished else
                     '2021-2025 年复用研究比较；采用官方风险与本地因子库处理后的指标',fontsize=11)
    output=ROOT/'output/diagnostics'
    output.mkdir(parents=True,exist_ok=True)
    figure.savefig(output/'cpu-annual-comparison.png',dpi=180)
    plt.close(figure)

    lines=['# CPU 因子年度比较','',
           f"M001 完成 {len(cases['M001'])}/5 年，M002 完成 {len(cases['M002'])}/5 年；B004 全年基准完成 {len(cases['B004'])}/5 年。",'',
           '2021-2025 年均为已观察数据上的复用研究比较。B004 的 2024 年全年基准单独计算；其余年度与原固定计划对应。',
           '', '| 年份 | 因子 | IC | IC IR | 夏普 | 换手 | 最大回撤 |',
           '| --- | --- | ---: | ---: | ---: | ---: | ---: |']
    for year in years:
        for name in cases:
            case=cases[name].get(year)
            values=[f"{case['metrics'][key]:.5f}" for key in ('ic_mean','ic_ir','sharpe_ratio','turnover','max_drawdown')] if case else ['待完成']*5
            lines.append('| '+' | '.join([str(year),name,*values])+' |')
    lines.extend(['','## 月度训练证据','',
                  '| 年份 | 模型 | 训练月数 | 历史不足月份 | 训练行数范围 | 起点交易日范围 |',
                  '| --- | --- | ---: | --- | ---: | ---: |'])
    for item in summaries:
        lines.append(f"| {item['year']} | {item['experiment']} | {item['trained_months']} | "+
                     (', '.join(item['warmup_months']) or '无')+
                     f" | {item['min_training_rows']:,}-{item['max_training_rows']:,} | {item['min_training_days']}-{item['max_training_days']} |")
    lines.extend(['','每个已拟合月均通过月初、成熟端点、预测行数和最低训练样本检查。实际因子入口、独立复现和逐月记录分别保留。',
                  '', '图表：`output/diagnostics/cpu-annual-comparison.png`。',
                  '', '完整记录：`experiments/cpu-annual-comparison.json`；定义与权重见 [第八轮研究](EIGHTH_ROUND.md)。',''])
    (ROOT/'docs/CPU_COMPARISON.md').write_text('\n'.join(lines),encoding='utf-8')
    print(json.dumps(dict(finished=finished,annual_model_cases=result['model_cases_completed'])))


if __name__=='__main__':
    build()
