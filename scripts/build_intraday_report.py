"""Render verified clock-time aggregate diagnostics and their uncertainty table."""

import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
from matplotlib import font_manager
import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parents[1]


def build():
    result = json.loads((ROOT / 'experiments/intraday-rank-ic-20261023-o/results.json').read_text(encoding='utf-8'))
    if result['status'] != 'complete' or len(result['years']) != 5:
        raise ValueError('Complete five annual clock-time diagnostics first')
    years = result['years']
    slots = [cell['time'] for cell in years[0]['time_of_day']]
    values = np.array([[next(cell for cell in year['time_of_day'] if cell['time'] == slot)['inference']['mean_daily_rank_ic']
                        for year in years] for slot in slots])
    font_manager.fontManager.addfont('C:/Windows/Fonts/simhei.ttf')
    plt.rcParams.update({'font.family': 'SimHei', 'axes.unicode_minus': False})
    figure, axis = plt.subplots(figsize=(8, 8), layout='constrained')
    limit = float(np.max(np.abs(values)))
    plotted = axis.imshow(values, cmap='RdBu_r', vmin=-limit, vmax=limit, aspect='auto')
    axis.set_xticks(range(5), [year['year'] for year in years])
    axis.set_yticks(range(16), slots)
    axis.set_xlabel('年份')
    axis.set_ylabel('因子计算时点')
    axis.set_title('B004 原始 Rank IC：年度与日内时点', loc='left', pad=18)
    for i in range(16):
        for j in range(5):
            axis.text(j, i, f'{values[i,j]:.3f}', ha='center', va='center', fontsize=9,
                      color='white' if abs(values[i,j]) > limit * .65 else '#172D4A')
    figure.colorbar(plotted, ax=axis, label='有效交易日均值', fraction=.05, pad=.04)
    output = ROOT / 'output/diagnostics'
    output.mkdir(exist_ok=True, parents=True)
    figure.savefig(output / 'b004-intraday-rank-ic.png', dpi=180)
    plt.close(figure)
    lines = ['# B004 日内时点诊断', '',
             '五个年度、每天 16 个采样时点，共 80 个聚合单元。每截面至少 180 只有效股票；'
             '年度日均值要求每天至少 8 个有效截面，时点单元使用该时点的有效交易日。', '',
             '区间采用五个有效交易日的循环分块自助法，2,000 次、种子 20261023。'
             '逐单元区间未进行多重比较校正，用于描述研究差异；时间筛选策略应另设实验并验证。'
             '原始 Rank IC 与官方风险及本地因子库处理后的指标分别解释。', '',
             '2024 年各时点原始均值均为正，范围约 0.00389-0.03137。2025 年从部分上午时点的正值转为尾盘负值，'
             '各时点的分块 95% 区间均跨零。年度汇总与第二轮独立计算的 B004 原始日均 IC 完全一致。', '',
             '图表：`output/diagnostics/b004-intraday-rank-ic.png`。', '']
    old = json.loads((ROOT / 'experiments/rank-ic-20261023-f/results.json').read_text(encoding='utf-8'))
    for year in years:
        reference = next(item for item in old['years'] if item['year'] == year['year'] and item['experiment'] == 'B004')
        if abs(reference['inference']['mean_daily_rank_ic'] - year['annual']['mean_daily_rank_ic']) > 1e-12:
            raise ValueError('Annual diagnostics changed; investigate before documenting reproduction')
        lines.extend([f"## {year['year']}", '', '| 时点 | 天数 | 原始 IC | 分块 95% 区间 | 最少股票数 |',
                      '| --- | ---: | ---: | --- | ---: |'])
        for cell in year['time_of_day']:
            estimate = cell['inference']
            lo, hi = estimate['bootstrap_ci95']
            lines.append(f"| {cell['time']} | {cell['days']} | {estimate['mean_daily_rank_ic']:.5f} | [{lo:.5f}, {hi:.5f}] | {cell['min_names']} |")
        lines.append('')
    latest = years[-1]
    if any(not (cell['inference']['bootstrap_ci95'][0] <= 0 <= cell['inference']['bootstrap_ci95'][1]) for cell in latest['time_of_day']):
        raise ValueError('Recheck the documented confidence-interval conclusion')
    (ROOT / 'docs/INTRADAY_DIAGNOSTICS.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    print(output / 'b004-intraday-rank-ic.png')


if __name__ == '__main__':
    build()
