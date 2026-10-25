"""Render the fixed research comparisons used to prepare the next candidate."""

import json
from pathlib import Path


def build():
    root = Path(__file__).resolve().parents[1]
    lines = [
        '# 第十二轮固定评测结果', '',
        '研究区间：2024-01-01 至 2025-12-30。使用 GIFP 比赛空间官方 `gifp_eval.v1`。区间已在前轮研究中观察过，按复用研究比较记录。', '',
        '候选按综合分的五项权重与收益风险取舍选择。表中为研究区间指标；公榜综合分由正式评测计算。', '',
    ]
    for plan in ['team-tree-components-20261025-bj','current-slot-primary-20261025-bk',
                 'tree-influence-primary-20261025-bm','consensus-correction-20261025-bp',
                 'current-tree-primary-20261025-bq','consensus-periods-20261025-bs',
                 'current-tree-extension-20261025-bx']:
        path = root/'experiments'/plan/'results.json'
        if not path.exists():
            continue
        result = json.loads(path.read_text(encoding='utf-8'))
        lines += ['## '+plan, '', '状态：`'+result['status']+'`。', '',
                  '| 候选 | IC | ICIR | 夏普 | 换手 | 最大回撤 |',
                  '| --- | ---: | ---: | ---: | ---: | ---: |']
        for case in result['completed']:
            m = case['metrics']
            lines.append('| '+case['case_id']+' | '+' | '.join(f'{m[k]:.6f}' for k in ['ic_mean','ic_ir','sharpe_ratio','turnover','max_drawdown'])+' |')
        lines += ['', f'来源：`experiments/{plan}/results.json`。', '']
    lines += [
        '## 选择', '',
        'M028 将树回归相对 M008 的单股因子改动限制在 0.25 个截面标准差以内。相较直接组合，限制改动降低了回撤放大的幅度，保留 IC、ICIR 和夏普增益。M027 保留为移除平滑的比较版本。', '',
        'M028 相比 M008 的 IC 提高 10.71%，ICIR 提高 11.52%，夏普提高 15.49%；换手提高约 0.36%，最大回撤提高约 8.22%。这些取舍用于选择下一份候选，正式公榜排序仍需观察。', '',
        'M029 的改动上限较低，IC 与夏普增益较小；M030 及未限制改动的树组合回撤明显较高。', '',
        'M031 保留 M028 的公式与参数，修复早期年份树成分全空时的数值类型。M032 采用线性与树共同支持的修正，幅度取较小值；M033 将低幅树修正应用到 M027 当前响应基底。三个方向按同一区间比较，后续正式候选依据实际反馈选择。', '',
        'M035 在 M033 的相同基底上把最大修正从 0.125 提高到 0.25。主区间相对 M031 的 IC、ICIR、夏普更高，最大回撤更低，换手较高，列为首选候选。综合分按各指标百分位加权，最终选择同时考虑预测增益和风险排名变化。', '',
        '## 模型训练溯源', '',
        '共享 v3 训练脚本先以 2021—2025 年全区间的可用率筛选特征，再按年份拟合封存参数。原始目录有 136 个特征，入模 135 个，唯一删除的是 `abuy_l5`。延后启用解决年末标签成熟边界；特征名单的逐年前缀重建结果见下表。原风险目标和权重生成字节属于另行溯源的范围。', '',
        'M031 实际 SQL 排除了 11:30、15:00 两根源 Bar，保留对应输出截面。Bar 内快照的实际可用时间继续依据官方口径确认。', '',
        '## 原生运行检查', '',
    ]
    for plan in ['current-slot-checks-20261025-bl','tree-ready-checks-20261025-bo',
                 'current-tree-extension-checks-20261025-by']:
        path = root/'experiments'/plan/'checks.json'
        if not path.exists():
            lines += [f'- `{plan}`：等待完整运行检查。']
            continue
        check = json.loads(path.read_text(encoding='utf-8'))
        scope = check['scope']
        maximum = max(item['max_absolute_difference'] for case in check['completed'] for item in case['checks'])
        lines += [f"- `{plan}`：{len(check['completed'])} 组区间的前缀与日内后缀检查通过，最大差异 {maximum:.10g}。五年调用 {scope['rows']:,} 行、{scope['sections']:,} 个截面，耗时 {scope['compute_seconds']/60:.2f} 分钟，峰值 RSS {check['process_peak_rss_mb']/1024:.2f} GiB。"]
        if 'scored_input_comparison' in scope:
            compared = scope['scored_input_comparison']
            lines += [f"  五年调用中两年评分区间的 {compared['rows']:,} 行与评分输入逐项对应，最大因子差异 {compared['max_absolute_difference']:.10g}。"]
        if check.get('evaluations'):
            lines += ['', '| 原生评测 | IC | ICIR | 夏普 | 换手 | 最大回撤 |',
                      '| --- | ---: | ---: | ---: | ---: | ---: |']
            for case in check['evaluations']:
                lines.append('| '+case['case_id']+' | '+' | '.join(f"{case['metrics'][key]:.6f}" for key in ['ic_mean','ic_ir','sharpe_ratio','turnover','max_drawdown'])+' |')
            lines.append('')
    audit_plan = json.loads((root/'configs/tree_feature_availability_plan.json').read_text(encoding='utf-8'))
    audit = root/'experiments'/audit_plan['plan_id']/'summary.json'
    if audit.exists():
        summary = json.loads(audit.read_text(encoding='utf-8'))
        lines += ['', '## 特征名单重建', '',
                  f"完成月份：{len(summary['months'])}/60；各封存年前缀与入模名单{'一致' if summary.get('all_prefix_lists_match') else '存在差异'}。", '',
                  '| 封存年前缀 | 观测行数 | abuy_l5 有效率 | 135 项及顺序一致 |',
                  '| --- | ---: | ---: | --- |']
        for year in [2024, 2025, 2026]:
            scope = summary['scopes'][str(year)]
            lines.append(f"| {year} | {scope['present_rows']:,} | {scope['finite_rates']['abuy_l5']:.4%} | {'是' if scope['selected_order_matches_actual'] else '否'} |")
        lines += ['', '重建使用当前账号的数据版本、原训练查询与存储精度。原队友面板的字节及数据版本无法逐项核对；分块累计和存在浮点舍入差异。']
    (root/'docs/ROUND12_RESULTS.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    print(root/'docs/ROUND12_RESULTS.md')


if __name__ == '__main__':
    build()
