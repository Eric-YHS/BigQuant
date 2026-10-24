"""Index immutable candidate definitions, evaluated cases and official submissions."""

import hashlib
import json
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo


ROOT = Path(__file__).resolve().parents[1]


def build():
    cases = {}
    queue_path = ROOT / 'experiments/round3-submission-queue.json'
    queue = json.loads(queue_path.read_text(encoding='utf-8')) if queue_path.exists() else {}
    queued = {item['experiment'] for item in queue.get('queue', [])}
    priority = set(queue.get('next_day_batch', queued))
    first_path=ROOT/'submissions/first-20261025.json'
    first=json.loads(first_path.read_text(encoding='utf-8')) if first_path.exists() else {}
    for path in (ROOT / 'experiments').glob('*/results.json'):
        result = json.loads(path.read_text(encoding='utf-8'))
        for case in result.get('completed', []):
            cases.setdefault(case['experiment'], []).append((result['plan_id'], case))
    lines = ['# 实验目录', '',
             '每个候选目录保存一个独立入口 Notebook。编号对应固定公式，修改定义时使用新的编号。'
             '完成案例数包含历史独立复现与不同区间的比较；原始探索另见 `experiments/registry.csv`。', '',
             '| 编号 | 定义 | 方向或权重 | 状态窗口 | 收盘源 Bar | 完成案例 | 公榜分与观测时间 |',
             '| --- | --- | --- | --- | --- | ---: | --- |']
    definitions = {'imbalance3': '三档队列失衡', 'depth_slope': '一档与三档失衡差',
                   'imbalance3_smooth3': '三档队列失衡状态', 'depth_slope_smooth3': '一档与三档失衡差状态',
                   'quote_flow_smooth3': '报价条件队列变化状态',
                   'relative_order_size_smooth3': '三档平均每笔委托量失衡状态',
                   'impact_followed_flow_smooth3': '同向压力确认的报价移动',
                   'stationary_quote_pressure_smooth3': '报价不变时的三档压力',
                   'far_depth_smooth3': '第四至十档压力',
                   'far_near_difference_smooth3': '远端与近端压力差',
                   'spread_context_smooth3': '相对历史同时点价差调节的反向压力',
                   'amount_context_smooth3': '相对历史同时点成交额调节的反向压力',
                   'causal_cpu_model': '按月拟合成熟历史收益的 CPU 模型',
                   'causal_slot_model': '按月拟合的分时点短窗微观结构回归',
                   'causal_year_model': '按年封存成熟历史参数的分时点回归',
                   'fixed_rank_ensemble': '截面排名组合', 'window_ablation': '父版本窗口比较'}
    for notebook in sorted((ROOT / 'notebooks/candidates').glob('*/factor.ipynb')):
        name = notebook.parent.name
        nb = json.loads(notebook.read_text(encoding='utf-8'))
        meta = nb['metadata']['gifp']
        source = nb['cells'][1]['source']
        source = ''.join(source) if isinstance(source, list) else source
        if hashlib.sha256(source.encode()).hexdigest() != meta['source_sha256']:
            raise ValueError(f'Source metadata mismatch: {name}')
        digest = hashlib.sha256(notebook.read_bytes()).hexdigest()
        observed = cases.get(name, [])
        if any(case['notebook_sha256'] != digest for _, case in observed):
            raise ValueError(f'Evaluated artifact mismatch: {name}')
        kind = meta['kind']
        definition = definitions.get(kind, kind)
        if meta.get('parent_experiment'):
            definition += f"，{meta['parent_experiment']}"
        direction = str(meta.get('direction', ''))
        if kind == 'causal_cpu_model':
            weight = meta['model_weight']
            direction = f'基础压力×{1-weight:g} + 模型×{weight:g}'
        if kind in ('causal_slot_model','causal_year_model'):
            weight = meta['pressure_weight']
            direction = f'短窗模型×{1-weight:g} + 压力×{weight:g}'
            if meta.get('closing_quote_weight'):
                direction += f"，收盘模型内报价权重 {meta['closing_quote_weight']:g}"
            if meta.get('residual_coefficient_weight'):
                direction += f"，模型内残差系数占比 {meta['residual_coefficient_weight']:g}"
            if meta.get('one_slot_memory_weight'):
                direction += f"，上一截面状态 {meta['one_slot_memory_weight']:g}"
            if meta.get('pressure_window_minutes'):
                direction += f"，盘口状态 {meta['pressure_window_minutes']} 分钟"
        if meta.get('weights'):
            direction = ' + '.join(f'{key}×{value:g}' for key, value in meta['weights'].items())
        window = meta.get('window_minutes', 45 if kind.endswith('smooth3') or kind == 'fixed_rank_ensemble' else 15)
        public_path = ROOT / f'experiments/{name}-public-submission.json'
        public = json.loads(public_path.read_text(encoding='utf-8')) if public_path.exists() else {}
        score = public.get('displayed_public_score')
        observed_at = datetime.fromisoformat(public['observed_at']).astimezone(ZoneInfo('Asia/Shanghai')).strftime('%m-%d %H:%M') if public else ''
        display = f"{score:.5f}，{observed_at}" if score is not None and score >= 0 else '评分中' if public else '下一日优先核对' if name in priority else '后续对照候选' if name in queued else '研究版本'
        if not public and first.get('experiment')==name and first.get('status')=='prepared_awaiting_official_submission':
            display=first['submission_date']+' 首份已准备'
        availability = '排除' if meta.get('availability_policy') == 'exclude_1130_and_1500_source_bars' else '保留'
        lines.append(f'| [{name}](../notebooks/candidates/{name}/factor.ipynb) | {definition} | {direction} | {window} 分钟 | {availability} | {len(observed)} | {display} |')
    lines.extend(['', '## 结果入口', ''])
    for doc, label in [('STATUS.md', '当前候选与总进度'), ('ELEVENTH_ROUND.md','明日首份候选与五项门槛'),
                       ('ROUND11_RESULTS.md','首份候选全部固定对照'), ('SECOND_ROUND.md', '第二轮与统计诊断'),
                       ('THIRD_ROUND.md', '第三轮固定定义与选择过程'), ('THIRD_ROUND_RESULTS.md', '第三轮五项指标及覆盖失败'),
                       ('FOURTH_ROUND.md', '第四轮报价响应与条件压力'), ('INTRADAY_DIAGNOSTICS.md', '主候选的日内统计诊断'),
                       ('FIFTH_ROUND.md', '第五轮深层盘口与方向开发'), ('ROUND5_RESULTS.md', '第五轮全部方向结果'),
                       ('SIXTH_ROUND.md', '第六轮历史流动性条件'), ('ROUND6_RESULTS.md', '第六轮年度结果'),
                       ('SEVENTH_ROUND.md', '第七轮近端与深层排名组合'), ('ROUND7_RESULTS.md', '第七轮年度结果'),
                       ('EIGHTH_ROUND.md', '第八轮因果月度 CPU 模型'), ('ROUND8_RESULTS.md', '第八轮平台结果'),
                       ('CPU_COMPARISON.md', 'CPU 模型与完整年度基准比较'),
                       ('CPU_SCOPE_DIAGNOSTICS.md', 'M002 长区间运行与日均统计'),
                       ('M001_SCOPE_DIAGNOSTICS.md', 'M001 长区间运行与日均统计'),
                       ('NINTH_ROUND.md', '第九轮团队特征与因果回归'),
                       ('ROUND9_RESULTS.md', '第九轮评测与重叠区间复算'),
                       ('TENTH_ROUND.md', '第十轮成熟历史参数与受限历史检验'),
                       ('ROUND10_RESULTS.md', '第十轮年度与对照指标')]:
        lines.append(f'- [{label}]({doc})')
    lines.extend(['', '表中观测时间使用北京时间，收盘源 Bar 指 11:30、15:00 两个输入时点。'
                  '计划目录中的 `results.json` 保存区间、角色、文件摘要、覆盖统计、运行耗时和五项官方指标。'
                  '公榜页面显示精度与逐次分数保存在 `experiments/<编号>-public-submission.json`，'
                  '冻结提交记录位于 `submissions/`。', ''])
    (ROOT / 'docs/EXPERIMENTS.md').write_text('\n'.join(lines), encoding='utf-8')
    print('Updated docs/EXPERIMENTS.md')


if __name__ == '__main__':
    build()
