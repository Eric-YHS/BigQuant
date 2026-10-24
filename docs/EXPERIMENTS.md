# 实验目录

每个候选目录保存一个独立入口 Notebook。编号对应固定公式，修改定义时使用新的编号。完成案例数包含历史独立复现与不同区间的比较；原始探索另见 `experiments/registry.csv`。

| 编号 | 定义 | 方向或权重 | 状态窗口 | 收盘源 Bar | 完成案例 | 公榜分与观测时间 |
| --- | --- | --- | --- | --- | ---: | --- |
| [B002](../notebooks/candidates/B002/factor.ipynb) | 三档队列失衡 | -1 | 15 分钟 | 保留 | 3 | 研究版本 |
| [B003](../notebooks/candidates/B003/factor.ipynb) | 三档队列失衡状态 | -1 | 45 分钟 | 保留 | 7 | 研究版本 |
| [B004](../notebooks/candidates/B004/factor.ipynb) | 三档队列失衡状态 | -1 | 45 分钟 | 排除 | 8 | 0.77947，10-24 13:03 |
| [B005](../notebooks/candidates/B005/factor.ipynb) | 父版本窗口比较，B004 | -1 | 90 分钟 | 排除 | 5 | 0.77550，10-24 13:03 |
| [C001](../notebooks/candidates/C001/factor.ipynb) | 截面排名组合 | B004×1 + F007×1 | 45 分钟 | 排除 | 5 | 下一日优先核对 |
| [C002](../notebooks/candidates/C002/factor.ipynb) | 截面排名组合 | B004×1 + F011×1 | 45 分钟 | 排除 | 5 | 研究版本 |
| [C003](../notebooks/candidates/C003/factor.ipynb) | 截面排名组合 | B004×1 + F007×1 + F011×1 | 45 分钟 | 排除 | 5 | 后续对照候选 |
| [C004](../notebooks/candidates/C004/factor.ipynb) | 截面排名组合 | B004×1 + F017×1 | 45 分钟 | 排除 | 5 | 0.52781，10-24 13:03 |
| [F002](../notebooks/candidates/F002/factor.ipynb) | 一档与三档失衡差 | 1 | 15 分钟 | 保留 | 3 | 研究版本 |
| [F005](../notebooks/candidates/F005/factor.ipynb) | 一档与三档失衡差状态 | 1 | 45 分钟 | 保留 | 7 | 研究版本 |
| [F006](../notebooks/candidates/F006/factor.ipynb) | 一档与三档失衡差状态 | 1 | 45 分钟 | 排除 | 7 | 研究版本 |
| [F007](../notebooks/candidates/F007/factor.ipynb) | 报价条件队列变化状态 | -1 | 45 分钟 | 排除 | 5 | 0.29404，10-24 13:03 |
| [F008](../notebooks/candidates/F008/factor.ipynb) | 三档平均每笔委托量失衡状态 | 1 | 45 分钟 | 排除 | 5 | 研究版本 |
| [F009](../notebooks/candidates/F009/factor.ipynb) | 父版本窗口比较，F007 | -1 | 15 分钟 | 排除 | 1 | 研究版本 |
| [F010](../notebooks/candidates/F010/factor.ipynb) | 父版本窗口比较，F007 | -1 | 90 分钟 | 排除 | 5 | 0.28411，10-24 13:03 |
| [F011](../notebooks/candidates/F011/factor.ipynb) | 三档平均每笔委托量失衡状态 | -1 | 45 分钟 | 排除 | 5 | 0.32980，10-24 13:03 |
| [F012](../notebooks/candidates/F012/factor.ipynb) | 同向压力确认的报价移动 | -1 | 45 分钟 | 排除 | 5 | 后续对照候选 |
| [F013](../notebooks/candidates/F013/factor.ipynb) | 报价不变时的三档压力 | -1 | 45 分钟 | 排除 | 5 | 研究版本 |
| [F014](../notebooks/candidates/F014/factor.ipynb) | 第四至十档压力 | -1 | 45 分钟 | 排除 | 5 | 研究版本 |
| [F015](../notebooks/candidates/F015/factor.ipynb) | 远端与近端压力差 | -1 | 45 分钟 | 排除 | 5 | 研究版本 |
| [F016](../notebooks/candidates/F016/factor.ipynb) | 第四至十档压力 | 1 | 45 分钟 | 排除 | 5 | 研究版本 |
| [F017](../notebooks/candidates/F017/factor.ipynb) | 远端与近端压力差 | 1 | 45 分钟 | 排除 | 5 | 下一日优先核对 |
| [F018](../notebooks/candidates/F018/factor.ipynb) | 相对历史同时点价差调节的反向压力 | -1 | 45 分钟 | 排除 | 5 | 研究版本 |
| [F019](../notebooks/candidates/F019/factor.ipynb) | 相对历史同时点成交额调节的反向压力 | -1 | 45 分钟 | 排除 | 5 | 研究版本 |
| [M001](../notebooks/candidates/M001/factor.ipynb) | 按月拟合成熟历史收益的 CPU 模型 | 基础压力×0 + 模型×1 | 45 分钟 | 排除 | 12 | 0.39669，10-24 13:03 |
| [M002](../notebooks/candidates/M002/factor.ipynb) | 按月拟合成熟历史收益的 CPU 模型 | 基础压力×0.75 + 模型×0.25 | 45 分钟 | 排除 | 12 | 0.76424，10-24 13:03 |
| [M003](../notebooks/candidates/M003/factor.ipynb) | 按月拟合的分时点短窗微观结构回归 | 短窗模型×1 + 压力×0 | 15 分钟 | 排除 | 0 | 研究版本 |
| [M004](../notebooks/candidates/M004/factor.ipynb) | 按月拟合的分时点短窗微观结构回归 | 短窗模型×0.75 + 压力×0.25 | 15 分钟 | 排除 | 0 | 研究版本 |
| [M005](../notebooks/candidates/M005/factor.ipynb) | 按月拟合的分时点短窗微观结构回归 | 短窗模型×1 + 压力×0 | 15 分钟 | 排除 | 1 | 研究版本 |
| [M006](../notebooks/candidates/M006/factor.ipynb) | 按月拟合的分时点短窗微观结构回归 | 短窗模型×0.75 + 压力×0.25 | 15 分钟 | 排除 | 7 | 0.73377，10-24 13:03 |
| [M007](../notebooks/candidates/M007/factor.ipynb) | 按年封存成熟历史参数的分时点回归 | 短窗模型×0.75 + 压力×0.25 | 15 分钟 | 排除 | 5 | 研究版本 |
| [M008](../notebooks/candidates/M008/factor.ipynb) | 按年封存成熟历史参数的分时点回归 | 短窗模型×0.75 + 压力×0.25，收盘模型内报价权重 0.5 | 15 分钟 | 排除 | 11 | 0.90993，10-24 13:03 |
| [M009](../notebooks/candidates/M009/factor.ipynb) | 按年封存成熟历史参数的分时点回归，M008 | 短窗模型×0.75 + 压力×0.25，收盘模型内报价权重 0.5 | 15 分钟 | 排除 | 2 | 研究版本 |
| [M010](../notebooks/candidates/M010/factor.ipynb) | 按年封存成熟历史参数的分时点回归，M008 | 短窗模型×0.75 + 压力×0.25，收盘模型内报价权重 0.5，模型内残差系数占比 0.5 | 15 分钟 | 排除 | 2 | 研究版本 |
| [M011](../notebooks/candidates/M011/factor.ipynb) | 按年封存成熟历史参数的分时点回归，M008 | 短窗模型×0.75 + 压力×0.25，收盘模型内报价权重 0.5，盘口状态 90 分钟 | 15 分钟 | 排除 | 3 | 研究版本 |
| [M012](../notebooks/candidates/M012/factor.ipynb) | 按年封存成熟历史参数的分时点回归，M008 | 短窗模型×0.75 + 压力×0.25，收盘模型内报价权重 0.5，模型内残差系数占比 0.5，盘口状态 90 分钟 | 15 分钟 | 排除 | 2 | 研究版本 |
| [M013](../notebooks/candidates/M013/factor.ipynb) | 按年封存成熟历史参数的分时点回归，M008 | 短窗模型×0.75 + 压力×0.25，收盘模型内报价权重 0.5，模型内残差系数占比 0.25，盘口状态 90 分钟 | 15 分钟 | 排除 | 3 | 研究版本 |
| [M014](../notebooks/candidates/M014/factor.ipynb) | 按年封存成熟历史参数的分时点回归，M011 | 短窗模型×0.75 + 压力×0.25，收盘模型内报价权重 0.5，上一截面状态 0.15，盘口状态 90 分钟 | 15 分钟 | 排除 | 2 | 研究版本 |
| [M015](../notebooks/candidates/M015/factor.ipynb) | 按年封存成熟历史参数的分时点回归，M013 | 短窗模型×0.75 + 压力×0.25，收盘模型内报价权重 0.5，模型内残差系数占比 0.25，上一截面状态 0.15，盘口状态 90 分钟 | 15 分钟 | 排除 | 8 | 研究版本 |
| [M016](../notebooks/candidates/M016/factor.ipynb) | 按年封存成熟历史参数的分时点回归，M015 | 短窗模型×0.75 + 压力×0.25，收盘模型内报价权重 0.5，模型内残差系数占比 0.25，上一截面状态 0.15，盘口状态 90 分钟 | 15 分钟 | 排除 | 6 | 2026-10-25 首份已准备 |

## 结果入口

- [当前候选与总进度](STATUS.md)
- [明日首份候选与五项门槛](ELEVENTH_ROUND.md)
- [首份候选全部固定对照](ROUND11_RESULTS.md)
- [第二轮与统计诊断](SECOND_ROUND.md)
- [第三轮固定定义与选择过程](THIRD_ROUND.md)
- [第三轮五项指标及覆盖失败](THIRD_ROUND_RESULTS.md)
- [第四轮报价响应与条件压力](FOURTH_ROUND.md)
- [主候选的日内统计诊断](INTRADAY_DIAGNOSTICS.md)
- [第五轮深层盘口与方向开发](FIFTH_ROUND.md)
- [第五轮全部方向结果](ROUND5_RESULTS.md)
- [第六轮历史流动性条件](SIXTH_ROUND.md)
- [第六轮年度结果](ROUND6_RESULTS.md)
- [第七轮近端与深层排名组合](SEVENTH_ROUND.md)
- [第七轮年度结果](ROUND7_RESULTS.md)
- [第八轮因果月度 CPU 模型](EIGHTH_ROUND.md)
- [第八轮平台结果](ROUND8_RESULTS.md)
- [CPU 模型与完整年度基准比较](CPU_COMPARISON.md)
- [M002 长区间运行与日均统计](CPU_SCOPE_DIAGNOSTICS.md)
- [M001 长区间运行与日均统计](M001_SCOPE_DIAGNOSTICS.md)
- [第九轮团队特征与因果回归](NINTH_ROUND.md)
- [第九轮评测与重叠区间复算](ROUND9_RESULTS.md)
- [第十轮成熟历史参数与受限历史检验](TENTH_ROUND.md)
- [第十轮年度与对照指标](ROUND10_RESULTS.md)

表中观测时间使用北京时间，收盘源 Bar 指 11:30、15:00 两个输入时点。计划目录中的 `results.json` 保存区间、角色、文件摘要、覆盖统计、运行耗时和五项官方指标。公榜页面显示精度与逐次分数保存在 `experiments/<编号>-public-submission.json`，冻结提交记录位于 `submissions/`。
