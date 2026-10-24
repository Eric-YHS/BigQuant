# 团队因子

每个因子使用一个独立目录，保存官网提交的 Notebook、运行依赖、公式说明和官方评测记录。

```text
team_factors/
  <因子名称>/
    factor.ipynb
    README.md
    evaluation.json
```

上传步骤和成绩字段见 [协作说明](../CONTRIBUTING.md)。现有研究候选与年度结果见 [实验目录](../docs/EXPERIMENTS.md)。

## 研究版本

| 版本 | 代码与说明 | 官方记录 |
| --- | --- | --- |
| M008 | [冻结提交](../submissions/M008-20261024-124521/README.md)、[研究与参数来源](../docs/TENTH_ROUND.md) | [达标证据](../experiments/target-090-achievement.json)：2026-10-24 13:05，0.90993，第 2 名 |
| zr_slotfm_v1a | [原始 Notebook 与方法](zr_slotfm_v1a/README.md) | [五项指标与提交编号](zr_slotfm_v1a/evaluation.json) |
| zr_slotfm_v1b | [平滑对照](zr_slotfm_v1b/README.md) | [五项指标与提交编号](zr_slotfm_v1b/evaluation.json) |

M008 沿用团队短窗特征，加入按日期选择的成熟历史参数、B004 排名组合和收盘前报价信息。后续公式与参数调整使用新实验编号，与冻结 M008 对照。
