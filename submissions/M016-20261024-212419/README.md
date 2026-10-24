# M016 提交版本

在比赛页选择 `factor.ipynb`。文件与五个年度、两年主区间、重叠请求及五年单次调用使用的代码一致。

平台调用 `main(datasources, start_date, end_date)`，Notebook 携带完整代码、依赖导入和封存参数。行情通过 `datasources["bar1m"]` 读取，股票池按历史时点对齐。

指标与提交安排见 [首份说明](../../docs/FIRST_SUBMISSION_20261025.md)。版本摘要、依赖与年度记录见 `manifest.json`、`environment.json` 和 `evaluation.json`。
