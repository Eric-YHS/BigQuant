# M035 提交文件

在比赛页面选择 `M035.ipynb` 上传。平台调用 `main(datasources, start_date, end_date)`，行情通过 `datasources["bar1m"]` 读取。

2024-01-01 至 2025-12-30 研究指标：IC 0.040747、ICIR 0.733859、夏普 23.990019、换手 0.788332、最大回撤 0.141307。综合分由正式提交评测生成。

原生五年调用输出 5,807,446 行、19,376 个截面，耗时 21.08 分钟，峰值 RSS 6.85 GiB。三组重叠请求、评分输入与原生调用对照已完成。参数、来源和年度结果见 `manifest.json`。

Notebook SHA-256：`157aa557cdafbb344f83eba2e7e5bbd32efa7162b6ab151d312ee7d901ce5e70`。
