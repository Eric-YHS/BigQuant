# 智量未来 · 因子研究

使用沪深 300 历史成分股的分钟行情和盘口构建 15 分钟因子，预测下一交易日同一分钟的复权收益。研究、计算和正式评测在 GIFP BigQuant 比赛空间完成，本地维护资料、代码、实验记录和提交版本。

比赛入口：[比赛详情](https://bigquant.com/square/competition/92662faf-b674-4bfd-84b9-1940cc7a532c) · [GIFP 空间](https://gifp.bigquant.com/)

当前最佳版本为 [M036.ipynb](submissions/M036-20261025-prepared/M036.ipynb)。2026-10-25 22:08 读取到正式公榜综合分 **0.89839**，IC **0.036098**、ICIR **0.672688**、夏普 **20.006926**、换手 **0.714865**、最大回撤 **0.145713**。提交编号、源码摘要和完整指标见 [M036 正式记录](experiments/M036-public-submission.json)，使用方法见 [M036 说明](docs/M036.md)。百分位综合分随有效提交更新，各次观测分别保存。2026-10-26 18:40 刷新后为 **0.89307**，五项原始指标保持一致，见[当前分数观测](experiments/M036-public-observation-20261026-1840.json)。

2026-10-25 的 5 次提交均已完成评分，22:40 刷新后 M036 为 **0.89574**，团队排 **第 1**。五份同一时刻的分数与五项指标见 [当天提交结果](docs/DAILY_20261025.md)，0.92 目标继续作为后续研究方向。

2026-10-25 15:00，[M035.ipynb](submissions/M035-20261025-prepared/M035.ipynb) 首次公榜评分为 0.88418，五项均弱于 zr 最强版本。15:01 团队凭既有版本以 0.90169 排第 1。研究区间结果及原生五年检查见[第十二轮结果](docs/ROUND12_RESULTS.md)，正式反馈见[候选说明](docs/FIRST_SUBMISSION_20261025.md)。

第十三轮完成七套方案的 35 项比较，[M042 Huber](submissions/M042-20261025-prepared/M042.ipynb) 正式综合分为 **0.85746**。第十四轮继续比较随机阈值树、截面排序与 DART 算法，研究窗口、实际指标和运行检查见[第十四轮记录](docs/FOURTEENTH_ROUND.md)。

第十五轮完成七种完整特征模型及早期模型覆盖的对照。M055 在 2022—2023 年四个半年均提高 IC、ICIR、夏普并降低换手，最大回撤上升；原生五年覆盖和请求一致性检查通过，2026-10-26 19:36 已正式提交，19:45 综合分为 **0.88878**，同刻 M036 为 0.88585，五项正式指标基本相同。当日已创建 1 份，剩余 4 次，见 [M055 正式记录](experiments/M055-public-submission.json)。方案、训练边界与实际指标见[第十五轮](docs/FIFTEENTH_ROUND.md)及[研究结果](docs/ROUND15_RESULTS.md)。

共享仓库：[Eric-YHS/BigQuant](https://github.com/Eric-YHS/BigQuant)。队友提交因子与成绩的步骤见 [协作说明](CONTRIBUTING.md)，团队候选集中保存在 [team_factors](team_factors/README.md)。

## 开始研究

```powershell
python -m pip install -e '.[dev]'
python -m pytest -q
python scripts/build_notebook.py
python scripts/build_candidates.py
python scripts/build_microstructure_candidates.py
python scripts/build_round3_candidates.py
python scripts/build_price_response_candidates.py
python scripts/build_deep_book_candidates.py
python scripts/build_liquidity_candidates.py
python scripts/build_depth_ensemble.py
python scripts/build_cpu_candidates.py
python scripts/build_slot_candidates.py
python scripts/build_year_candidate.py parameters/slot_year/parameters.json
```

将 `notebooks/baseline_sql.ipynb` 上传至 GIFP 比赛空间，在已授权的开发日期内运行调试单元格，再调用官方评测模块。入口代码包含在 Notebook 中，可独立调用 `main(datasources, start_date, end_date)`。

第一版采用前三档订单簿不平衡度的 15 分钟均值，作为研究比较基准。B004 使用最近三个 15 分钟窗口的反向盘口状态；M008 将 48 个短窗特征的分时点预测与 B004 排名组合，并按预测日期选用已封存的历史参数。两者排除 11:30、15:00 的源 Bar，当前表现和平台运行状态见 [进度](docs/STATUS.md)。

0.90 目标的达标入口为 `notebooks/candidates/M008/factor.ipynb`，正式提交的冻结副本位于 `submissions/M008-20261024-124521/`。B004 为反向订单簿压力；F007 为报价条件下的队列变化，F011 为反向平均每笔委托量失衡。每个候选目录包含一个可独立运行的入口 Notebook，历史版本与结果按实验编号保存。

## 项目资料

| 路径 | 内容 |
| --- | --- |
| [比赛说明](docs/COMPETITION.md) | 资格、流程、评分与输出要求 |
| [规则冲突](docs/OPEN_QUESTIONS.md) | 官方材料的差异和需确认的评测口径 |
| [数据字典](docs/DATA.md) | 表结构、标签、盘口与时间戳 |
| [研究计划](docs/RESEARCH.md) | 基线、候选假设、验证与选择方法 |
| [第二轮研究](docs/SECOND_ROUND.md) | 报价变化、委托规模、跨年结果与统计复核 |
| [第三轮研究](docs/THIRD_ROUND.md) | 固定排名组合、状态窗口与覆盖率检查 |
| [第四轮研究](docs/FOURTH_ROUND.md) | 报价响应、条件压力与固定年度检验 |
| [第五轮研究](docs/FIFTH_ROUND.md) | 深层盘口、远近压力差与方向开发记录 |
| [第六轮研究](docs/SIXTH_ROUND.md) | 价差、成交额相对过去同时点历史的条件压力 |
| [第七轮研究](docs/SEVENTH_ROUND.md) | 近端反向压力与远近盘口差排名组合 |
| [第八轮研究](docs/EIGHTH_ROUND.md) | 成熟历史收益、月度 CPU 模型与时间边界 |
| [第九轮研究](docs/NINTH_ROUND.md) | 团队短窗特征、因果分时点回归与压力组合 |
| [第十轮研究](docs/TENTH_ROUND.md) | 按年封存成熟历史参数、收盘前报价与受限历史检验 |
| [第十一轮研究](docs/ELEVENTH_ROUND.md) | 历史风险残差拟合、盘口状态与明日首份选择 |
| [首份候选对照](docs/ROUND11_RESULTS.md) | 五项指标、主区间门槛与年度结果 |
| [第十二轮研究](docs/TWELFTH_ROUND.md) | 按综合分比较当前响应与成熟树修正 |
| [第十二轮结果](docs/ROUND12_RESULTS.md) | 固定区间五项指标、年度比较与原生检查 |
| [第十三轮研究](docs/THIRTEENTH_ROUND.md) | Huber、排序、成交碎片化与市场状态模型 |
| [第十三轮选择](docs/ROUND13_SELECTION.md) | 七套方案、35 项实际评测及风险取舍 |
| [模型年度比较](docs/CPU_COMPARISON.md) | 同年度官方指标、训练月数与历史窗口证据 |
| [长区间与统计诊断](docs/CPU_SCOPE_DIAGNOSTICS.md) | M002 五年单次调用、资源记录和分块区间 |
| [实验目录](docs/EXPERIMENTS.md) | 固定版本、年度评测数量与公榜记录 |
| [平台操作](docs/PLATFORM.md) | 数据访问、运行、评测和计算资源 |
| [报告提纲](docs/REPORT_OUTLINE.md) | 10—15 页报告结构和图表准备 |
| `docs/sources/` | 来源链接、采集日期与文件摘要 |
| `src/gifp_factor/` | 因子入口和覆盖率校验 |
| `experiments/` | 探索记录、固定评估计划结果与聚合指标 |
| `submissions/` | 冻结 Notebook 和文件摘要 |

先以少量已授权交易日跑通接口，再扩大到开发区间。DAI 完成盘口聚合，Notebook 接收 15 分钟结果，本地归档代码与聚合评测指标。当前使用平台免费 4 核、16 GiB 资源。
