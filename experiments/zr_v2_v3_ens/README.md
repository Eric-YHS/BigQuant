# zr_v2_v3_ens：v2 / v3 / 集成的研究代码

延续 `../zr_slotfm_v1/`。本目录保存生成 `team_factors/zr_v2_linear_gbdt`、`zr_v3_strict_sealed`、`zr_ens_v3_m008_v2` 三个提交的代码。不含行情、标签与逐股因子，模型参数已内嵌在各 `factor.ipynb` 中。

## 目录

| 路径 | 内容 |
| --- | --- |
| `code/panel.py`, `panel3.py` | DAI SQL：宽口径（v2）与严格口径（v3，`slot_sql3`；`slot_sql4` 加开盘集合竞价列，尚未用于任何提交） |
| `code/feat.py`, `rlib.py`, `fmlib.py` | 特征构造、中性化与官方口径评估、Fama–MacBeth 批量回归 |
| `code/build_panel*.py` | 构建研究面板（在 AIStudio 工作室 `/tmp/panel`，容器重启后丢失，约 6 分钟重建） |
| `code/train.py`, `train_v3.py`, `merge_*.py` | 按封存年份独立训练线性、LightGBM 回归、三个二分类器，树导出为数组，numpy 推理与 lightgbm 完全一致 |
| `code/make_final*.py`, `make_nb.py` | 把参数与代码生成为单单元格提交 Notebook |
| `code/make_ensemble.py` | 集成生成器：子 Notebook 源码原样内嵌，隔离命名空间运行，按日截面 z-score 加权相加 |
| `code/nbtest.py`, `chunktest.py`, `test_edge.py`, `skewcheck.py` | 提交前检查：格式、起止日期无前视审计、分块一致性、边界窗口、训练与服务端偏差 |
| `code/mixeval.py`, `mixens.py`, `evalmix.py`, `runcomps.py`, `runens.py`, `winscan.py`, `diag_mdd.py` | 成分与集成的官方评估器评估、回撤诊断 |
| `queries/` | 研究会话中运行的查询脚本 |
| `tools/` | 通过浏览器自动化向工作室上传并运行脚本的辅助工具 |
| `results/local_official_runs.json` | 本地官方评估结果与资源占用 |
| `RESEARCH_NOTES.md` | 研究日志（数据概览、特征、组合方法、迭代与公榜结果） |

## 结论摘要

- 加入树模型（v2）相对线性（v1）：样本外（训练 ≤2023）官方评估器四个半年窗口平均 IC 0.0429 → 0.0472，夏普 24.9 → 30.3。
- 严格口径 + 按年封存 + 分类器（v3）在公榜上降低换手（0.638）但回撤变差（0.1655）。降换手换来的收益，抵不过 IC / 夏普 / 回撤的损失。
- 三因子集成：公榜 IC、ICIR、夏普、换手均优于 v2，回撤更差；同一时刻的提交记录分数 0.90062 对 0.89753。
- 官方评估器会整截面丢弃缺标签股票多的时点，指标必须在 `main()` 实际输出的行上计算。
- 公榜窗口只有几天新数据，IC 与回撤噪声很大，不能与本地窗口直接比较，也无法单靠公榜分数判断模型好坏；分数是百分位，随他队提交而变，比较时用同一时刻的五项原始指标。

## 复现

在 GIFP AIStudio（8C/32G）中：`build_panel.py` → `build_panel3.py` → `train_v3.py`（或 `train.py` 带 `TAG`、`SLOTS_FILE`）→ `merge_v3.py` → `make_final3.py` → `nbtest.py`。同一时间只运行一个重任务，两个并行重任务会内存溢出。

## 使用说明

代码由 Claude Code（Anthropic）在使用者指令下编写和调试；使用者负责复核结果与提交。
