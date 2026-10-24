# 平台操作

## 资料入口

- [比赛详情](https://bigquant.com/square/competition/92662faf-b674-4bfd-84b9-1940cc7a532c)
- [GIFP 空间](https://gifp.bigquant.com/)
- [官方 SQL 模板](https://gifp.bigquant.com/codesharev3/368bb3e4-ba5c-46f5-978f-2904834af7c5)
- [官方 Python 模板](https://gifp.bigquant.com/codesharev3/708ee446-f8c4-482e-9883-e9ec7363873b)
- [官方 UDF 模板](https://gifp.bigquant.com/codesharev3/8603bd16-94d1-48e5-88ee-72e3c0412ad1)
- [DAI 文档](https://gifp.bigquant.com/wiki/doc/PLSbc1SbZX)

## 小区间运行

1. 在 GIFP 域名打开 AIStudio，选择赛事免费资源，登记 CPU、内存和运行时限。
2. 上传生成的 `notebooks/baseline_sql.ipynb`。先执行入口定义单元格。
3. 核对调试单元格日期处于授权开发范围。官方 demo 展示 2024-01-01 至 2024-03-01，项目先用其中两个交易日。
4. 运行调试单元格，查看覆盖率、输出行数、运行秒数和依赖版本。
5. 运行官方评测单元格。将指标原值和运行状态填入 `experiments/registry.csv`。
6. 小区间成功后扩大开发日期，检查各年份、时段的表现及耗时。

正式评测只调用 `main()`，行情映射由平台注入。调试单元格放在 `if __name__ == '__main__':` 下，平台如何载入 Notebook 以官方调用约定为准。

## 固定计划验证

`configs/pressure45safe_plan.json` 固定 B004、F006 的开发、历史稳定性和留出区间。将候选 Notebook、计划和 `scripts/run_platform_validation.py` 上传到同一目录，运行：

```bash
python -u run_platform_validation.py pressure45safe_plan.json > pressure45safe.log 2>&1
```

运行器记录当前案例、进程、文件摘要、完成指标和官方标签剔除信息。重新运行时先核对现有进程与文件摘要，再从完成记录继续。数值库使用一个线程，因子计算和官方评测分别计时。

下载状态文件后，将聚合结果归档到本地：

```powershell
python scripts/import_validation_state.py .playwright-cli/pressure45safe-20261023-d-state.json
```

2021 至 2025 年开发表的逐年查询已通过当前空间权限检查。公榜与私榜运行继续由平台注入阶段对应的 `bar1m` 表。

第二轮使用 `configs/microstructure_plan.json`、`configs/order_size_reverse_plan.json`，分别对应 F007/F008 的年度比较及 F011 的方向复现。将各计划、对应 Notebook 与运行器放在同一平台目录，按上述方式传入计划文件名。

第三轮将 C001/C002/C003、B005/F009/F010 Notebook 和四个计划上传到独立目录。组合计划单独运行，窗口计划使用顺序批处理：

```bash
python -u run_platform_validation.py rank_blend_plan.json > rank_blend.log 2>&1
python -u run_research_batch.py window_b005.json window_f009.json window_f010.json > window_batch.log 2>&1
```

批处理保留每个计划的退出状态与完成案例。覆盖率等确定性失败写入该计划的状态文件，然后继续其余独立窗口计划。下载各状态文件，逐个用 `scripts/import_validation_state.py` 导入，再生成比较记录：

```powershell
python scripts/summarize_round3.py
```

当前计划的源代码、配置和 SHA-256 清单保存在 `experiments/<计划编号>/source/`。恢复运行使用同一配置与 Notebook，改变定义时登记新的编号。

## 统计诊断与环境记录

将 `src/gifp_factor/statistics.py` 以 `factor_statistics.py` 文件名上传，与 `scripts/run_rank_ic_diagnostics.py`、`run_platform_validation.py`、B004/F007 Notebook 放在同一目录，运行：

```bash
python -u run_rank_ic_diagnostics.py > rank_ic.log 2>&1
python platform_environment.py
```

前一任务在平台内汇总原始 Rank IC 和分块置信区间，后一任务需要上传 `scripts/platform_environment.py`，输出当前依赖和资源记录。下载对应 JSON 后归档：

```powershell
python scripts/import_rank_ic_diagnostics.py .playwright-cli/rank-ic-diagnostics.json
```

统计诊断与官方风险中性化评测分别记录。公开评测对象的 docstring 为通用模块说明，组合构建与成本的详细口径继续向官方文档核对。

按日内时点诊断时，将 B004 Notebook、`run_intraday_diagnostics.py`、`run_platform_validation.py`、`intraday_diagnostics_plan.json` 和 `statistics.py` 上传到独立目录，后一个文件保存为 `factor_statistics.py`。运行：

```bash
python -u run_intraday_diagnostics.py > intraday.log 2>&1
```

任务保存每年的总体日均统计和 16 个时点的分块区间，使用精确进程创建时间防止重复运行。下载状态后核对输入摘要并生成诊断表与图：

```powershell
python scripts/import_intraday_diagnostics.py .playwright-cli/intraday-rank-ic-20261023-o-state.json
python scripts/build_intraday_report.py
```

## 数据与文件

当前空间可选择免费 4C/16G 和 8C/32G，首轮使用 4C/16G。2026-10-23 运行中发现压缩查询在转 Pandas 时出现 `ArrowTypeError: Converting unsigned dictionary indices to pandas not yet supported, index type: uint16`。项目对返回的聚合结果使用 `compression=False`，分钟聚合保留在 DAI 内执行。

当前工作室设置两小时自动休眠。倒计时提示延长时，确认后在运行时长菜单中选择时长；到期后重新进入工作室，检查原任务的实际进程与状态，再恢复未完成案例。

CPU 模型环境记录保存在 `experiments/preflight/ml-environment-20261023.json`。2026-10-23 当前资源已安装 scikit-learn 1.4.2、LightGBM 4.3.0、XGBoost 1.7.3，合成数据的 HistGradientBoostingRegressor 拟合检查通过。正式模型实验继续单独登记训练窗口、数据可得时间、参数和运行成本。

M001、M002 已在同一免费 4C/16G 环境完成两个月的模型训练和官方评测。每月使用约 60 万行成熟历史样本，两个案例的因子计算约 83 秒、62 秒。完整年度检查保存逐月训练计数与时间端点，运行方法见 [第八轮研究](EIGHTH_ROUND.md)。

检查多个明确指定的任务时，上传 `scripts/platform_jobs_status.py`，在平台终端运行：

```bash
python platform_jobs_status.py cpu-model-pure-20261023-y.state.json cpu-model-blend-20261023-z.state.json
```

`jobs_status.json` 按进程编号与创建时间核对每个任务，记录存活状态、CPU 时间和内存。恢复任务前先核对该记录及对应终端状态。

长区间诊断使用冻结 Notebook、`run_cpu_scope_diagnostics.py`、`run_platform_validation.py`、统计文件和固定配置。将 `src/gifp_factor/statistics.py` 保存为 `factor_statistics.py` 后上传，在 4C/16G 资源中依次运行：

```bash
python -u run_cpu_scope_diagnostics.py cpu_model_fullrange_plan.json > cpu_scope.log 2>&1
python -u run_cpu_scope_diagnostics.py cpu_model_fullrange_pure_plan.json > cpu_scope_pure.log 2>&1
```

每个任务先完成一次五年入口计算，再核对五个年度的覆盖、训练记录和官方指标，最后计算原始日均 Rank IC 的 5 日及 20 日分块区间。返回到本地后核对代码与计划摘要：

```powershell
python scripts/import_cpu_scope_diagnostics.py .playwright-cli/cpu-model-fullrange-20261023-ac-state.json
python scripts/build_cpu_scope_report.py
```

M002 的单次五年计算耗时 16.10 分钟，诊断进程峰值 RSS 为 13.04 GiB。完整记录见 [长区间诊断](CPU_SCOPE_DIAGNOSTICS.md)。

分钟行情在比赛空间内查询。当前本地开发使用合成数据验证计算和校验逻辑。向本地同步的是模板、代码、公开说明及获准分享的评测摘要。受限行情导出权限需由平台明确授权后执行。

## 提交和冻结

提交前运行完整 Notebook 和官方评测，确认所有截面的覆盖率、合法股票池与唯一键。每个包保留一个入口 Notebook。七组固定验证完成后，保存与评测文件字节一致的候选和记录：

```powershell
python scripts/freeze_submission.py --name B004 --experiment B004
```

第二轮版本通过计划编号和当次环境记录保存：

```powershell
python scripts/freeze_submission.py --name F007 --experiment F007 --plan microstructure-20261023-e --environment experiments/preflight/round2-environment.json
```

先将本地冻结目录中的 `factor.ipynb` 按实验编号命名并上传至 AIStudio 独立提交目录，核对文件摘要。比赛页点击“提交代码”，在工作空间文件树中选择对应 Notebook，填写描述并提交。记录平台提交编号、时间、状态和评分。私榜候选确认界面当前显示最多 2 个，确认前核对最新公告。

下一日优先批次已同步至工作空间 `submission_batch_20261024/`，包含 M002、M001、C004、F017、C001 五个独立 Notebook。云端文件逐份与本地冻结版本 SHA-256 一致，校验记录位于 `experiments/preflight/submission-batch-20261024.json`。在提交窗口展开该目录，逐次选择一个 Notebook。

2026-10-23 的提交接口返回每日最多 5 次。达到额度后，将已评测版本及摘要保存到提交队列，下一日先核对额度。C001、C003 的待提交目录见 `experiments/round3-submission-queue.json`。

候选确认后，将对应代码、参数、依赖和随机种子随同摘要固定保存。后续研究版本使用新的实验编号。

提交后从自己的提交记录下载 Notebook，并核对平台副本：

```powershell
python scripts/verify_submission_download.py F007 .playwright-cli/F007.ipynb
```

平台可能改变 JSON 序列化格式，核对结果同时保存文件摘要与完整 Notebook JSON 的比较结果。
