# 协作研究

在各自分支开发，通过 Pull Request 合并研究代码和评测记录。已评测的 Notebook 与实验源代码快照按版本保存，修改公式、参数或权重时使用新编号。

## 上传团队最佳因子

```powershell
git clone https://github.com/Eric-YHS/BigQuant.git
cd BigQuant
git switch -c factor/team-best
```

在 `team_factors/<因子名称>/` 中保存以下文件：

| 文件 | 内容 |
| --- | --- |
| `factor.ipynb` | 官网提交的原始 Notebook，保留完整入口和固定参数 |
| `README.md` | 金融逻辑、计算公式、依赖版本、运行方法和信息可用时间 |
| `evaluation.json` | 实际提交编号、评分观察时间、公榜分数和五项指标 |
| 依赖脚本与配置 | Notebook 运行时引用的文件 |

成绩记录示例：

```json
{
  "submission_id": null,
  "observed_at": null,
  "public_score": null,
  "metrics": {
    "ic_mean": null,
    "ic_ir": null,
    "sharpe_ratio": null,
    "turnover": null,
    "max_drawdown": null
  }
}
```

将已知值填入对应字段，观察时间使用带时区的 ISO 8601 格式。公榜分数会随有效提交的百分位变化，每次更新另记观察时间。

```powershell
git add team_factors
git commit -m "Add team factor and official evaluation"
git push -u origin factor/team-best
```

在 GitHub 创建 Pull Request，说明因子名称、官方提交编号和公榜分数。收到版本后，统一登记实验编号、计算文件摘要，并与现有基准比较。

## 本地检查与平台复现

```powershell
python -m pip install -e '.[dev]'
python -m pytest -q
```

将独立 Notebook 上传至 GIFP 比赛空间，在授权数据上调用 `main(datasources, start_date, end_date)`。分钟行情通过 `datasources["bar1m"]` 读取，输出为 `date`、`instrument`、`factor` 三列，并按历史时点对齐股票池。

行情、标签和逐股因子在比赛空间计算。共享仓库同步源码、固定配置、覆盖统计与聚合评测指标。账号凭据、登录状态及个人协作笔记保存在本地 `.local/` 目录。

正式提交前比较候选与当时基准的五项指标，再安排当天的提交机会。提交后保存平台编号、Notebook 摘要与下载副本核对结果。
