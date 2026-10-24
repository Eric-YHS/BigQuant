# 分时点历史参数

`parameters.json` 由 `scripts/train_slot_prefix_models.py` 在 GIFP 比赛空间生成，训练计划为 `configs/slot_prefix_fit_plan.json`。每组参数在 1 月 1 日封存，训练起点及收益终点早于封存时刻。预测月份选择不晚于当月月初的最近一组参数。

用下列命令生成带完整入口及内嵌参数的 M007、M008 Notebook：

```powershell
python scripts/build_year_candidate.py parameters/slot_year/parameters.json
```

生成器核对冻结父版本的特征顺序与源代码摘要，按实验编号保存候选。训练聚合证据见 `experiments/slot-prefix-fit-20261024-ak/training.json`；因子定义与验证流程见 [第十轮研究](../../docs/TENTH_ROUND.md)。
