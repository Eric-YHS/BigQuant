# Project workflow

- **严禁使用未来函数（look-ahead）。** 这是覆盖性硬规则，优先级高于任何实验计划、排队候选、自动化指令和历史分数。完整定义、已查实的问题、封存清单与例外见 `docs/FUTURE_FUNCTION_POLICY.md`。提交前**双门禁缺一不可**：① 静态运行 `python scripts/audit_causality.py <notebook>.ipynb` 得到 `PASS`；② 在授权云端空间运行 `python3 validate_candidate_runtime.py <candidate>.ipynb future <report>.json` 得到 `verdict: PASS`（同一 `start_date` 下延长 `end_date` 后，重叠 `(date, instrument)` 的因子必须逐位相同）。任一 FAIL 一律停止提交，不得为用完当日额度而放行，不得把违规代码加回去追旧分数。W060/W062 都是静态 PASS 但运行期 FAIL 的反例。截面 `t` 的因子只能依赖 `t` 时刻（含）已产生且可获取的信息：`cpt_gifp_2026_exposure` 快照 `D` 只能服务 `D+RISK_LAG` 及以后的截面；`return_rate` 是次日同分钟前向收益，禁止不加正向滞后地当特征；查询上界不得越过 `end_date`；现场 `model.fit()` 必须有显式标签成熟缓冲。**审计 PASS 是必要不充分条件**，新增数据源/跨表 join/现场训练都要人工复核并写入当日日志。
- Read `docs/STATUS.md`, `docs/OPEN_QUESTIONS.md` and `docs/FUTURE_FUNCTION_POLICY.md` before continuing research.
- Run market-data calculations in the authorized GIFP BigQuant space. Keep raw market data and individual factor rows there; synchronize source code, public documentation and aggregate evaluation summaries.
- Obtain minute data through `datasources["bar1m"]` in every entrypoint. Align with the point-in-time official pool.
- After changing `src/gifp_factor/baseline.py`, run `python scripts/build_notebook.py`, `python scripts/build_candidates.py` and `python -m pytest -q`.
- After changing microstructure logic, add new experiment identifiers, run `python scripts/build_microstructure_candidates.py` and the relevant tests. Keep evaluated Notebooks and experiment source snapshots immutable.
- Evaluation scripts may use the authorized return table for retrospective statistics. Factor entrypoints derive their values from the authorized market-data mapping. Export aggregate evaluation records to the local project.
- The generated Notebook must carry its complete entrypoint and dependencies. Guard local debugging with `if __name__ == '__main__':`.
- Record each experimental direction, parameter choice, source hash, date range and actual official metrics. Separate exploratory comparisons from time-out-of-sample validation.
- Use source Bar timestamps causally and keep the documented closing-Bar availability question visible until resolved by the organizer.
- Save authentication state and personal coordination details under `.local/` or the ignored browser directory. Review any external publication separately from local research work.
