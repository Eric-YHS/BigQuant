# 严禁使用未来函数（Look-ahead / Causality Policy）

> 生效时间：2026-11-05 00:10 +0800
> 触发原因：用户明确指出「我们现在的提交用到了未来函数，你需要改一下，在本地文档写清楚严禁使用未来函数」。
> 本文件是**覆盖性硬规则**，优先级高于任何实验计划、排队候选、自动化指令和历史分数。

---

## 0. 一句话规则

**严禁使用未来函数。任何候选在提交前必须通过 `python scripts/audit_causality.py <notebook>`，
输出 `PASS` 才能进入上传/提交流程；`FAIL` 一律停止，不得提交、不得"先发了再说"、不得为了用完当日额度而放行。**

删除违规代码不等于合规：必须能证明**因果方向正确**，而不是仅仅把正则特征抹掉。审计器对这一点设了正向契约检查。

---

## 1. 什么叫未来函数

在时间戳 `t` 的截面上，`factor(date=t, instrument=i)` 只能依赖**在 `t` 时刻（含）已经产生并可获取**的信息。
任何下列情形都构成未来函数，无论它在离线回测里把分数抬得多高：

1. **时间错位的数据表映射**：把 `D+k` 产生的快照挂到截面 `D` 上使用（或等价地把 `D` 的快照挂到 `D-k`）。
2. **越过评估窗口上界的查询**：`hi = end_date + N days`，无论后续是否有 `shift` 把它截掉。读取未来行本身就是违规。
3. **前向标签当特征**：`return_rate` 是「下一交易日同分钟复权收益率」（见 `docs/sources/2026-10-23-data-page-original.txt`），
   `return_rate[D]` 在 `D+1` 15:00 才实现。把它不加正向滞后地用于 `D` 的因子即为未来函数。
4. **现场训练无标签成熟缓冲**：在提交 Notebook 里 `model.fit()`，训练标签的终点没有显式早于第一个预测截面。
   `return_rate` 的前向性使「训练区间终点 == 预测区间起点」必然泄漏第一个预测日。
5. **负向 shift / SQL `lead()` / 递减日索引**：`shift(-k)`、`lead(...)`、`days[i-k]` 把后面一行搬到前面。
6. **全样本统计量**：用整段（含未来）面板计算 mean/std/rank/分位阈值、用未来数据拟合的 neutralize 系数、
   用未来收益调参或选参。
7. **跨截面回填**：用 `t+1` 的因子/价格去修 `t` 的因子（`t ← t-1` 是合法的，`t ← t+1` 不是）。
8. **因子依赖请求上界**：同一个 `(date, instrument)` 在 `main(start, end_short)` 与
   `main(start, end_long)` 中必须逐位相同。延长 `end_date` 若改变了既有日期的取值，
   说明实现依赖请求窗口尾部。典型成因是把「数据查询返回的日期列表」当成交易日历，
   使末尾截面够不到 `d+RISK_LAG` 映射。这条由 `scripts/validate_candidate_runtime.py`
   的 `future` 模式实证检验，静态审计查不出来。

**合法且鼓励的**：`shift(x, +k)`（正 k = 取过去第 k 行）、日内前缀累计（09:31→当前槽）、
`1130 ← 1115` 这类**从过去槽回填当前槽**、因果 EWMA、只用同一时刻全部标的的截面标准化、
只用当日及以前交易日的滚动统计、以及**带明确成熟缓冲**的冻结模型。

### 关键口径

| 数据 | 含义 | 因果要求 |
| --- | --- | --- |
| `cpt_gifp_2026_bar1m` via `datasources["bar1m"]` | 分钟行情 | 只能取 `<= t` 的 bar；1130/1500 槽锚定到 `feature_end` 最后合法分钟 |
| `cpt_gifp_2026_instruments` | 历史时点股票池 | 必须 point-in-time，禁止用当前成分回溯 |
| `cpt_gifp_2026_exposure` | 风格/行业暴露快照 | 快照 `D` 只能用于 `D + RISK_LAG` 及以后的截面（`RISK_LAG=2` 个交易日） |
| `cpt_gifp_2026_return.return_rate` | **下一**交易日同分钟收益 | 禁止直接当特征；必须正向滞后，或仅用于冻结模型训练且标签终点早于预测起点 |

---

## 2. 本次查实的两处未来函数（W046 及其全部派生）

历史文档（`docs/DAILY_20261030.md`、`docs/FIFTEENTH_ROUND.md`）写的是「风险暴露滞后 2 个交易日，严格因果」，
但**代码实现方向写反了**。审计以代码为准，不以文档自述为准。

### 2.1 `BACKWARD_EXPOSURE_SHIFT`（cell 3，`_head_exposure`）

```python
# 违规（W011—W059 普遍存在）
days = np.sort(frame['day'].unique())
shift = {d: days[i - RISK_LAG] for i, d in enumerate(days) if i >= RISK_LAG}
frame['day'] = frame['day'].map(shift)
```

`d -> days[i-2]` 把**第 D 天收盘才产生的暴露**挂到 **D-2** 的截面上，
等价于「截面 D 使用了 D+2 的暴露」。`RISK_LAG=2` 本意是滞后，实现成了**前视**。

```python
# 修复（W060）
days = np.sort(frame['day'].unique())
shift = {d: days[i + RISK_LAG] for i, d in enumerate(days)
         if i + RISK_LAG < len(days)}
frame['day'] = frame['day'].map(shift)
```

`d -> days[i+2]`：快照 `D` 只服务 `D+2` 的截面，即截面 `S` 只看得到 `S-2` 的暴露。
暴露查询下界 `start - 60d` 已覆盖前两日，覆盖度不受影响；末尾两天的暴露因无映射被丢弃，属正常。

### 2.2 `FUTURE_QUERY_HI` / `END_DATE_PLUS_DAYS`（cell 4，`_tilt_vol`）

```python
# 违规
hi = pd.Timestamp(end_date) + pd.Timedelta(days=2)   # 查询越过评估窗口上界

# 修复（W060）
hi = pd.Timestamp(end_date)
```

`_tilt_vol` 的 `rolling(TILT_WINDOW).std().shift(TILT_LAG_DAYS)` 本身已有 2 日正向滞后：
截面 `S` 用到的最新输入是 `return_rate[S-2]`（在 `S-1` 15:00 实现），因果上是安全的。
**但查询本身多读了 `end_date+1/+2` 的未来行**，属于「读取未来数据」，一并收紧到 `end_date`。

### 2.3 第三类风险：`UNGUARDED_IN_NOTEBOOK_FIT`（W059）

W059 计划在提交时现训 `HistGradientBoostingRegressor`，训练区间直接取覆盖评估窗口的 `return_rate`，
没有 `LABEL_BUFFER_DAYS` / `label_realised` / `realised_on` 之类的标签成熟守卫。
由于 `return_rate` 是前向标签，训练末端的标签会跨越第一个预测截面 → 泄漏。**W059 禁止提交**，
若要复活该思路必须重写并显式加入成熟缓冲后再过审计。

### 2.4 已人工复核为因果、无需修改的部分

`shift(x, k)` 实现为 `out[k:] = x[:-k]`（正 k = 过去）；`tod_hist_mean` 取前 k 个交易日同槽；
`day_cummean` 是日内 cumsum 前缀；`prepare_slot_features` 的跨日收益用 `adjusted[:-lag]`；
`strict_slot_sql` 把 1130/1500 锚到 `feature_end`；cell 5 `1130 ← 1115`；cell 6 因果 EWMA；
`_head_residualise` 每个截面独立回归。以上均不含未来信息。
冻结模型（`YEAR_PARAMETERS` 年度快照、base64+zlib 树头）在提交时**不会重训**，其训练标签终点早于快照边界。

---

## 3. 提交前门禁（强制流程）

**双门禁：静态 PASS 与运行期 PASS 缺一不可。** W060 / W062 都是静态审计 PASS，
但都被运行期实证前视检验判 FAIL，足以说明只有静态规则不够。

```bash
# 1) 静态审计：必须 PASS（退出码 0）
python scripts/audit_causality.py submissions/<candidate>/<candidate>.ipynb

# 2) 全量静态审计（每次新增候选后跑一次，留档）
python scripts/audit_causality.py --json experiments/causality-audit-<YYYYMMDD>.json

# 3) 授权云端空间内运行期实证检验（脚本在 studio 的 ~/work 下执行）
python3 validate_candidate_runtime.py <candidate>.ipynb future <future>.json  # 必须 verdict=PASS
python3 validate_candidate_runtime.py <candidate>.ipynb short  <short>.json
python3 validate_candidate_runtime.py <candidate>.ipynb full   <full>.json

# 4) 两个 PASS 都拿到后才能进入：云端上传 -> 双 SHA 回读校验 -> 五年覆盖 / 三组边界请求 /
#    前缀与日内后缀 / 评分输入逐行一致性 / 缺失率·重复键·无穷值 / 输出三列 -> 官方提交
```

审计器规则（`scripts/audit_causality.py`）：

| 规则 | 级别 | 含义 |
| --- | --- | --- |
| `BACKWARD_EXPOSURE_SHIFT` | blocking | `days[i - RISK_LAG]` 方向反了 |
| `BACKWARD_DAY_INDEX` | blocking | 数字形式的递减日索引 |
| `FUTURE_QUERY_HI` / `END_DATE_PLUS_DAYS` | blocking | 查询上界越过 `end_date` |
| `NEGATIVE_SHIFT` / `SQL_LEAD` | blocking | 负 shift / `lead()` |
| `EXPOSURE_DIRECTION_NOT_CAUSAL` | blocking | 用了暴露表却**没有**正向 `days[i+RISK_LAG]` 契约（防"删掉就算修好"） |
| `FORWARD_LABEL_NO_LAG` | blocking | 用了 `return_rate` 却没有正向 `.shift(...)` |
| `UNGUARDED_IN_NOTEBOOK_FIT` | blocking | 现场 `model.fit()` 无标签成熟守卫 |
| `WHOLE_WINDOW_LABEL_QUERY` / `NEXT_DAY_LABEL_IN_USE` | info | 人工复核提示 |

审计器会先剥离 Python 注释（按 token 位置原地置空格，保留原始排版），
因此**在注释里描述违规模式不会被误判**；反过来也不能靠注释伪装合规。

判定原则：**审计器 PASS 是必要条件，不是充分条件**。任何新增数据源、新的跨表 join、
新的现场训练、新的"从表尾取最新"写法，都必须额外做一次人工因果复核并写进当日日志。

---

## 4. 封存清单（Quarantine）

2026-11-05 全量审计：`99` 个 prepared Notebook，`FAIL 50` / `PASS 49`。
原始报告：`experiments/causality-audit-20261105.json`。

**以下 W 系候选一律封存，禁止再提交、禁止作为新候选的派生源：**

```
W011 W012 W013 W014 W015 W016 W017 W018 W019 W020 W021 W022 W023 W024 W025
W026 W027 W028 W029 W030 W031 W032 W033 W035 W036 W037 W038 W039 W040 W041
W042 W043 W044 W045 W046 W047 W048 W049 W050 W051 W052 W053 W054 W055 W056
W057 W058 W059
```

**新增封存（静态 PASS 但运行期前视检验 FAIL 或父本 FAIL）：**

```
W060 W061 W062 W063
```

- 静态审计命中：`BACKWARD_EXPOSURE_SHIFT` 48 个、`FUTURE_QUERY_HI` 25 个、
  `EXPOSURE_DIRECTION_NOT_CAUSAL` 41 个、`UNGUARDED_IN_NOTEBOOK_FIT` 3 个
  （含 W059 与两个 `factor.ipynb`）。
- **W058 / W059 从 11-05 首发队列中永久移除**。W058 原计划「关掉行业中性化」，
  W059 原计划「提交时现训第二模型」；两者思路若要继续，必须**从 W064 重新派生**。
- W060（暴露方向 + 查询上界已修）与 W062（再加暴露日历修复）都通过静态审计，
  但运行期 `end_date` 延长检验各判 FAIL，唯一变化日 `2024-01-31`；
  W061 / W063 是它们的派生，一并封存。
- 冻结资产仍然不可修改。修复采取「从冻结源派生新候选」的方式（见 `scripts/fix_causality.py`），
  W046 及所有历史 Notebook / 证据文件保持原样。

### 对历史结论的影响（重要）

`docs/STATUS.md` 结论 1—45 与 11-04 之前所有官方分数（含队内最优 **W046 = 0.87930**、
榜首 0.99797）都是在**含未来函数**的代码上取得的：

- 这些分数**不能再作为"干净基线"**，也不能用来证明某条研究路线有效；
- 所有基于同快照差值的 A/B 结论（W055/W056/W057 的"零增益/负增益"等）在干净版本上需要**重新验证**；
- 排名目标（重回第一）不变，但必须先建立**无未来函数的新基线**，再在其上做增量；
- 严禁为了追回旧分数而把违规代码悄悄加回去。合规优先于分数。

---

## 5. 修复候选 W060

`submissions/W060-20261105-prepared/W060.ipynb`，由冻结的 W046 派生，未修改任何冻结源。

- 两处修复见 §2.1 / §2.2，逐单元 `compile` 通过；
- `file_sha256 b2d3868bf7d414fa3290a499e52c133663983b2cfa843948e9f2487113727982`；
- `code_sha256 0e2bf5386db66aa396c242468858ba7e15c944632d812706c799d51436d6a3f1`；
- 审计结论：**PASS**（`scripts/audit_causality.py`，2026-11-05）。
- **但运行期实证前视检验 FAIL**（`future` 模式，2026-11-05 00:36）：
  延长 `end_date` 改变了 1 个交易日共 3 136 行的因子值。根因见 §2.5。
  **W060 保留为证据，不得提交。**

### 5.1 W062：一次无效的边界修复（已封存，保留为反例）

`submissions/W062-20261105-prepared/W062.ipynb`，由冻结的 W060 派生
（`scripts/fix_boundary.py`），继承两处因果修复，另修第三个问题：

**§2.5 `EXPOSURE_CALENDAR_FROM_PREDICTION`（W060 残留）**

```python
# W060：交易日历只来自暴露查询返回的行；请求末尾那天在短窗口里没有被映射
days = np.sort(frame['day'].unique())
shift = {d: days[i + RISK_LAG] for i, d in enumerate(days)
         if i + RISK_LAG < len(days)}

# W062：日历 = 暴露快照日 ∪ 预测截面日（取自预测 frame，全部 <= end_date）
days = np.sort(np.unique(np.concatenate([
    np.asarray(frame['day'].unique(), dtype='datetime64[ns]'),
    np.asarray(trade_days, dtype='datetime64[ns]')])))
trade_days = np.sort(pd.to_datetime(frame['date']).dt.normalize().unique())
exposure = _head_exposure(lo, end, trade_days)
```

这样最后一个预测截面也能被 `d -> d+2` 映射命中，且**不读取任何未来行**：
所有预测日都在请求窗口内，映射到的暴露仍是 2 个交易日前的快照。
W062 `file_sha256 f3e0df4e…`、`code_sha256 d6aa30ed…`，静态审计 PASS。
**但运行期前视检验仍 FAIL，且逐位复现 W060 的失败数值**：唯一变化日期是
`2024-01-31`（短窗口最后一天，3136/3136 行全变）。说明真因不在暴露日历，
W062 的改动在行为上是空操作。**W062 及其派生 W063 一并封存，不得提交。**

### 5.2 W064：真正通过实证检验的干净基线（现行）

逐日诊断 + `TILT_DIAG hit` 对照锁定真因：

| 运行 | `end_date` | `TILT_DIAG hit` | 缺失交易日 |
| --- | --- | --- | --- |
| 短 | 2024-01-31 | 0.955 | 1 天（正好 2024-01-31） |
| 长 | 2024-03-29 | 0.983 | 1 天（正好 2024-03-29） |

`_tilt_vol` 的 `cpt_gifp_2026_return` 查询按日期上界过滤，拿不到窗口最后一天的
15:00 行；`rolling(TILT_WINDOW).std().shift(TILT_LAG_DAYS)` 没有载体行可落，
最后一天的倾斜权重被静默置 1。延长 `end_date` 后那一天的倾斜又被「补上」，
于是同一个 `(date, instrument)` 的因子值随请求上界改变。

`scripts/fix_tilt_carrier.py` 从冻结 W062 派生 W064：对收益表中缺失的**尾部预测日**
补 NaN 载体行，再做 rolling/shift。

```python
last_day = daily['day'].max()
extra = sorted({d for d in predict_days if d > last_day})
carriers = pd.MultiIndex.from_product(
    [daily['instrument'].unique(), pd.DatetimeIndex(extra)],
    names=['instrument', 'day']).to_frame(index=False)
carriers['return_rate'] = np.nan          # 载体不携带任何收益信息
daily = pd.concat([daily, carriers], ignore_index=True).sort_values(['instrument','day'])
daily['tilt_vol'] = (daily.groupby('instrument')['return_rate']
                     .transform(lambda x: x.rolling(5, min_periods=3).std().shift(2)))
```

`tilt_vol[t] = rolling_std[t-2]` 从不读取 `return_rate[t]`；所有载体日都 ≤ `end_date`，
不查询未来行、不消费前向标签。W064 `file_sha256 0c77de4b…`、
`code_sha256 cc05e671…`，静态审计 PASS。

**2026-11-05 01:07 云端验证结论：W064 实证前视检验 `PASS`。**
短窗口 68 992 行 / 长窗口 181 728 行，重叠 68 992 行 `max_abs_diff 0.0`、
`changed_rows_gt_tol 0`、`changed_dates []`、`corr 1.0`；三组边界请求三例
`all_checks_pass: true`。`TILT_DIAG hit` 由 W060 短窗口 0.955 变为 **1.000**。
W064 因此是项目**第一个同时通过静态审计与运行期前视检验的干净候选**，
证据见 `experiments/w064-runtime-future-20261105.json` 与
`experiments/w064-runtime-short-20261105.json`。

允许的后续派生（仍须逐个过双门禁）：

- `W065 = W064 + RISK_INDUSTRY=False`（承接原 W058 的研究问题）；
- 任何新候选必须以 **W064 或更新的「静态审计 PASS + 运行期前视检验 PASS」候选**为父本，
  不得回到 W046/W058/W059/W060/W061/W062/W063。
  **静态 PASS 与运行期 PASS 必须同时具备**——W060/W062 都是静态 PASS 但运行期 FAIL。

---

## 6. 自动化与留痕

- 所有一次性自动化在 2026-11-05 00:05 前已 `PAUSED`；恢复/新建前必须把
  「**双门禁**：① `python scripts/audit_causality.py <notebook>` 得 `PASS`；
  ② 授权云端空间 `python3 validate_candidate_runtime.py <notebook> future <report>.json`
  得 `verdict: PASS`；任一 FAIL 立即停止、不得提交」写进自动化 prompt。
- 每次提交的 `experiments/<candidate>-public-submission.json` 必须同时记录
  `causal_audit: PASS`（含审计命令与观测时间）与 `lookahead_test: PASS`
  （含报告路径、`changed_rows_gt_tol: 0`、`max_abs_diff`）；缺任一项视为证据不全。
- 本规则同时适用于本地离线实验：离线脚本若构造了含未来信息的"改进"，
  不得据此生成提交候选。
