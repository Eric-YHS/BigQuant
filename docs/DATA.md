# 数据与时间口径

来源：2026-10-23 用户提供的比赛数据页，原文位于 `sources/2026-10-23-data-page-original.txt`。数据说明链接：[分钟行情](https://gifp.bigquant.com/data/datasources/cpt_gifp_2026_stock_bar1m)、[历史股票池](https://gifp.bigquant.com/data/datasources/cpt_gifp_2026_instruments)。

## 数据表

| 表 | 频率 | 用途 |
| --- | --- | --- |
| `cpt_gifp_2026_stock_bar1m` | 1 分钟 | 行情、成交与盘口；评测通过 `datasources["bar1m"]` 指向当阶段表 |
| `cpt_gifp_2026_instruments` | 15 分钟 | 各时点实际有效的历史成分股 |
| `cpt_gifp_2026_exposure` | 日 | BARRA 风格、行业和评测辅助信息；可得时间须逐项核对 |
| `cpt_gifp_2026_return` | 15 分钟 | 官方收益标签与终点信息，用于授权评测 |

## 行情字段

主键 `date + instrument`。`date` 为 Bar 结束时刻；`instrument` 为股票代码，`instrument_id` 为 int16 整数 ID。

| 字段 | 类型 | 含义 |
| --- | --- | --- |
| `adjust_factor` | float32 | 当日累计后复权因子 |
| `pre_close` | float32 | 前一交易日收盘 |
| `open, high, low, close` | float32 | 分钟成交价格 |
| `volume, deal_number` | int64 | 分钟成交量、成交笔数 |
| `amount` | float64 | 分钟成交额 |
| `ask_priceN, bid_priceN` | float32 | 各档委托价 |
| `ask_volumeN, bid_volumeN` | int64 | 各档委托量 |
| `ask_num_ordersN, bid_num_ordersN` | int32 | 各档委托笔数 |

成交统计来自累计快照差分后的分钟汇总；盘口为分钟最后快照。0 价量可能表示不存在的档位，应在构造因子时明确有效盘口条件。当前授权 schema 已核对十档字段：B004 读取前三档，深层因子和 M005—M008 使用相应的十档盘口统计。

## 采样与聚合

每天 16 个合法截面：

```text
09:45 10:00 10:15 10:30 10:45 11:00 11:15 11:30
13:15 13:30 13:45 14:00 14:15 14:30 14:45 15:00
```

连续竞价源快照 `[HH:MM:00, HH:MM+1:00)` 标记为下一分钟的结束时间。首个因子窗口使用 `09:30 < date <= 09:45`，午后使用 `13:00 < date <= 13:15`。集合竞价与午休先筛除，再按右闭 15 分钟窗口聚合；09:45 本身归 09:45，09:46 归 10:00。

官方示例表达式：

```sql
time_bucket(INTERVAL '15 minutes', date - INTERVAL '1 microsecond')
    + INTERVAL '15 minutes'
```

数据页说明 15:00 Bar 可接收 `[14:59:00,15:01:00)` 快照，上午结束也允许接收晚到快照。B004、F006 从输入中排除 11:30 和 15:00 两条源 Bar，继续按此前已可用的分钟生成对应输出。其他历史研究版本按当时的 Bar 时间口径保存。官方可用时间约定继续核对，详见 [需确认事项](OPEN_QUESTIONS.md)。

## 股票池与标签

股票池表包含 `date, instrument, name`，按因子时间和股票代码精确连接。校验覆盖率时以完整股票池左连接结果，才能发现整个截面消失。

标签从 t 日采样时点到下一实际交易日同一时点：

```text
return_rate = future_close * future_adjust_factor / (close * adjust_factor) - 1
```

下一交易日按全市场日历确定，跨周末和节假日；单股停牌时按原终点核对记录。任一端无有效分钟价或复权因子即缺失。标签表另有 `future_date, future_close, future_adjust_factor`。

日频暴露包含 `SIZE, BETA, MOMENTUM, RESVOL, SIZENL, BTOP, LIQUIDTY, EARNYILD, GROWTH, LEVERAGE` 和行业哑变量，以及 `float_market_cap, weights, ret` 等辅助字段。盘中使用前要核对发布时间。当前基线使用盘口字段，风险中性化由平台评测模块完成。
