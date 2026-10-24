"""Build a research draft from completed official aggregate results and diagnostics."""

import csv
import hashlib
import html
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, PageBreak, Image


ROOT = Path(__file__).resolve().parents[1]
PLAN = "pressure45safe-20261023-d"
INK, TEAL, ORANGE = "#172D4A", "#147D87", "#D27B31"


def build():
    result_path = ROOT / f"experiments/{PLAN}/results.json"
    results = json.loads(result_path.read_text(encoding="utf-8"))
    if results["status"] != "complete" or len(results["completed"]) != 14:
        raise ValueError("Complete all 14 predeclared strict-availability cases before generating the report")
    cases = {item["case_id"]: item for item in results["completed"]}
    diagnostics = json.loads((ROOT / f"experiments/{PLAN}/candidate_diagnostics.json").read_text(encoding="utf-8"))
    if diagnostics.get("status") != "complete":
        raise ValueError("Finish candidate diagnostics before generating the report")
    for item in cases.values():
        path = ROOT / f"notebooks/candidates/{item['experiment']}/factor.ipynb"
        if hashlib.sha256(path.read_bytes()).hexdigest() != item["notebook_sha256"]:
            raise ValueError("Report source Notebook differs from the evaluated artifact")
    output = ROOT / "output/pdf"
    output.mkdir(parents=True, exist_ok=True)
    figures = output / "figures"
    figures.mkdir(exist_ok=True)
    font_manager.fontManager.addfont("C:/Windows/Fonts/simhei.ttf")
    plt.rcParams.update({"font.family": "SimHei", "axes.unicode_minus": False, "axes.spines.top": False,
                         "axes.spines.right": False, "axes.labelcolor": INK, "text.color": INK,
                         "xtick.color": INK, "ytick.color": INK, "savefig.dpi": 180})
    labels = ["2021", "2022", "2023", "2024探索", "2024验证", "2024留出", "2025留出"]
    tags = ["Y2021", "Y2022", "Y2023", "DEV", "VAL", "HOLDOUT24", "HOLDOUT25"]
    for metric, title in (("ic_mean", "官方 IC 均值"), ("turnover", "官方换手率"), ("max_drawdown", "官方最大回撤")):
        figure, axis = plt.subplots(figsize=(8.5, 3.5), layout="constrained")
        positions = list(range(len(tags)))
        for offset, experiment, color in ((-0.18, "B004", INK), (0.18, "F006", TEAL)):
            values = [cases[f"{experiment}-{tag}"]["metrics"][metric] for tag in tags]
            axis.bar([x + offset for x in positions], values, width=0.34, color=color, label=experiment)
        axis.axhline(0, color="#AAAAAA", linewidth=0.7)
        axis.set_xticks(positions, labels, fontsize=9)
        axis.set_title(title, loc="left", fontsize=13, pad=14)
        axis.grid(axis="y", alpha=0.15)
        axis.set_axisbelow(True)
        axis.legend(frameon=False)
        figure.savefig(figures / f"{metric}.png")
        plt.close(figure)
    pdfmetrics.registerFont(TTFont("Song", "C:/Windows/Fonts/simsun.ttc", subfontIndex=0))
    pdfmetrics.registerFont(TTFont("Hei", "C:/Windows/Fonts/simhei.ttf"))
    body = ParagraphStyle("Body", fontName="Song", fontSize=10.2, leading=18, textColor=colors.HexColor(INK), spaceAfter=11, wordWrap="CJK")
    small = ParagraphStyle("Small", parent=body, fontSize=8.2, leading=13, spaceAfter=6)
    title_style = ParagraphStyle("Title", parent=body, fontName="Hei", fontSize=22, leading=31, spaceAfter=23)
    heading_style = ParagraphStyle("Heading", parent=body, fontName="Hei", fontSize=16, leading=23, spaceAfter=20)
    table_style = ParagraphStyle("Table", parent=small, fontSize=8.3, leading=13, spaceAfter=0)
    pages, story, markdown = [], [], ["# 订单簿压力的跨周期收益预测\n\n研究稿，2026-10-23。\n"]

    def paragraph(text, style=body):
        return Paragraph(html.escape(text).replace("\n", "<br/>"), style)

    def table(headers, rows, widths=None):
        cells = [[paragraph(str(value), table_style) for value in row] for row in [headers, *rows]]
        obj = Table(cells, colWidths=widths, repeatRows=1, hAlign="LEFT")
        obj.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#E9F0F5")),
                                 ("VALIGN", (0, 0), (-1, -1), "TOP"), ("TOPPADDING", (0, 0), (-1, -1), 7),
                                 ("BOTTOMPADDING", (0, 0), (-1, -1), 7), ("LINEBELOW", (0, 0), (-1, 0), .6, colors.HexColor(TEAL)),
                                 ("LINEBELOW", (0, 1), (-1, -1), .3, colors.HexColor("#DDE4EB"))]))
        return obj

    def page(title, paragraphs=(), tables=(), charts=(), cover=False):
        if story:
            story.append(PageBreak())
        story.append(paragraph(title, title_style if cover else heading_style))
        markdown.append(f"\n## {title}\n")
        for text in paragraphs:
            story.append(paragraph(text))
            markdown.append(text + "\n")
        for headers, rows, widths in tables:
            story.append(Spacer(1, 5))
            story.append(table(headers, rows, widths))
            story.append(Spacer(1, 12))
            markdown.extend(["| " + " | ".join(map(str, headers)) + " |", "| " + " | ".join("---" for _ in headers) + " |"])
            markdown.extend("| " + " | ".join(map(str, row)) + " |" for row in rows)
        for chart in charts:
            story.append(Image(str(figures / chart), width=480, height=198))
            story.append(Spacer(1, 10))
        pages.append(title)

    def metric_rows(tag):
        return [[experiment, f"{cases[f'{experiment}-{tag}']['metrics']['ic_mean']:.5f}",
                 f"{cases[f'{experiment}-{tag}']['metrics']['ic_ir']:.4f}",
                 f"{cases[f'{experiment}-{tag}']['metrics']['sharpe_ratio']:.3f}",
                 f"{cases[f'{experiment}-{tag}']['metrics']['turnover']:.3f}",
                 f"{cases[f'{experiment}-{tag}']['metrics']['max_drawdown']:.3f}"] for experiment in ("B004", "F006")]

    final_b, final_f = cases["B004-HOLDOUT25"]["metrics"], cases["F006-HOLDOUT25"]["metrics"]
    public_b = json.loads((ROOT / "experiments/B004-public-submission.json").read_text(encoding="utf-8"))
    final_assessment = (
        "2025 年首轮两个候选的 IC 均值均为负，开发段的正向表现未延续到该留出段。当前方案作为研究与提交流程基线，后续研究继续检验跨年份有效性。"
        if final_b['ic_mean'] < 0 and final_f['ic_mean'] < 0 else
        "各候选的有效性结合下述分年结果、换手和回撤综合判断。"
    )
    page("订单簿压力的\n跨周期收益预测", [
        "智量未来高校 AI 量化投资挑战赛\n沪深 300 历史成分股 · 15 分钟因子\n研究稿 · 2026 年 10 月 23 日",
        "摘要：本研究使用比赛授权的一分钟行情和盘口，比较订单簿反向压力与近深档位分歧对下一交易日同一分钟复权收益的预测能力。因子先在 15 分钟窗口内聚合，再组合最近三个时间窗口，形成最多 45 分钟的压力状态。",
        f"严格时间口径下，2025 年留出段 B004 的官方 IC 均值为 {final_b['ic_mean']:.5f}，F006 为 {final_f['ic_mean']:.5f}。正文按开发、验证、历史稳定性与留出区间分别呈现结果，并保留标签缺失、收盘 Bar 可用时间和重叠持有期的影响。",
        final_assessment,
        "关键词：订单簿失衡；历史成分股；因果聚合；中性化；时间验证。"], cover=True)
    page("01 研究任务与数据", [
        "预测起点为每个合法 15 分钟采样时点，收益终点为下一实际交易日的相同时刻。不同采样时点的收益区间彼此重叠。比赛评分对原始因子进行统一处理，并对风险暴露与平台本地因子库回归，使用残差评价新增预测能力。",
        "分钟表的授权可见范围经日期过滤查询覆盖 2021 至 2025 年。股票池逐时点匹配历史成分股，每个完整截面包含 300 只股票。所有行情计算保留在 GIFP 空间，本地保存代码和聚合评测结果。"], tables=[(
            ["数据对象", "内容与使用方式"], [["bar1m 逻辑源", "一分钟价格、成交与十档盘口；运行时由平台映射物理表"],
            ["历史股票池", "date、instrument 精确匹配当时成分"], ["收益标签", "由 gifp_eval.v1 在授权评测中使用"],
            ["风险暴露", "由官方评测实施风格与行业处理"]], [105, 375])])
    page("02 金融逻辑与相关研究", [
        "买卖队列的相对大小刻画给定报价处可见的供需。近端档位与较深档位反映的报价意愿可能不同：最优档位更接近即时成交，较深档位包含距离当前价格较远的流动性。两者的差异提供盘口形状信息。",
        "Gould 与 Bonart 研究队列失衡对下一次中间价方向的预测。本文目标跨越至下一交易日，因此短时正向价格压力可以与随后回落并存；反向压力属于需要由跨时间样本检验的假设。来源：https://arxiv.org/abs/1512.03492",
        "Cont、Kukanov 与 Stoikov 讨论订单簿事件、供需不平衡与短时价格影响。本文使用分钟末盘口快照的存量失衡；事件级新增、撤单和成交过程的分解需要逐事件数据。来源：https://arxiv.org/abs/1011.6402",
        "本研究的解释假设是：临时队列压力和报价层次分歧可能包含库存调整、流动性需求及短时价格反应的信息。该解释与因子预测结果分别检验，回测相关性本身不能证明某一种交易机制。"])
    page("03 因子公式", [
        "对有效分钟 m，定义 k 档队列失衡 I_k(m) = (B_k(m)-A_k(m))/(B_k(m)+A_k(m))。其中 B_k、A_k 分别是前 k 档委托量之和。最优双边报价有效、卖价不低于买价，最优双边委托量大于零，其余使用档位量非负。",
        "先计算 Q_k(s)：在 (s-15分钟, s] 中，对有效分钟的 I_k 求均值，至少需要 5 个有效分钟。计算 D(s) 时，对同样的有效分钟求 I_1-I_3 的均值。",
        "在 t、t-15分钟、t-30分钟三个合法截面中，对已有的 Q_3 或 D 求均值。得到的状态分别记为 P_3(t) 和 P_D(t)。B004(t) = -P_3(t)，F006(t) = P_D(t)。",
        "每个有效的 15 分钟窗口权重相同。窗口内数据不足时，该窗口不参加状态均值；整个 45 分钟范围没有有效信息时，因子保持缺失。该定义在所有日期统一使用。"], tables=[(
            ["参数", "固定设置"], [["采样频率", "15 分钟，每天 16 个截面"], ["盘口档位", "一档与三档"],
            ["状态窗口", "当前及此前两个 15 分钟窗口"], ["分钟门槛", "每个基本窗口至少 5 个有效分钟"]], [130, 350])])
    page("04 时间对齐与信息边界", [
        "分钟时间戳表示 Bar 结束时刻。使用右闭聚合：09:45 的记录归入 09:45，09:46 归入 10:00。源数据先筛选连续竞价时段，排除集合竞价与午休，再对齐官方历史股票池。",
        "三个窗口通过以时间为基准的过去 30 分钟 RANGE 组合。午休和隔夜时间间隔超过该范围，因此下午开盘和次日开盘自动重置可用历史。若评测从日中开始，先读取当日此前分钟与截面，再在最后裁剪输出。",
        "数据字典允许 11:30 与 15:00 Bar 接纳标记时刻之后的快照。严格版本从输入中排除这两条 Bar，继续生成对应的因子截面。这样，收盘截面使用截止时点之前已有的分钟信息。",
        "所有窗口只向过去展开。局部日期请求、完整月份计算和未来记录扰动纳入测试；修改未来分钟或两个收盘 Bar 时，此前结果与严格版本输出保持一致。"], tables=[(
            ["环节", "处理"], [["交易分钟", "有效报价与委托量筛选"], ["15 分钟", "右闭窗口均值与样本门槛"],
            ["45 分钟状态", "仅当前及过去时间窗口"], ["输出", "历史股票池、唯一键、有限数值和覆盖率"]], [130, 350])])
    page("05 实验设计与选择过程", [
        "首先使用 2024 年 1 至 2 月开发数据比较三档失衡、压力持续性、档位分歧和反向基线。原始买压方向为负，反向基线进入后续研究。随后在 3 至 6 月评估原始两个候选。",
        "跨年份检查揭示 2022 年 11 月 16 日两个截面的盘口覆盖不足。原始 15 分钟方案在这些截面仅保留 123/300 个股票值，触发覆盖率错误。研究据此引入统一的 45 分钟压力状态，并检查换手变化。",
        "严格收盘信息政策依据数据字典固定。相应 B004、F006 的公式、方向和采样规则在最终评估计划中写入文件摘要。2024 年 3 至 6 月属于已接触旧方案结果的扩展验证；2024 下半年与 2025 年用于冻结公式后的留出评估。"], tables=[(
            ["角色", "因子时点范围"], [["开发", "2024-01-01 至 2024-02-29"], ["扩展验证", "2024-03-04 至 2024-06-28"],
            ["历史稳定性", "2021、2022、2023 各年度"], ["留出一", "2024-07-02 至 2024-12-30"], ["留出二", "2025-01-02 至 2025-12-30"]], [110, 370])])
    page("06 开发段与模型比较", [
        "开发段用于比较研究假设和实施细节。原始 15 分钟反向基线 B002 的 IC 均值约为 0.01655，换手约为 0.642；初始档位分歧 F002 的 IC 约为 0.00960，换手约为 0.754。",
        "下面列示严格 45 分钟方案在相同开发日期上的官方结果。窗口延长改变了研究信号本身，也改善了临时数据空洞期间可使用的历史信息。评估新增预测能力时，以平台中性化后的原始指标为依据。"], tables=[(
            ["因子", "IC", "IC IR", "夏普", "换手", "回撤"], metric_rows("DEV"), [65, 83, 83, 83, 83, 83])], charts=["turnover.png"])
    page("07 时间验证与留出结果", [
        "下表与图形给出冻结公式的阶段结果。各阶段的样本日数与市场环境不同，应同时比较方向、稳定性、换手和回撤。官方指标的年化与组合构建细节继续以赛事评测程序为准。"], tables=[(
            ["区间", "因子", "IC", "IC IR", "夏普", "换手"],
            [[tag, *row[:5]] for tag in ("VAL", "HOLDOUT24", "HOLDOUT25") for row in metric_rows(tag)], [72, 58, 88, 88, 88, 86])], charts=["ic_mean.png"])
    page("08 历史稳定性", [
        "历史稳定性检查用于观察不同年份的表现。原始档位分歧在 2021 年出现负 IC，说明在单一区间观察到的正向效果需要更广的样本检验。严格窗口版本在这些年份的结果如下。",
        "年度结果按当年因子起点划分，末尾标签可能延伸至下一实际交易日。年度稳定性检查与预先隔开的时间留出具有不同研究角色，应分别解释。"], tables=[(
            ["年份", "因子", "IC", "IC IR", "夏普", "回撤"],
            [[year, row[0], row[1], row[2], row[3], row[5]] for year in ("2021", "2022", "2023") for row in metric_rows("Y" + year)], [72, 58, 88, 88, 88, 86])], charts=["max_drawdown.png"])
    total_exclusions = sum(x.get("sections", 0) for item in cases.values() for x in item.get("evaluation_exclusions", []))
    page("09 覆盖率与数据质量", [
        "完整股票池左连接因子结果，使整个截面消失也能被发现。输出逐截面核对缺失率至多 40%，并检查时间、股票范围、重复键和有限数值。数据空洞使用既定过去状态定义处理，输出不依据特定问题日期设分支。",
        "原版在 2022 年两个截面的失败被保存在研究记录中。45 分钟状态在完整评估中继续接受同一覆盖率门槛；只有实际经过 main() 校验的区间才登记为成功。",
        f"官方评测还会因收益标签或股票池平均收益不足而剔除截面。当前 14 个评估案例累计报告的剔除截面数为 {total_exclusions}，同一日期可能在不同候选案例重复计数。逐案例日期清单随 results.json 保存。因子输入覆盖与标签可评价覆盖分别核查。",
        "盘口为零可能表示档位不存在或数据不完整。本文对最优双边盘口设置有效性条件，对较深档位采用非负条件；选择结果的解释需考虑停牌、涨跌停和流动性差异。",
        "两因子的原始截面 Pearson 相关系数均值在各年约为 0.64 至 0.68，说明共享较多盘口信息。该相关性在官方中性化之前计算；候选之间的增量能力仍需结合中性化后结果判断。"], tables=[(
            ["年份", "配对截面数", "最低配对股票数", "平均相关系数"],
            [[item["year"], item["sections"], item["min_paired_rows"], f"{item['pearson_mean']:.4f}"] for item in diagnostics["years"]],
            [80, 120, 140, 140])])
    max_rss = max(item["process_rss_mb"] for item in cases.values())
    elapsed = sum(item["compute_seconds"] + item["evaluation_seconds"] for item in cases.values())
    page("10 计算效率与复现", [
        "SQL 执行分钟筛选、盘口计算、窗口聚合与历史股票池连接，Python 接收 15 分钟结果。按月计算，每个分区读取当日必要历史，窗口在午休和隔夜自动重置，分区之间保持同一因果定义。",
        "运行环境为 GIFP 免费 4 核 / 16 GiB。将数值库线程限制为 1，可减少大量小型截面回归的线程开销。线程设置与评测版本随记录保存；不同数值设置可能在接近的排名值处造成细微 IC 差异。",
        f"14 个案例累计记录的因子计算和官方评估时间约为 {elapsed/60:.1f} 分钟，案例结束时进程 RSS 的最大记录值为 {max_rss:.1f} MiB。这些是本次进程观测，峰值与共享数据引擎资源另行统计。"], tables=[(
            ["组件", "版本或设置"], [["Python / Pandas / NumPy", "3.11.8 / 2.2.1 / 1.26.4"], ["PyArrow", "13.0.0"],
            ["官方评测", "gifp_eval.v1"], ["查询返回", "compression=False，规避 uint16 字典索引转换错误"],
            ["随机性", "因子为确定性计算，版本使用 SHA-256 对应"]], [150, 330])])
    page("11 局限与后续检验", [
        "市场机制：队列压力和未来收益之间的关系受到成交、撤单、隐藏流动性、交易制度和市场状态共同影响。分钟末快照只观测其中一部分，金融解释应与可观测证据相匹配。",
        "统计推断：16 个日内采样点对应的次日收益区间高度重叠。IC 均值、IC IR 和官方组合夏普不能替代独立样本置信区间；进一步推断应按交易日分块，并结合官方可导出的聚合序列计算。",
        "执行与成本：因子研究使用跨截面组合指标。转化为实际持仓时，需要核对持有期重叠、再平衡、交易费、冲击与成交可得性，按统一组合构建口径重新分析。",
        "研究选择：方向与窗口的选择过程已登记。新增参数或新的因子应使用新的实验编号，并保留选择前后的结果。最终候选在比赛私榜数据上重跑，按赛事冻结约束保存代码、依赖与参数。"])
    page("12 研究结论与资料", [
        f"严格版本的 2025 年留出评估显示：B004 的 IC 为 {final_b['ic_mean']:.5f}、换手为 {final_b['turnover']:.3f}；F006 的 IC 为 {final_f['ic_mean']:.5f}、换手为 {final_f['turnover']:.3f}。候选选择需结合正文的跨年份表现、回撤、覆盖率和私榜正式评测。",
        final_assessment,
        f"B004 首次公榜的 IC 为 0.0156，IC IR 为 0.2859。换手为 0.314，最大回撤为 0.1451，多空夏普为 19.4459。以上数值取自页面显示精度。最新归档综合分为 {public_b['displayed_public_score']:.5f}，随着有效提交和百分位排名变化继续记录。",
        "研究过程由资料归档、金融假设、SQL 实现、因果边界测试、独立 Notebook 复现、跨时间评测和版本冻结组成。原始失败结果与修订方案一并留存，支持解释每一步选择。",
        "AI 辅助用于资料整理、代码草拟、边界测试、实验组织和报告生成。参赛成员负责复核数据权限、公式、代码、研究选择和实证结论，并能说明每项处理的依据。",
        "参考文献：\nGould, M. D. & Bonart, J. Queue Imbalance as a One-Tick-Ahead Price Predictor in a Limit Order Book. arXiv:1512.03492.\nCont, R., Kukanov, A. & Stoikov, S. The Price Impact of Order Book Events. arXiv:1011.6402；Journal of Financial Econometrics, 2014, 12(1), 47-88.",
        "赛事与复现来源：https://bigquant.com/square/competition/92662faf-b674-4bfd-84b9-1940cc7a532c\n本地结果：experiments/pressure45safe-20261023-d/results.json\n入口 Notebook：notebooks/candidates/B004/ 与 F006/。"])

    round2_paths = [ROOT / f"experiments/{plan}/results.json" for plan in
                    ("microstructure-20261023-e", "order-size-reverse-20261023-g", "rank-ic-20261023-f")]
    if all(path.exists() for path in round2_paths):
        study, reverse, inference_results = [json.loads(path.read_text(encoding="utf-8")) for path in round2_paths]
        if all(result["status"] == "complete" for result in (study, reverse, inference_results)):
            newer = {item["case_id"]: item for result in (study, reverse) for item in result["completed"]}
            for item in newer.values():
                path = ROOT / f"notebooks/candidates/{item['experiment']}/factor.ipynb"
                if hashlib.sha256(path.read_bytes()).hexdigest() != item["notebook_sha256"]:
                    raise ValueError("Second-round Notebook fingerprint mismatch")
            inferred = {(item["experiment"], item["year"]): item["inference"] for item in inference_results["years"]}
            raw = inferred[("F007", 2025)]
            lo, hi = raw["bootstrap_ci95"]
            public_rows = []
            for experiment in ("B004", "F007", "F011"):
                path = ROOT / f"experiments/{experiment}-public-submission.json"
                if path.exists():
                    record = json.loads(path.read_text(encoding="utf-8"))
                    metric = record.get("metrics", {}).get("ic_mean")
                    score = record.get("displayed_public_score")
                    public_rows.append([experiment, f"{metric:.4f}" if metric is not None else "评估中",
                                        f"{score:.5f}" if score is not None and score >= 0 else "评分中"])
            page("13 第二轮比较与统计复核", [
                "F007 对最优报价条件下的相邻分钟队列变化压力取反，并以双边平均深度归一化。F011 对前三档平均每笔委托量失衡取反，其方向依据 2021 年开发结果固定。二者沿用严格时间政策与三个窗口状态。",
                "两者五年官方 IC 均为正。F007 年度换手约为 0.51 至 0.53，F011 约为 0.32 至 0.34；F011 早期年度回撤较大，2025 年夏普仍为负。2024、2025 年已被先前研究观察，本轮按复用研究比较解释。",
                f"单独计算原始 Rank IC 后，按有效交易日均值实施五日分块自助法，共 2,000 次。F007 的 2024 年原始均值为 {inferred[('F007', 2024)]['mean_daily_rank_ic']:.5f}；2025 年为 {raw['mean_daily_rank_ic']:.5f}，95% 区间 [{lo:.5f}, {hi:.5f}]。原始与官方中性化口径分别报告。"], tables=[(
                    ["年份", "F007 IC", "F007 夏普", "F011 IC", "F011 夏普"],
                    [[year, f"{newer[f'F007-Y{year}']['metrics']['ic_mean']:.5f}",
                      f"{newer[f'F007-Y{year}']['metrics']['sharpe_ratio']:.2f}",
                      f"{newer[f'F011-Y{year}']['metrics']['ic_mean']:.5f}",
                      f"{newer[f'F011-Y{year}']['metrics']['sharpe_ratio']:.2f}"] for year in range(2021, 2026)],
                    [72, 102, 102, 102, 102]),
                    (["公榜提交", "页面 IC", "综合分"], public_rows, [130, 175, 175])])

    round3_path = ROOT / "experiments/round3-summary.json"
    if round3_path.exists():
        third = json.loads(round3_path.read_text(encoding="utf-8"))
        if third.get("finished"):
            third_cases = {item["case_id"]: item for plan in third["plans"] for item in plan["completed"]}
            for item in third_cases.values():
                path = ROOT / f"notebooks/candidates/{item['experiment']}/factor.ipynb"
                if hashlib.sha256(path.read_bytes()).hexdigest() != item["notebook_sha256"]:
                    raise ValueError("Third-round Notebook fingerprint mismatch")
            names = ["B005", "F009", "F010", "C001", "C002", "C003"]
            fourth_path = ROOT / 'experiments/round4-summary.json'
            fourth = json.loads(fourth_path.read_text(encoding='utf-8')) if fourth_path.exists() else {}
            if fourth.get('finished'):
                for plan in fourth['plans']:
                    for item in plan['completed']:
                        path = ROOT / f"notebooks/candidates/{item['experiment']}/factor.ipynb"
                        if hashlib.sha256(path.read_bytes()).hexdigest() != item['notebook_sha256']:
                            raise ValueError('Fourth-round Notebook fingerprint mismatch')
                        third_cases[item['case_id']] = item
                names = ['B005', 'F010', 'C001', 'C003', 'F012', 'F013']
            later = []
            for number in (5, 6, 7):
                path = ROOT / f'experiments/round{number}-summary.json'
                later.append(json.loads(path.read_text(encoding='utf-8')) if path.exists() else {})
            latest_complete = all(item.get('finished') for item in later)
            if latest_complete:
                for summary in later:
                    for plan in summary['plans']:
                        for item in plan['completed']:
                            path = ROOT / f"notebooks/candidates/{item['experiment']}/factor.ipynb"
                            if hashlib.sha256(path.read_bytes()).hexdigest() != item['notebook_sha256']:
                                raise ValueError('Later-round Notebook fingerprint mismatch')
                            third_cases[item['case_id']] = item
                names = ['B005', 'C001', 'C003', 'F012', 'F017', 'C004']
            eighth_path = ROOT / 'experiments/round8-summary.json'
            comparison_path = ROOT / 'experiments/cpu-annual-comparison.json'
            eighth = json.loads(eighth_path.read_text(encoding='utf-8')) if eighth_path.exists() else {}
            comparison = json.loads(comparison_path.read_text(encoding='utf-8')) if comparison_path.exists() else {}
            cpu_complete = latest_complete and eighth.get('finished') and comparison.get('finished')
            if cpu_complete:
                from import_validation_state import check_cpu_months
                names = ['B004', 'F017', 'C004', 'M001', 'M002']
                for name, annual_cases in comparison['annual'].items():
                    for year, item in annual_cases.items():
                        path = ROOT / f"notebooks/candidates/{name}/factor.ipynb"
                        if hashlib.sha256(path.read_bytes()).hexdigest() != item['notebook_sha256']:
                            raise ValueError('CPU annual comparison fingerprint mismatch')
                        check_cpu_months(item)
                        third_cases[f'{name}-Y{year}'] = item
            annual = []
            for year in range(2021, 2026):
                row = [year]
                for name in names:
                    item = third_cases.get(f"{name}-Y{year}")
                    row.append(f"{item['metrics']['ic_mean']:.5f}" if item else "覆盖失败" if year == 2022 else "停止评测")
                annual.append(row)
            public_rows = []
            for name in (["B004", "B005", "F010"] if latest_complete else ["B004", *names]):
                path = ROOT / f"experiments/{name}-public-submission.json"
                if path.exists():
                    item = json.loads(path.read_text(encoding="utf-8"))
                    score = item.get("displayed_public_score")
                    public_rows.append([name, f"{score:.5f}" if score is not None and score >= 0 else "评分中"])
            response_note = ("F012 对压力同向确认的中间价变动乘以截在 1 的压力强度后取反；F013 对报价不变时的三档失衡取反。两者在运行前固定为 45 分钟状态。F012 五年 IC 均为正，2025 年回撤为 0.369、换手为 0.507。" if fourth.get('finished') else "")
            pending = 'C001、C003 与第四轮 F012' if fourth.get('finished') else 'C001、C003'
            latest_paragraphs = [
                "第三轮比较等权截面排名组合与 15、90 分钟状态窗口，第四轮比较价格响应与静态盘口。F009 的两个截面覆盖率为 123/300，触发缺失门槛，其失败记录与其余结果共同保存。",
                "第五轮比较第四至十档压力及远近压力差。先根据 2021、2022 年结果登记正向版本，再检查后三年。F017 的五年 IC 均为正；2025 年 IC 为 0.01042、最大回撤为 0.212。",
                "第六轮以过去 20 个市场交易日的同时点均值调节价差或成交额。F018 的 2025 年 IC 为 -0.00071，F019 的 2023 年 IC 为负，两者保留为研究比较。",
                "第七轮 C004 将 B004 与 F017 的当时截面排名等权组合。表中各年均为已观察数据上的复用研究比较；新公式和参数在各自运行前登记。",
                f"目标为官方公榜综合分至少 0.90；B004 最新归档为 {public_b['displayed_public_score']:.5f}。C001、C003、F012、F017 和 C004 已保存年度结果，正式提交按每天 5 次额度安排。公榜核对与年度比较分别记录。",
            ]
            if cpu_complete:
                last_pure = comparison['annual']['M001']['2025']['metrics']
                last_blend = comparison['annual']['M002']['2025']['metrics']
                latest_paragraphs = [
                    "第三至七轮比较报价变化、状态窗口、截面组合、深层压力和流动性条件。F017 与 C004 的五年 IC 均为正。表中各年已由此前研究观察，按复用研究比较解释。",
                    "第八轮以盘口、价差、成交额、价格响应等十项特征，按月拟合 50 棵浅层梯度提升树。历史窗口为月初之前 127 个市场交易日，至少需要 5 万行、20 个起点交易日。",
                    "目标由授权行情的历史复权价格推导，训练起点及下一交易日标签终点均早于拟合月。M001 输出模型预测排名；M002 将基础反向压力排名与模型排名按 75%/25% 合成。特征排除两个收盘源 Bar。",
                    f"独立复现的五项官方指标与月度训练记录完全一致。2025 年 M001 IC 为 {last_pure['ic_mean']:.5f}，M002 IC 为 {last_blend['ic_mean']:.5f}、换手为 {last_blend['turnover']:.3f}、最大回撤为 {last_blend['max_drawdown']:.3f}。",
                    f"目标为官方公榜综合分至少 0.90，B004 最新归档为 {public_b['displayed_public_score']:.5f}。完整年度结果与模型版本已保存，按每日 5 次额度安排正式公榜核对。训练时间与各年风险指标见本地逐项记录。",
                ]
            previous_paragraphs = [
                "第三轮在运行前固定三个截面排名等权组合：C001 为 B004+F007，C002 为 B004+F011，C003 为三者组合。排名在当时股票截面内计算。状态窗口另比较 B005 的 90 分钟、F009 的 15 分钟及 F010 的 90 分钟。",
                "2021-2025 年均已被此前研究观察，本轮作为复用研究比较。F009 在 2022 年两个截面仅覆盖 123/300，触发 40% 缺失门槛后停止，其余计划继续完成。",
                *([response_note] if response_note else []),
                f"B005 的年度换手约为 0.23-0.25，2025 年 IC 仍略负。{pending} 保存后等待下一日提交额度。下表公榜分随有效提交的百分位变化，按最后归档观测列示。",
                "F010 的五年年度 IC 均为正，公榜夏普却为 -1.5444、最大回撤为 0.6194。C003 的 2025 年回撤为 0.313、换手为 0.439。年度方向、区间表现、换手与组合风险结合分析。"]
            page("14 CPU 学习与候选比较" if cpu_complete else "14 后续研究与候选比较" if latest_complete else "14 窗口、组合与报价响应",
                 latest_paragraphs if latest_complete else previous_paragraphs, tables=[
                    (["年份 / IC", *names], annual, [64]+[416/len(names)]*len(names)),
                    (["已提交版本", "归档公榜分"], public_rows, [190, 290])])

    def decorate(canvas, document):
        canvas.saveState()
        width, height = A4
        canvas.setStrokeColor(colors.HexColor(TEAL))
        canvas.setLineWidth(1.2)
        canvas.line(52, height - 40, width - 52, height - 40)
        canvas.setFont("Hei", 8)
        canvas.setFillColor(colors.HexColor(INK))
        canvas.drawString(52, height - 31, "订单簿压力与跨周期收益预测")
        canvas.setFont("Song", 8)
        canvas.drawString(52, 29, "研究稿 | 2026-10-23 | GIFP 2026")
        canvas.drawRightString(width - 52, 29, f"{document.page} / {len(pages)}")
        canvas.restoreState()

    target = output / "gifp-factor-research-draft.pdf"
    document = SimpleDocTemplate(str(target), pagesize=A4, leftMargin=54, rightMargin=54,
                                 topMargin=65, bottomMargin=54, title="订单簿压力的跨周期收益预测", author="研究团队")
    document.build(story, onFirstPage=decorate, onLaterPages=decorate)
    (ROOT / "docs/RESEARCH_REPORT.md").write_text("\n".join(markdown) + "\n", encoding="utf-8")
    print(json.dumps({"pdf": str(target), "intended_pages": len(pages)}, ensure_ascii=False))


if __name__ == "__main__":
    build()
