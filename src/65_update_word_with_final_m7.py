"""Update the manuscript DOCX for the final paper-facing M7 model.

The final M7 is defined as the annual-smoothed ray-traced dynamic hypergraph
with one heating-sensitive winter-solar time group:
``heating_solar_south_top30``. This script updates the model-comparison method,
result paragraphs, captions, model table, and Figure 3-3 in the latest DOCX.
"""

from __future__ import annotations

import shutil
import csv
from pathlib import Path

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml.ns import qn
from docx.shared import Cm


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DOC_DIR = PROJECT_ROOT.parent / "output" / "doc"
FIG_PATH = PROJECT_ROOT / "outputs" / "figures" / "nature_surrogate_combined_comparison.png"
SUMMARY_CSV = PROJECT_ROOT / "outputs" / "tables" / "representative_model_comparison_summary_table.csv"
OUT_DOC = DOC_DIR / "动态超图植物配置优化_论文框架与方法结果_完整图文更新_最终M7更新.docx"


def latest_source_doc() -> Path:
    docs = [
        path
        for path in DOC_DIR.glob("*.docx")
        if "M0-M8" in path.name and "模型命名更新" in path.name and not path.name.startswith("~$")
    ]
    if not docs:
        docs = [path for path in DOC_DIR.glob("*.docx") if not path.name.startswith("~$")]
    if not docs:
        raise FileNotFoundError(f"No DOCX files found in {DOC_DIR}")
    return max(docs, key=lambda path: path.stat().st_mtime)


def set_font(run) -> None:
    run.font.name = "Times New Roman"
    run._element.rPr.rFonts.set(qn("w:eastAsia"), "宋体")


def set_paragraph_text(paragraph, text: str) -> None:
    paragraph.clear()
    run = paragraph.add_run(text)
    set_font(run)


def stats() -> dict[str, dict[str, float]]:
    out: dict[str, dict[str, float]] = {}
    with SUMMARY_CSV.open("r", encoding="utf-8-sig", newline="") as handle:
        for row in csv.DictReader(handle):
            model_id = row["model_id"]
            out[model_id] = {
                "cooling": float(row["Cooling"]),
                "heating": float(row["Heating"]),
                "total": float(row["Total HVAC"]),
                "peak": float(row["Peak cooling"]),
                "pareto": float(row["pareto_f1_mean"]),
                "pareto_std": float(row["pareto_f1_std"]),
                "rep_total": float(row["rmse_total_hvac_mean"]),
                "rep_peak": float(row["rmse_peak_cooling_mean"]),
                "rep_heating": float(row["rmse_heating_mean"]),
            }
    return out


def fmt(value: float) -> str:
    return f"{value:.3f}"


def delete_table_row(table, row_index: int) -> None:
    row = table.rows[row_index]
    row._tr.getparent().remove(row._tr)


def update_model_table(doc: Document) -> None:
    rows = [
        ("Layout baseline", "M0", "Conventional layout descriptors", "Basic literature-style baseline using tree counts and layout labels"),
        ("Layout baseline", "M1", "Geometry-enhanced layout descriptors", "Tests layout geometry, corner effects, entropy and simple solar-potential indices"),
        ("Site-specific baseline", "M2", "Fixed candidate-position encoding", "Strong but non-transferable 0/1 encoding of the 68 candidate tree positions"),
        ("Hypergraph ablation", "M3", "Static hypergraph descriptors", "Tests tree-window/facade-zone relations without time-group dynamics"),
        ("Hypergraph ablation", "M4", "Dynamic hypergraph descriptors", "Tests time-group hypergraph weights without explicit layout geometry"),
        ("Low-cost hypergraph", "M5", "Geometric-potential dynamic hypergraph", "Low-cost dynamic hypergraph using geometry-potential weights; no ray tracing"),
        ("Ray-traced hypergraph", "M6", "Representative ray-traced dynamic hypergraph", "Uses representative-time ray tracing with layout attributes"),
        ("Proposed model", "M7", "Annual-smoothed ray-traced dynamic hypergraph", "Uses annual-smoothed ray tracing plus a heating-sensitive south-window winter-solar group"),
    ]
    for table in doc.tables:
        if not table.rows:
            continue
        header = [cell.text.strip() for cell in table.rows[0].cells]
        if header[:4] != ["Group", "Model", "Feature representation", "Purpose"]:
            continue
        while len(table.rows) > len(rows) + 1:
            delete_table_row(table, len(table.rows) - 1)
        for row_index, values in enumerate(rows, start=1):
            for col_index, value in enumerate(values):
                cell = table.cell(row_index, col_index)
                cell.text = value
                for paragraph in cell.paragraphs:
                    for run in paragraph.runs:
                        set_font(run)
        return
    raise RuntimeError("Could not find model-comparison table.")


def replacement_paragraphs(s: dict[str, dict[str, float]]) -> dict[int, str]:
    m0, m1, m5, m6, m7 = s["M0"], s["M1"], s["M5"], s["M6"], s["M7"]
    return {
        7: (
            "本文的创新点可概括为三点。第一，构建 tree-window/facade-zone-time 动态超图，将树木遮阳、围护结构受照、热区响应和时间组联系在同一关系结构中。"
            "第二，通过 annual-smoothed ray tracing 将树冠透射率、窗户 SHGC、太阳方向、热区映射和窗面采样遮挡关系合成为物理含义更清楚的超边权重；"
            "同时加入一个采暖敏感的冬季南向太阳时段组，用于表达冬季有用太阳得热损失。第三，建立从 EnergyPlus 样本生成、动态超图代理模型、候选池筛选到 EnergyPlus 复算验证的完整优化链条。"
        ),
        43: (
            "每个布局样本被表示为一张动态超图。节点包括 68 个候选树木节点、窗户节点、4 个立面节点、15 个热区节点和时间组节点。"
            "时间组不是逐时节点，而是根据建筑能耗机理聚合为六类：cooling_occupied_solar、heating_occupied_solar、transition_occupied_solar、annual_occupied_solar、peak_cooling_top5 和 heating_solar_south_top30。"
        ),
        44: (
            "核心动态超边写作 e={tree_i, window_j/facade_k, zone_m, time_g}，表示某棵树在某一时间组内通过遮挡特定窗户或立面影响某个热区。"
            "本文保留低成本和物理显式两类权重表达用于比较。低成本表达为 geometric-potential dynamic hypergraph，即根据窗面积、距离衰减、横向对齐、竖向可达性、方位-时间因子、树冠透射率和 SHGC 估计潜在遮阳强度，对应 M5。"
            "物理显式表达为 ray-traced dynamic hypergraph，即在代表太阳时段计算太阳方向，将窗户离散为采样点，并从窗面沿太阳方向追踪射线，判断射线是否被双交叉椭圆树冠截获。"
        ),
        45: (
            "最终主模型 M7 采用 annual-smoothed ray-traced dynamic hypergraph 表示。基础时间组覆盖冷负荷季、采暖季、过渡季、全年占用有太阳时段和无树基准冷负荷最高前 5% 有太阳时段。"
            "在此基础上，模型进一步加入 heating_solar_south_top30 时间组。该组由 11-3 月工作日 7:00-18:00、太阳高度角大于 0、无树基准模型存在采暖负荷且南向窗可利用太阳得热位于前 30% 的小时构成。"
            "该组只改变时间筛选，不改变 ray tracing 权重公式。"
        ),
        46: (
            "所有 M7 时间组采用统一的权重算法。对每个布局、代表时间、窗面采样点和太阳射线，同时测试所有被选中的树；若同一条射线被 n 棵树截获，则综合遮挡率写为 1-tau^n。"
            "其中每棵树在该射线上最多计数一次，即使双交叉椭圆树冠被穿过两个面也仍按一棵树处理。遮阳权重进一步乘以窗面 beam solar、窗户 SHGC 和该 month-hour bin 所代表的实际小时数，随后按 total、facade 和 zone group 聚合为 abs、available 和 ratio 三类特征。"
        ),
        47: (
            "这一设定使 M7 保持方法简洁：采暖敏感时间组用于识别冬季南向有用太阳得热最可能被树木削弱的时段，但不引入额外的 heating-load 加权公式。"
            "因此，M7 的改进来自更有物理针对性的时间组定义，而不是为某一个目标定制新的权重规则。全年逐时 ray tracing 和更完整的墙面遮阳并集仍可作为后续扩展，而不是本文主模型的必要条件。"
        ),
        52: (
            "为避免模型编号含义混淆，本文将代理模型比较组织为五类：布局基线、场地绑定基线、超图消融、低成本超图和 ray-traced 超图。"
            "M0 和 M1 分别代表常规布局统计和几何增强布局统计；M2 使用 68 个候选树位的 0/1 编码，作为强场地绑定基线；M3 和 M4 分别为静态与动态超图消融；"
            "M5 为 geometric-potential dynamic hypergraph，M6 为 representative ray-traced dynamic hypergraph，M7 为本文最终提出的 annual-smoothed ray-traced dynamic hypergraph。"
        ),
        56: (
            "优化阶段不直接穷举 EnergyPlus，而是生成更大的候选池并由 M7 代理模型快速预测。候选池包含 5040 个合法布局，仍按树木数量、方位模式、距离模式和重复抽样生成。"
            "优化目标包括最小化年总 HVAC 负荷变化率、最小化峰值冷负荷变化率，并在成本感知分析中把树木数量 N 作为成本目标或约束。"
        ),
        57: (
            "M7 代理筛选得到固定 N Pareto 布局和跨 N 的成本感知 Pareto 布局。随后选择代表角色进行 EnergyPlus 全年复算，代表角色包括全年总能耗最优、峰值冷负荷最优、采暖保护型、综合平衡型、少树高效型和单位树木削峰效率较高的方案。"
        ),
        59: (
            "为了检验 M7 动态超图代理模型在几何变化和窗墙比变化下的稳健性，本文在主情景之外增加两个外推验证。第一个是窗位扰动测试，第二个是 WWR 敏感性分析。"
            "二者均保留南京气象文件、围护结构热工参数、运行日程、热区划分、候选树位和树冠参数，只改变与窗户相关的几何条件。"
        ),
        60: (
            "窗位扰动测试以 WWR=40% 的基准模型为源情景。扰动时保持各立面总 WWR 不变，仅改变离散竖向窗条在立面上的水平位置。"
            "扰动后重新计算窗户与树位之间的 ray-traced 动态超图权重，并将源情景训练得到的 M7 模型直接用于预测扰动情景。"
        ),
        77: (
            "这些相关性说明，累计几何潜力权重能够捕捉主要能耗机制，但它仍然属于低成本近似。因此，本文进一步引入 ray tracing 动态超图权重，用代表时间组的太阳方向和窗面采样点判断树冠是否真正截获射线。"
            "更重要的是，低成本权重和 ray tracing 权重都保持同一超图结构，即把“哪棵树、在哪个时间组、遮挡哪个窗户或立面、影响哪个热区”组织成可解释的高阶关系。"
        ),
        79: (
            "图 3-3 比较了主要输入表示。M5 是 geometric-potential dynamic hypergraph，M6 是 representative ray-traced dynamic hypergraph，M7 是最终 annual-smoothed ray-traced dynamic hypergraph。"
            f"以年总 HVAC 为例，M0 的测试 RMSE 为 {fmt(m0['total'])} 个百分点，M1 降至 {fmt(m1['total'])}，M5 降至 {fmt(m5['total'])}，M7 进一步降至 {fmt(m7['total'])}。"
            f"峰值冷负荷方面，M0 的 RMSE 为 {fmt(m0['peak'])}，M5 为 {fmt(m5['peak'])}，M7 降至 {fmt(m7['peak'])}。"
        ),
        80: (
            "从误差结构看，M7 在年冷负荷、年总 HVAC 和峰值冷负荷上取得最低固定测试 RMSE，分别为 "
            f"{fmt(m7['cooling'])}、{fmt(m7['total'])} 和 {fmt(m7['peak'])} 个百分点。"
            f"采暖负荷在固定测试拆分中 M6 更低，但 30 次重复拆分中 M7 的采暖 RMSE 均值为 {fmt(m7['rep_heating'])}，低于 M6 的 {fmt(m6['rep_heating'])}。"
            "这说明加入 annual-smoothed 时间组和 heating_solar_south_top30 后，模型对采暖侧响应的平均稳定性有所改善。"
        ),
        81: (
            "固定点位编码 M2 是一个必要但不可迁移的强基线。它直接把 68 个候选点的 0/1 状态输入模型，相当于让模型记住当前场地的点位经验。"
            "在候选点数量、建筑尺寸、窗户分布和气候文件都不变时，它可以表现很好；但一旦改变点间距、建筑尺寸、WWR、窗户位置或气候城市，原来的 68 维位置含义就会失效。"
            "相比之下，M7 的输入是由树冠、太阳射线、窗户、热区和时间组计算出来的关系权重。"
        ),
        82: (
            "单次测试拆分会受到 Pareto 边界样本数量和位置的影响，因此本文最终采用 30 次重复分层拆分评价 Pareto 集一致性。"
            f"在该口径下，M0 的 Pareto F1 为 {fmt(m0['pareto'])}±{fmt(m0['pareto_std'])}，M1 为 {fmt(m1['pareto'])}±{fmt(m1['pareto_std'])}，M5 为 {fmt(m5['pareto'])}±{fmt(m5['pareto_std'])}，M6 为 {fmt(m6['pareto'])}±{fmt(m6['pareto_std'])}，M7 最高，为 {fmt(m7['pareto'])}±{fmt(m7['pareto_std'])}。"
            "这说明最终 ray-traced 动态超图在优化候选筛选上最稳定。"
        ),
        84: (
            "图 3-3 代理模型比较。a 为四个目标的测试 RMSE；b 为 M0、M5 和 M7 的总 HVAC 预测散点；c 为 Top-10 排序一致性；d 为 30 次重复分层拆分得到的 Pareto F1 均值和标准差；e-f 为学习曲线。"
            "M7 在年冷负荷、年总 HVAC、峰值冷负荷和重复拆分 Pareto F1 上表现最好，并在采暖负荷平均误差上保持稳定。综合预测精度、优化筛选稳定性、物理可解释性和可扩展性，本文将 M7 作为主代理模型。"
        ),
        86: (
            "基于 M7 代理模型的候选池筛选结果显示，若只追求年总 HVAC 或峰值冷负荷降低，Pareto 前沿会自然偏向树木数量较多的布局。"
            "这是合理的，因为更多树木通常带来更大的夏季遮阳面积；但从规划设计角度看，树木数量也代表成本、维护和场地占用。因此本文同时保留固定 N Pareto 分析和跨 N 成本感知 Pareto 分析。"
        ),
        87: (
            "候选池筛选不是在已跑 EnergyPlus 的样本中简单挑最优，而是把训练好的 M7 代理模型用于一个更大的合法布局集合。"
            "每个候选布局都先经过树间距、禁植点、方位模式和距离模式检查，再计算 M7 动态超图特征。这样做可以避免优化结果被训练样本的有限组合锁死，并让代理模型真正承担快速搜索的作用。"
        ),
        90: "图 3-4 基于 M7 代理模型筛选得到的优化候选池与 Pareto 结构。",
        94: "图 3-5 M7 代理优化代表方案的 EnergyPlus 复算验证。预测值与复算值高度接近，说明 ray-traced 动态超图代理模型可用于筛选高性能布局；热区结果显示，不同立面和楼层的冷负荷响应存在明显差异。",
        101: (
            "热区级解释的目的，是把“某个布局为什么有效”从整栋建筑指标拆解到具体的 tree-window-zone-time 路径。这里的解释不是对代理模型进行黑箱特征重要性排序，而是直接使用 M7 的 ray-traced 动态超边权重："
            "先在同一窗面采样射线上合成多棵树的遮挡，再把权重映射到对应热区，并按布局、热区和时间组聚合。这样可以同时回答三个问题：哪些热区获得了主要遮阳收益，哪些时间组贡献最大，以及哪些具体树位构成了主导路径。"
        ),
        102: (
            "这里的“路径”需要与传统单因素敏感性区分开来。传统特征通常只能说某个布局有多少棵西侧树、平均距离是多少，但不能说明这些树具体服务于哪个窗户和哪个热区。"
            "M7 的热区解释从窗面采样点出发，先判断某一太阳方向下哪些树真正截获射线，再把该射线对应到窗户所在的外围热区。"
        ),
        103: (
            "在关键树位解释时，本文采用“重叠权重等分归因”。也就是说，M7 的真实输入首先是布局层面的重叠遮阳权重；如果某条射线同时被多棵树遮挡，该射线的重叠修正权重先作为一个整体计算，然后为了展示具体树位贡献，再在命中该射线的树之间等分。"
            "这种归因只用于解释和制图，不会改变 M7 代理模型的输入。"
        ),
        104: (
            "图 3-7a 给出六类关键布局的热区冷却权重分布，图 3-7b 给出同一批布局的 EnergyPlus 热区冷负荷降低。两者在空间模式上基本一致：西向底层和中层通常具有最高响应，东向底层和中层次之，南向底层在部分方案中也有明显变化。"
            "所有外围热区样本合并后，M7 冷却权重与热区冷负荷降低具有较高相关性，说明动态超边权重能够捕捉主要冷负荷遮阳机制。"
        ),
        105: (
            "从图 3-7a 可以看出，M7 权重并不是均匀分散到所有热区，而是集中在少数外围热区上。西向底层和中层的权重最高，主要对应夏季下午和峰值冷负荷时段的低角度西晒；东向热区的权重更多来自上午或占用时段的太阳辐射；南向底层在部分布局中也有贡献，但它同时可能带来冬季太阳得热损失。"
        ),
        106: (
            "图 3-7a 和图 3-7b 之间不完全一致的区域同样有解释价值。例如部分顶层热区存在一定冷负荷降低，但直接 ray-traced 窗口遮阳权重接近零。这说明热区响应还包含相邻围护结构传热、室内热平衡和系统层面的间接影响。"
            "换言之，当前 M7 超图首先解释的是直接 tree-window-zone-time 遮阳通道，而不是把所有热传递再分配效应都归入同一权重。"
        ),
        107: (
            "图 3-7d 进一步把这种关系拆到热区层面。直接遮阳权重对西向底层和中层、南向底层以及东向中低层热区的解释力较强，而北向热区和若干顶层热区的直接遮阳权重变化较小。"
            "这一结果界定了 M7 的解释边界：它最擅长解释直接太阳遮挡主导的外围热区，对间接热传递响应则需要后续加入墙面遮阳、热区耦合或逐时热平衡特征。"
        ),
        111: (
            "图 3-7 热区级 M7 动态超图解释。a 为六类关键布局的 ray-traced 冷却路径权重占比；b 为相同布局的 EnergyPlus 热区冷负荷降低；c 为全部样本的热区冷却权重与热区冷负荷降低关系；"
            "d 为各外围热区中直接遮阳权重对冷负荷响应的解释力；e 为全年总 HVAC 最优方案中的主要 zone-time 路径；f 为关键布局中 Top-k 归因路径的累积权重贡献。该图表明，动态超图不仅能预测整栋能耗，也能把优化结果追溯到具体热区、时间组和高阶遮阳路径。"
        ),
        114: (
            "表 3-2 的关键归因路径进一步说明，贡献最大的路径主要由西侧近距离树位构成，尤其是夏季下午对西向底层热区的遮挡。这里的树位贡献是在 M7 重叠修正权重基础上做等分归因，而不是把单棵树遮阳简单相加。"
            "与此同时，南侧树位在采暖季白天和冬季晴天也出现在较高权重路径中，这解释了为什么高遮阳布局虽然降低冷负荷和峰值负荷，但通常伴随一定采暖负荷增加。"
        ),
        118: (
            "M7 源模型在扰动窗位情景下不重新训练，也不进行目标情景校准，只重建动态超图后直接预测。EnergyPlus 复算结果表明，对于只改变窗位而不改变 WWR 的情景，动态超图重建能够提供稳定的迁移预测。"
        ),
        122: (
            "WWR 敏感性分析用于检验窗户面积变化后 M7 的迁移能力。与窗位扰动不同，WWR 改变不仅调整 tree-window 几何关系，还改变窗户面积和太阳得热总量，因此会改变无树基准负荷和植物遮阳收益的尺度。"
        ),
        123: (
            "在两个目标情景中，本文均重新生成窗户并重建 ray-traced 动态超图。直接迁移可以保持基本排序能力，但由于窗户面积和太阳得热尺度发生变化，目标情景中存在系统偏差。"
            "少样本校准后，总 HVAC 预测误差明显降低，说明 M7 的关系表示可迁移，但负荷尺度变化仍需要少量目标情景样本校正。"
        ),
        128: (
            "目前结果已经形成从 EnergyPlus 批量模拟、M7 代理预测、优化复算、热区级超图解释到外推情景验证的完整链条。"
            "第一，EnergyPlus 批量样本已经形成稳定的能耗响应规律：增加树木数量通常增强冷负荷和峰值冷负荷降低，但也提高采暖惩罚；近距离布局比远距离布局更有效，角部和东西向树位具有较强的高阶耦合意义。"
            "第二，动态超图权重与物理模拟结果之间具有高相关性，说明关系表示并非装饰性特征。第三，M7 ray-traced 动态超图代理模型在预测误差、排序一致性和 Pareto 筛选中表现稳定，并能通过 EnergyPlus 复算验证关键布局。"
        ),
        129: (
            "后续工作建议聚焦三点：其一，在不改变本文主模型的前提下，可将代表时段 ray tracing 与少量 8760 h 逐时遮阳样本进行对照，用于检验时间聚合带来的误差，而不是把全年逐时 ray tracing 作为本文必须步骤；"
            "其二，补充树高、树冠尺寸和城市气候等更广泛情景下的迁移性检验，评估 M7 在植物参数和气象变化后的稳健性；其三，在优化部分加入更细致的维护成本、种植面积或树种约束，使优化结果更接近实际景观设计决策。"
        ),
    }


def update_paragraphs(doc: Document) -> None:
    s = stats()
    replacements = replacement_paragraphs(s)
    for index, text in replacements.items():
        if index < len(doc.paragraphs):
            set_paragraph_text(doc.paragraphs[index], text)

    # Clean up any remaining old model-id wording in paragraphs not explicitly rewritten.
    for paragraph in doc.paragraphs:
        text = paragraph.text
        if not text:
            continue
        new = (
            text.replace("主模型 M8", "主模型 M7")
            .replace("M8 代理", "M7 代理")
            .replace("M8 动态超图", "M7 动态超图")
            .replace("M8 的", "M7 的")
            .replace("M8 源模型", "M7 源模型")
            .replace("M8 ray-traced", "M7 ray-traced")
            .replace("M8 重叠", "M7 重叠")
            .replace("M8 权重", "M7 权重")
            .replace("M8 超图", "M7 超图")
            .replace("M8", "M7")
            .replace("M7 几何增强动态超图", "M5 几何潜力动态超图")
            .replace("M7 geometric-potential", "M5 geometric-potential")
            .replace("M7 是 geometric-potential", "M5 是 geometric-potential")
        )
        if new != text:
            set_paragraph_text(paragraph, new)


def replace_surrogate_figure(doc: Document) -> None:
    if not FIG_PATH.exists():
        raise FileNotFoundError(FIG_PATH)
    caption = None
    for paragraph in doc.paragraphs:
        if paragraph.text.strip().startswith("图 3-3 代理模型比较"):
            caption = paragraph
            break
    if caption is None:
        raise RuntimeError("Could not find Figure 3-3 caption.")
    previous = caption._p.getprevious()
    if previous is not None and previous.xpath(".//w:drawing"):
        previous.getparent().remove(previous)
    image_paragraph = caption.insert_paragraph_before("")
    image_paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
    image_paragraph.add_run().add_picture(str(FIG_PATH), width=Cm(16.5))


def write_update_note() -> None:
    note = PROJECT_ROOT / "outputs" / "reports" / "final_m7_manuscript_update_notes.md"
    s = stats()
    m7 = s["M7"]
    lines = [
        "# Final M7 manuscript update",
        "",
        "- Final proposed model: M7 annual-smoothed ray-traced dynamic hypergraph.",
        "- Added time group: heating_solar_south_top30.",
        "- Weighting rule remains identical to the other M7 time groups.",
        f"- Fixed-test RMSE: cooling {m7['cooling']:.3f}, heating {m7['heating']:.3f}, total HVAC {m7['total']:.3f}, peak cooling {m7['peak']:.3f}.",
        f"- Repeated Pareto F1: {m7['pareto']:.3f} +/- {m7['pareto_std']:.3f}.",
        f"- Updated DOCX: {OUT_DOC}",
    ]
    note.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    source = latest_source_doc()
    shutil.copy2(source, OUT_DOC)
    doc = Document(OUT_DOC)
    update_model_table(doc)
    update_paragraphs(doc)
    replace_surrogate_figure(doc)
    doc.save(OUT_DOC)
    write_update_note()
    print(OUT_DOC)


if __name__ == "__main__":
    main()
