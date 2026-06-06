"""Build a reorganized formal manuscript draft.

The current working manuscript was assembled through many incremental updates.
This script rebuilds a clean paper-style DOCX with a coherent article structure,
consistent terminology, updated figures, and the latest M7 interpretation.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
from docx import Document
from docx.enum.section import WD_SECTION_START
from docx.enum.table import WD_TABLE_ALIGNMENT, WD_CELL_VERTICAL_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor


PROJECT_ROOT = Path(__file__).resolve().parents[1]
ROOT = PROJECT_ROOT.parent
DOC_DIR = ROOT / "output" / "doc"
FIG_DIR = PROJECT_ROOT / "outputs" / "figures"
TABLE_DIR = PROJECT_ROOT / "outputs" / "tables"

OUT_DOC = DOC_DIR / "formal_manuscript_reorganized.docx"
OUT_DOC_CN = DOC_DIR / "动态超图植物配置优化_正式论文整理稿.docx"


FIGURES = {
    "method": FIG_DIR / "nature_manuscript_method_setup.png",
    "geometry": FIG_DIR / "nature_manuscript_geometry_overview.png",
    "hypergraph": FIG_DIR / "nature_manuscript_energy_hypergraph.png",
    "canopy": FIG_DIR / "nature_manuscript_canopy_sensitivity.png",
    "typical": FIG_DIR / "nature_typical_energy_results.png",
    "surrogate": FIG_DIR / "nature_surrogate_combined_comparison.png",
    "pareto": FIG_DIR / "nature_optimization_candidate_pareto.png",
    "verification": FIG_DIR / "nature_optimization_verification.png",
    "layouts": FIG_DIR / "nature_optimization_verified_layouts.png",
    "mechanism": FIG_DIR / "nature_m7_mechanism_explanation.png",
    "opt_mechanism": FIG_DIR / "nature_m7_optimization_explanation.png",
    "zone_hg": FIG_DIR / "nature_zone_hypergraph_explanation.png",
    "window": FIG_DIR / "window_perturbation_transfer.png",
    "wwr": FIG_DIR / "wwr_sensitivity_transfer.png",
}


def set_run_font(run, east_asian: str = "宋体", latin: str = "Times New Roman", size: float | None = None) -> None:
    run.font.name = latin
    run._element.rPr.rFonts.set(qn("w:eastAsia"), east_asian)
    if size is not None:
        run.font.size = Pt(size)


def style_document(doc: Document) -> None:
    section = doc.sections[0]
    section.top_margin = Cm(2.5)
    section.bottom_margin = Cm(2.5)
    section.left_margin = Cm(2.6)
    section.right_margin = Cm(2.3)

    styles = doc.styles
    normal = styles["Normal"]
    normal.font.name = "Times New Roman"
    normal._element.rPr.rFonts.set(qn("w:eastAsia"), "宋体")
    normal.font.size = Pt(10.5)
    normal.paragraph_format.line_spacing = 1.25
    normal.paragraph_format.space_after = Pt(4)

    for style_name, size in [("Heading 1", 14), ("Heading 2", 12.5), ("Heading 3", 11)]:
        style = styles[style_name]
        style.font.name = "Times New Roman"
        style._element.rPr.rFonts.set(qn("w:eastAsia"), "黑体")
        style.font.size = Pt(size)
        style.font.bold = True
        style.paragraph_format.space_before = Pt(10)
        style.paragraph_format.space_after = Pt(6)


def add_paragraph(doc: Document, text: str = "", bold_start: str | None = None) -> None:
    p = doc.add_paragraph()
    p.paragraph_format.first_line_indent = Cm(0.74)
    p.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    if bold_start and text.startswith(bold_start):
        r1 = p.add_run(bold_start)
        r1.bold = True
        set_run_font(r1)
        r2 = p.add_run(text[len(bold_start):])
        set_run_font(r2)
    else:
        r = p.add_run(text)
        set_run_font(r)


def add_caption(doc: Document, text: str) -> None:
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.first_line_indent = Cm(0)
    p.paragraph_format.space_before = Pt(2)
    p.paragraph_format.space_after = Pt(8)
    r = p.add_run(text)
    set_run_font(r, size=9)


def add_figure(doc: Document, key: str, caption: str, width_cm: float = 16.0) -> None:
    path = FIGURES[key]
    if not path.exists():
        raise FileNotFoundError(path)
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.first_line_indent = Cm(0)
    p.add_run().add_picture(str(path), width=Cm(width_cm))
    add_caption(doc, caption)


def add_table(doc: Document, title: str, columns: list[str], rows: list[list[object]], width_hint: float | None = None) -> None:
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.first_line_indent = Cm(0)
    p.paragraph_format.keep_with_next = True
    r = p.add_run(title)
    r.bold = True
    set_run_font(r, size=9.5)

    table = doc.add_table(rows=1, cols=len(columns))
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.style = "Table Grid"
    hdr = table.rows[0].cells
    for i, col in enumerate(columns):
        hdr[i].text = str(col)
        hdr[i].vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER
        for paragraph in hdr[i].paragraphs:
            paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
            for run in paragraph.runs:
                run.bold = True
                set_run_font(run, size=8.5)
    header_props = table.rows[0]._tr.get_or_add_trPr()
    header_repeat = OxmlElement("w:tblHeader")
    header_repeat.set(qn("w:val"), "true")
    header_props.append(header_repeat)
    for row in rows:
        cells = table.add_row().cells
        for i, value in enumerate(row):
            cells[i].text = str(value)
            cells[i].vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER
            for paragraph in cells[i].paragraphs:
                paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
                for run in paragraph.runs:
                    set_run_font(run, size=8)
    for table_row in table.rows:
        row_props = table_row._tr.get_or_add_trPr()
        cant_split = OxmlElement("w:cantSplit")
        row_props.append(cant_split)
    doc.add_paragraph()


def fmt_pct(x: float) -> str:
    return f"{x:.2f}%"


def read_metrics_table() -> tuple[list[str], list[list[object]]]:
    metrics = pd.read_csv(TABLE_DIR / "representative_model_comparison_metrics.csv")
    pareto = pd.read_csv(TABLE_DIR / "representative_model_comparison_fixed_pareto.csv")
    test = metrics[metrics["split"].eq("test")].copy()
    piv = test.pivot_table(index=["model_id", "model"], columns="target_label", values="RMSE", aggfunc="first").reset_index()
    piv = piv.merge(pareto[["model_id", "pareto_f1"]], on="model_id", how="left")
    order = [f"M{i}" for i in range(8)]
    piv["order"] = piv["model_id"].apply(lambda v: order.index(v) if v in order else 99)
    piv = piv.sort_values("order")
    rows = []
    for _, r in piv.iterrows():
        rows.append(
            [
                r["model_id"],
                r["model"],
                f"{float(r['Cooling']):.3f}",
                f"{float(r['Heating']):.3f}",
                f"{float(r['Total HVAC']):.3f}",
                f"{float(r['Peak cooling']):.3f}",
                f"{float(r['pareto_f1']):.3f}",
            ]
        )
    return ["Model", "Feature representation", "Cooling", "Heating", "Total HVAC", "Peak cooling", "Pareto F1"], rows


def read_m7_metrics_table() -> tuple[list[str], list[list[object]]]:
    metrics = pd.read_csv(TABLE_DIR / "current_m7_annual_smoothed_raytrace_metrics.csv")
    test = metrics[metrics["split"].eq("test")].copy()
    rows = []
    for target in ["Cooling", "Heating", "Total HVAC", "Peak cooling"]:
        r = test[test["target_label"].eq(target)].iloc[0]
        rows.append([target, f"{r.RMSE:.3f}", f"{r.R2:.3f}", f"{r.Top10Overlap:.2f}"])
    pareto = pd.read_csv(TABLE_DIR / "current_m7_annual_smoothed_raytrace_pareto.csv").iloc[0]
    rows.append(["Pareto set", "-", "-", f"F1={pareto.pareto_f1:.3f}"])
    return ["Target", "RMSE", "R2", "Ranking/Pareto"], rows


def read_key_layout_table() -> tuple[list[str], list[list[object]]]:
    key = pd.read_csv(TABLE_DIR / "optimization_key_verified_layouts.csv")
    rows = []
    for r in key.itertuples(index=False):
        rows.append(
            [
                r.short_role,
                r.layout_id,
                int(r.N_tree),
                fmt_pct(r.annual_total_hvac_kwh_pct_change),
                fmt_pct(r.peak_cooling_kw_pct_change),
                fmt_pct(r.annual_heating_kwh_pct_change),
            ]
        )
    return ["Role", "Layout", "N", "Total HVAC", "Peak cooling", "Heating"], rows


def read_canopy_comparison_table() -> tuple[list[str], list[list[object]]]:
    source = pd.read_csv(TABLE_DIR / "manuscript_canopy_sensitivity_source.csv")
    labels = {
        "single": "Single ellipse",
        "cross2": "Crossed ellipses",
        "face18": "18-face ellipsoid",
        "face48": "48-face ellipsoid",
    }
    surfaces = {"single": "1", "cross2": "2", "face18": "18", "face48": "48"}
    treatment = {
        "single": "单个竖向椭圆面",
        "cross2": "两个正交椭圆面",
        "face18": "低面数三维椭球",
        "face48": "高面数三维椭球",
    }
    decision = {
        "single": "仅作敏感性对照",
        "cross2": "用于批量模拟",
        "face18": "几何敏感性对照",
        "face48": "计算成本参照",
    }
    order = ["single", "cross2", "face18", "face48"]
    rows = []
    for mode in order:
        r = source[source["mode"].eq(mode)].iloc[0]
        rows.append(
            [
                labels[mode],
                surfaces[mode],
                treatment[mode],
                f"{abs(float(r.day_total_window_solar_kwh_pct_change)):.2f}%",
                f"{abs(float(r.day_cooling_kwh_pct_change)):.2f}%",
                f"{abs(float(r.peak_cooling_kw_equiv_pct_change)):.2f}%",
                f"{float(r.runtime_sec):.1f} s",
                decision[mode],
            ]
        )
    return [
        "树冠模型",
        "面数/棵",
        "几何表达",
        "窗太阳削减",
        "日冷负荷削减",
        "峰值削减",
        "单日耗时",
        "用途",
    ], rows


def add_front_matter(doc: Document) -> None:
    title = "基于动态超图的建筑周边植物配置优化：以南京中型办公楼为例"
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = p.add_run(title)
    r.bold = True
    set_run_font(r, east_asian="黑体", size=16)

    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = p.add_run("Dynamic hypergraph-informed optimization of vegetation layouts for building energy performance")
    r.italic = True
    set_run_font(r, size=11)

    doc.add_paragraph()
    p = doc.add_paragraph()
    r = p.add_run("摘要")
    r.bold = True
    set_run_font(r, east_asian="黑体", size=11)
    add_paragraph(
        doc,
        "建筑周边树木能够通过遮挡窗户太阳得热降低冷负荷和峰值负荷，但其效果受到树位、立面、窗位、热区和季节时段的共同控制。"
        "传统植物布局研究通常使用树木数量、方位或距离等低阶描述符，难以显式表达 tree-window-zone-time 之间的高阶关系。"
        "本文提出一种面向建筑能耗优化的动态超图建模框架，以 DOE/PNNL Medium Office 原型为几何基础，并将围护结构、运行日程和气象条件本地化到南京夏热冬冷地区。"
        "研究在建筑四周构建 68 个候选树位，生成 41 个典型布局和 576 个分层随机布局，并通过 EnergyPlus 全年模拟获得冷负荷、采暖负荷、总 HVAC 能耗和峰值冷负荷。"
        "在此基础上，采用年平滑 ray tracing 计算多树重叠校正后的窗太阳遮挡指标，构建 tree-window/facade-zone-time 动态超图，并训练 LightGBM 代理模型用于多目标布局筛选。"
        "结果表明，最终 M7 模型在测试集上的总 HVAC RMSE 为 0.063 个百分点，峰值冷负荷 RMSE 为 0.098 个百分点，Pareto F1 为 0.811。"
        "代理优化得到的代表布局经 EnergyPlus 复算后，总 HVAC 降幅最高为 3.82%，峰值冷负荷降幅最高为 4.81%。"
        "机制解释显示，南向窗遮阳主导冬季采暖惩罚，西向热区全年冷负荷响应最强，而东向窗遮阳对本模型上午峰值冷负荷排序更敏感。"
        "本文证明，动态超图能够把植物遮阳的空间和时间路径转化为可解释、可优化的能耗代理特征，为建筑周边植物配置提供一种可复现的模拟优化方法。",
    )
    p = doc.add_paragraph()
    p.paragraph_format.first_line_indent = Cm(0)
    r = p.add_run("关键词：")
    r.bold = True
    set_run_font(r, east_asian="黑体")
    r = p.add_run("建筑能耗；植物遮阳；动态超图；EnergyPlus；代理模型；多目标优化")
    set_run_font(r)


def add_introduction(doc: Document) -> None:
    doc.add_heading("1 引言", level=1)
    add_paragraph(
        doc,
        "城市建筑周边植物具有调节微气候、改善步行环境和降低建筑太阳得热的潜力。在办公建筑中，树冠遮阳可以减少透过窗户进入室内的太阳辐射，"
        "从而降低夏季冷负荷和峰值冷负荷。然而，树木并非简单地越多越好。对于夏热冬冷地区，夏季遮阳收益可能伴随冬季有利太阳得热损失，"
        "并导致采暖负荷上升。因此，植物配置优化需要同时处理冷负荷收益、采暖惩罚、峰值负荷控制和树木数量成本之间的权衡。"
    )
    add_paragraph(
        doc,
        "已有研究常把植物布局简化为树木数量、平均距离、朝向分布或总冠幅面积等参数。这类特征便于统计建模，但难以回答更具体的建筑物理问题："
        "哪一棵树在什么时段遮挡了哪一扇窗，影响了哪个热区，以及这种遮挡在夏季和冬季分别产生何种能耗后果。普通图模型能够表达两两关系，"
        "但 tree-window-zone-season/time 本质上是高阶关系。若将这些关系拆成若干 pairwise edge，容易丢失同一遮阳事件在空间、时间和热区路径上的整体含义。"
    )
    add_paragraph(
        doc,
        "本文采用动态超图作为植物-建筑能耗关系的表达方式。超边被定义为树木、窗户或立面、热区和时间组之间的高阶连接；超边权重则由 ray tracing 计算得到的窗太阳遮挡量、"
        "太阳辐射、窗 SHGC、树冠透射率和多树重叠修正共同确定。这样，代理模型不再只学习抽象布局标签，而是学习具有物理含义的遮阳路径。"
    )
    add_paragraph(
        doc,
        "本文的主要贡献包括三点。第一，构建了适用于建筑周边植物配置优化的 tree-window/facade-zone-time 动态超图表达，显式保留树木、窗位、热区和季节时段之间的耦合关系。"
        "第二，提出年平滑 ray-traced window solar-blocking indices，将全年代表太阳时段、多树阴影重叠和冬季南向太阳得热损失纳入代理模型输入。"
        "第三，基于动态超图代理模型进行多目标植物布局筛选，并通过 EnergyPlus 全年复算验证 Pareto 代表方案的能耗表现。"
    )


def add_methods(doc: Document) -> None:
    doc.add_heading("2 方法", level=1)
    doc.add_heading("2.1 研究框架", level=2)
    add_paragraph(
        doc,
        "整体流程包括七个步骤：原型建筑本地化、候选树位生成、植物布局参数化、EnergyPlus 全年模拟、动态超图构建、代理模型训练与比较、"
        "以及基于代理模型的多目标优化和 EnergyPlus 复算验证。EnergyPlus 始终作为物理评价核心；动态超图用于把树木遮阳关系组织成可学习的结构化特征；"
        "代理模型用于降低优化阶段的计算成本。"
    )
    add_figure(
        doc,
        "method",
        "图 1 研究流程与数据链。EnergyPlus 用于全年物理模拟，ray tracing 用于构建窗太阳遮挡指标，动态超图代理模型用于候选布局筛选和优化。",
    )

    doc.add_heading("2.2 建筑模型与南京本地化工况", level=2)
    add_paragraph(
        doc,
        "研究对象采用 DOE/PNNL Medium Office 原型的建筑几何和热区划分。该原型为三层中型办公楼，每层包含四个周边热区和一个核心热区，"
        "共 15 个 conditioned zones，适合分析不同立面和热区的遮阳响应。为适配南京情境，原模型中与美国气候区相关的围护结构和运行参数被替换为中国公共建筑节能标准参数。"
        "由于建筑面积大于 300 m2，模型按甲类公共建筑处理；围护结构热工参数按 GB 55015-2021 夏热冬冷地区甲类公共建筑限值设置，运行时间、室内温度、内负荷、"
        "新风量和使用率按附录 C 标准工况设置。"
    )
    rows = [
        ["地点与气象", "南京，31.9316 N, 118.8996 E, GMT+8；TMYx 2009-2023 EPW"],
        ["建筑与热区", "DOE/PNNL Medium Office；3 层；15 个 conditioned zones"],
        ["围护结构", "屋面 U=0.40 W/(m2 K)；外墙 U=0.60 W/(m2 K)"],
        ["窗墙比与窗性能", "各朝向 WWR=40%；外窗 U=2.20 W/(m2 K)；东/南/西 SHGC=0.35，北向 SHGC=0.40"],
        ["HVAC", "Ideal Loads Air System；工作日 7:00-18:00"],
        ["温度设定", "空调 26 C；供暖按 GB 55015-2021 附录 C.0.6 逐时温度表"],
        ["内部负荷", "人员 10 m2/person；照明 8 W/m2；设备 15 W/m2"],
        ["新风", "30 m3/(h person)，按工作日新风开启 schedule"],
    ]
    add_table(doc, "表 1 EnergyPlus 基准模型与南京本地化参数", ["类别", "设置"], rows)
    add_paragraph(
        doc,
        "为避免窗户几乎连续满铺导致树位优化空间不足，本文将外窗改为上下对齐的离散竖向长条窗，同时保证每个朝向整体 WWR 为 40%。"
        "最终模型包含 78 个模块化外窗，且各朝向 WWR 均为 0.40。图 2 展示了建筑三维几何、立面开窗、候选树位和树冠简化模型。"
    )
    add_figure(
        doc,
        "geometry",
        "图 2 建筑几何、离散窗位、热区和树冠几何简化。候选树位基于 IDF 坐标系生成，窗位为上下对齐的离散竖向长条窗。",
    )

    doc.add_heading("2.3 候选树位、树冠模型与样本生成", level=2)
    add_paragraph(
        doc,
        "候选树位直接基于 IDF 坐标系生成。早期模型仅考虑东、南、西三侧；在后续版本中，为避免人为排除北侧可能的遮阳和反射关系，"
        "北侧候选树位也被纳入。最终候选池包括南、东、西、北和角部耦合位置，共 68 个候选点。角部点位不再简单归入东西侧，而是作为可能同时影响相邻立面的耦合位置进行记录。"
    )
    add_paragraph(
        doc,
        "每个候选点用二元变量 z_i 表示是否种树，并设置树木数量 N=4, 8, 12, 16 的分档约束。为避免树冠严重重叠，生成布局时控制候选树之间的最小间距不小于 6 m。"
        "布局样本由三部分组成：1 个无树基准、41 个机制明确的典型方案，以及 576 个按树木数量、方位模式和距离模式分层生成的随机方案。"
    )
    rows = [
        ["Baseline", "1", "无树基准，用于计算能耗变化率"],
        ["Typical layouts", "41", "南/东/西/北、角点、近远距离、集中/分散等机制方案"],
        ["Stratified random layouts", "576", "4 个 N 水平 x 8 个方位模式 x 3 个距离模式 x 6 个重复"],
        ["Optimization candidate pool", "5040", "不全部运行 EnergyPlus，用 M7 快速预测并筛选 Pareto 解"],
    ]
    add_table(doc, "表 2 布局样本与候选池组成", ["数据集", "数量", "用途"], rows)
    add_paragraph(
        doc,
        "树木采用一种中型落叶树模块：树高 9 m，冠幅 6 m，冠底高 2.5 m。树冠透射率按季节设置为夏季 0.15、春秋 0.35、冬季 0.60。"
        "为兼顾几何真实性和计算成本，最终 EnergyPlus 批量模拟采用双交叉椭圆面树冠。该简化模型能较好逼近三维树冠投影，同时运行时间显著低于高面数椭球模型。"
    )
    cols, rows = read_canopy_comparison_table()
    add_table(doc, "表 3 树冠几何简化模型的敏感性比较", cols, rows)

    doc.add_heading("2.4 动态超图构建", level=2)
    add_paragraph(
        doc,
        "每个植物布局被表示为动态超图 G_s=(V,E_s,W_s)。节点包括候选树、窗户、立面、热区和时间组。核心超边可写为 e={tree_i, window_j/facade_k, zone_m, time_g}，"
        "表示树 i 在时间组 g 中通过遮挡窗 j 或立面片段 k 影响热区 m。与普通图不同，超边允许一次遮阳事件同时绑定树木、窗户、热区和时间，从而保留高阶关系。"
    )
    add_paragraph(
        doc,
        "时间组不采用 8760 个逐时节点，而是根据建筑负荷机理聚合为 cooling_occupied_solar、heating_occupied_solar、transition_occupied_solar、"
        "annual_occupied_solar、peak_cooling_top5 和 heating_solar_south_top30。最后一个时间组由采暖季、工作日占用时段、有太阳、无树基准存在采暖负荷、"
        "且南向窗可得太阳较高的前 30% 小时组成，用于加强冬季南向有利太阳得热损失的表达。"
    )
    add_paragraph(
        doc,
        "M7 的窗太阳遮挡指标由 ray tracing 后处理计算。对每个代表太阳时段，窗面采样点沿太阳方向反向追踪，判断射线是否穿过一棵或多棵被选树冠。"
        "若同一射线穿过 n 棵树，则有效遮挡比例按 1-tau^n 计算，其中 tau 为该季节树冠透射率。每条被遮挡射线再乘以 beam solar、窗面积权重、SHGC 和对应 month-hour bin 的小时数，"
        "最后聚合为 whole-building、facade-window、zone-linked 和 time-group solar-blocking indices。"
    )
    add_figure(
        doc,
        "hypergraph",
        "图 3 动态超图构建逻辑。树木、窗户或立面、热区与时间组通过高阶超边连接，超边权重由 ray-traced window solar blocking 计算得到。",
    )

    doc.add_heading("2.5 代理模型、优化与验证", level=2)
    add_paragraph(
        doc,
        "代理模型统一采用 LightGBM 回归器，比较时保持学习器结构一致，只改变输入特征表示。这样可以把性能差异主要归因于布局特征、固定点位编码、静态超图、动态超图和 ray-traced 动态超图之间的信息差异。"
        "模型输出包括年冷负荷、年采暖负荷、年总 HVAC 和峰值冷负荷的百分比变化。"
    )
    rows = [
        ["M0", "Conventional layout descriptors", "树木数量、方位、距离等基础布局统计"],
        ["M1", "Geometry-enhanced layout descriptors", "在 M0 基础上加入重心、离散度、角点、潜在遮阳指数等几何描述"],
        ["M2", "Fixed candidate-position encoding", "68 个候选点二元编码，作为强但场地绑定的基线"],
        ["M3", "Static hypergraph descriptors", "不区分时间组的静态超图"],
        ["M4", "Dynamic hypergraph descriptors", "加入季节和时段标签的动态超图"],
        ["M5", "Geometric-potential dynamic hypergraph", "低成本几何潜力动态超图"],
        ["M6", "Representative ray-traced dynamic hypergraph", "代表时段 ray tracing 动态超图"],
        ["M7", "Annual-smoothed ray-traced dynamic hypergraph", "年平滑 ray tracing + heating_solar_south_top30，本文最终模型"],
    ]
    add_table(doc, "表 4 代理模型输入表示与比较目的", ["模型", "特征表示", "目的"], rows)
    add_paragraph(
        doc,
        "优化阶段不直接调用 EnergyPlus，而是先由 M7 对 5040 个候选布局进行快速预测。优化目标包括最小化年总 HVAC、最小化峰值冷负荷和控制采暖负荷增加；"
        "同时将树木数量 N 作为成本目标或约束进行分析。筛选出的代表性 Pareto 方案再返回 EnergyPlus 进行全年复算。"
    )


def add_results(doc: Document) -> None:
    doc.add_heading("3 结果", level=1)
    doc.add_heading("3.1 EnergyPlus 样本响应", level=2)
    add_paragraph(
        doc,
        "无树基准模型的年冷负荷为 414829 kWh，年采暖负荷为 7931 kWh，年总 HVAC 负荷为 422761 kWh，峰值冷负荷为 305.6 kW。"
        "在 617 个带树布局中，年冷负荷均出现下降，降幅范围为 1.38%-4.58%；年总 HVAC 降幅范围为 1.29%-4.26%；峰值冷负荷降幅范围为 1.34%-5.49%。"
        "与此同时，采暖负荷均增加，增幅范围为 3.25%-19.81%，说明冬季太阳得热损失是植物遮阳优化中必须显式控制的副作用。"
    )
    rows = [
        ["4", "-1.82%", "+4.32%", "-1.69%", "-1.77%"],
        ["8", "-2.36%", "+6.06%", "-2.20%", "-2.41%"],
        ["12", "-2.88%", "+7.67%", "-2.67%", "-3.01%"],
        ["16", "-3.37%", "+9.24%", "-3.11%", "-3.61%"],
    ]
    add_table(doc, "表 5 不同树木数量下 EnergyPlus 样本的中位能耗变化", ["N", "Cooling", "Heating", "Total HVAC", "Peak cooling"], rows)
    add_paragraph(
        doc,
        "典型方案显示出清晰的物理趋势：近距离树列比远距离树列具有更强的遮阳效果；东西向和角部树位对削峰更敏感；南向树位能够降低夏季冷负荷，"
        "但也更容易带来冬季采暖惩罚。因此，较优布局往往不是某一立面的连续满布，而是在东西向、南向和角点之间形成取舍。"
    )
    add_figure(
        doc,
        "typical",
        "图 4 典型植物布局的 EnergyPlus 响应。冷负荷收益、采暖惩罚和峰值削减之间存在明显权衡，且树木数量增加带来边际收益递减。",
    )

    doc.add_heading("3.2 代理模型比较", level=2)
    add_paragraph(
        doc,
        "模型比较表明，单纯固定候选点编码并不稳定，虽然它可以记忆当前场地中的某些强位置模式，但跨布局泛化和 Pareto 排序并不占优。"
        "相比之下，ray-traced 动态超图逐步改善预测精度和优化一致性。最终 M7 在冷负荷、总 HVAC 和峰值冷负荷预测上取得最低或接近最低的 RMSE，"
        "并在 30 次重复划分中保持最高的平均 Pareto F1。"
    )
    cols, rows = read_metrics_table()
    doc.add_page_break()
    add_table(doc, "表 6 不同代理模型在测试集上的预测误差和 Pareto 一致性", cols, rows)
    add_figure(
        doc,
        "surrogate",
        "图 5 代理模型比较。M7 在预测误差、排序一致性、Pareto 一致性和学习曲线方面整体优于传统布局特征和低成本超图基线。",
    )
    cols, rows = read_m7_metrics_table()
    doc.add_page_break()
    add_table(doc, "表 7 最终 M7 模型的测试集性能", cols, rows)

    doc.add_heading("3.3 代理优化与 EnergyPlus 复算", level=2)
    add_paragraph(
        doc,
        "M7 对 5040 个候选布局进行预测后，可以得到固定树木数量 Pareto 前沿和跨树木数量的成本感知 Pareto 前沿。二维投影显示，年总 HVAC 降低和峰值冷负荷降低之间总体呈正相关，"
        "但采暖惩罚随树木数量和南向遮阳强度增加而上升。因此，将 N 作为成本目标是必要的，否则 Pareto 前沿容易集中在树木数量较多的布局中。"
    )
    add_figure(
        doc,
        "pareto",
        "图 6 M7 候选池预测和三目标 Pareto 结构。颜色表示采暖负荷增加，点形状或分组表示树木数量。",
    )
    add_paragraph(
        doc,
        "对 20 个代表角色去重后得到 13 个唯一布局，并全部完成 EnergyPlus 全年复算。复算结果表明，代理模型对关键布局的预测误差较小，能够可靠识别低能耗和低峰值方案。"
        "六类关键布局中，全年总能耗最优方案 O005225 为 16 棵树布局，总 HVAC 降低 3.82%，峰值冷负荷降低 4.81%，但采暖负荷增加 12.11%。"
        "成本平衡方案 O003274 使用 12 棵树，仍能实现 3.70% 的总 HVAC 降低和 4.62% 的削峰效果。"
    )
    cols, rows = read_key_layout_table()
    add_table(doc, "表 8 六类关键优化布局的 EnergyPlus 复算结果", cols, rows)
    add_figure(
        doc,
        "verification",
        "图 7 优化代表方案的 EnergyPlus 复算验证。代理预测与复算结果整体接近，采暖负荷误差相对较高。",
    )
    add_figure(
        doc,
        "layouts",
        "图 8 六类关键布局平面图。不同目标对应不同树位组合，少树方案依赖少数高价值点，多树方案依赖多个中等贡献路径叠加。",
    )

    doc.add_heading("3.4 机制解释", level=2)
    add_paragraph(
        doc,
        "为避免把机器学习内部权重与物理遮阳指标混淆，本文将 M7 输入中原先称为 shading weights 的变量统一解释为 window solar-blocking indices，即 ray tracing 后处理得到的物理输入特征。"
        "递进特征块消融显示，仅使用布局几何描述已经能够捕捉部分树木数量、方位和距离效应；加入全年累计遮阳后，冷负荷和总 HVAC 误差明显下降；加入冷负荷/峰值遮阳路径后，峰值冷负荷预测进一步改善；加入采暖惩罚路径后，采暖预测误差降低。"
        "立面-热区空间传递和完整 M7 并非对每一个单项指标都单调改善，但它们提高了模型对空间路径和多目标权衡的表达能力。"
        "这说明 M7 的优势不是单纯来自更多输入变量，而是来自把 tree-window-zone-time 遮阳路径按物理机制分层加入。"
    )
    add_paragraph(
        doc,
        "立面解释需要谨慎阅读。图 9b 表示模型对不同立面窗太阳遮挡指标的相对敏感性，而不是各立面对全年能耗贡献的绝对大小。"
        "东向在峰值冷负荷列中最高，主要因为无树基准的峰值冷负荷发生在 2017-07-31 10:00，此时东向窗太阳得热约为 14.32 kWh，高于南向的 8.43 kWh 和西向的 4.28 kWh。"
        "相反，EnergyPlus 热区响应显示，西向周边热区的全年冷负荷降低最显著，底层、中层和顶层西向热区的中位降幅分别约为 10.98%、9.91% 和 7.22%。"
    )
    add_paragraph(
        doc,
        "时间组解释显示，Annual occupied 对冷负荷和总 HVAC 最重要，Heating occupied 和 Winter south solar top 30% 对采暖预测更敏感。"
        "Transition occupied 对峰值冷负荷存在小幅非零重要性，但这不是过渡季遮阳直接导致夏季峰值负荷变化，而是因为过渡季占用太阳时段与冷负荷季和峰值时段共享部分太阳高度、方位和 tree-window 几何关系。"
    )
    add_figure(
        doc,
        "mechanism",
        "图 9 M7 机制解释。图 a 为递进特征块消融，颜色表示归一化 RMSE，其中“仅布局描述特征”模型被归一化为 1.0，数值越低表示加入该类特征后预测误差越小；最后一行加入的是过渡季占用太阳时段的遮阳特征。图 b-c 为立面和时间组遮阳输入的分组置换重要性；图 d 不是代理模型输出，而是直接由 EnergyPlus 热区级结果统计得到的中位冷负荷降低，用作物理响应对照。",
    )
    add_paragraph(
        doc,
        "优化解释进一步采用 leave-one-tree-out 分析。结果显示，增加树木数量能够持续提高冷负荷和峰值冷负荷改善，但边际收益递减。"
        "最佳总 HVAC 布局从 N=4 到 N=8 增加约 0.93 个百分点的额外总能耗收益，从 N=8 到 N=12 增加约 0.66 个百分点，而从 N=12 到 N=16 仅增加约 0.20 个百分点。"
    )
    add_figure(
        doc,
        "opt_mechanism",
        "图 10 优化机制解释。树木数量增加带来收益递减，单树边际贡献揭示了高价值树位和采暖惩罚之间的权衡。",
    )
    add_paragraph(
        doc,
        "需要强调的是，zone 并没有被排除在模型之外。动态超图的每条 window solar-blocking 超边都通过 window-zone 映射连接到对应周边热区，因此 M7 可以形成 zone-linked cooling pathway。"
        "只是图 9a-c 做的是全局输入块置换重要性，zone-linked 聚合特征与整栋和立面层面的窗太阳遮挡指标高度相关，因此在整体 RMSE 增量中不是主导输入块。"
        "为了直接观察模型如何在热区尺度组织遮阳路径，本文进一步统计关键布局的 zone-time attributed pathway weight，并与 EnergyPlus 热区冷负荷响应进行对照。"
        "结果表明，M7 cooling solar-blocking index 与 EnergyPlus 热区冷负荷降低之间的 Pearson 相关系数为 0.71。"
        "底层西侧和中层西侧的相关性最高，分别约为 0.96 和 0.94；底层南侧为 0.92；底层和中层东侧分别约为 0.85 和 0.83。"
        "顶部热区和部分北侧热区的直接遮阳权重接近零，但仍可能出现小幅冷负荷变化，反映了建筑热容、区间传热和 HVAC 系统响应带来的间接影响。"
    )
    add_figure(
        doc,
        "zone_hg",
        "图 11 热区级动态超图解释。图 a 为 M7 由超图边聚合得到的热区直接遮阳路径权重，图 b 为 EnergyPlus 热区冷负荷响应，图 c-f 比较二者的一致性和路径集中度。因此，该图给出的是模型侧 zone 解释与物理模拟响应之间的对应验证。",
    )

    doc.add_heading("3.5 窗位扰动与 WWR 敏感性", level=2)
    add_paragraph(
        doc,
        "窗位扰动测试用于隔离 tree-window 几何关系变化的影响。扰动后各立面的总 WWR 与基准模型完全一致，最大 WWR 偏差为 0，"
        "但窗中心水平位移的平均绝对值达到 2.376 m，最大绝对值为 5.639 m。结果表明，只要在目标情景下重建动态超图，M7 在不重新训练的情况下仍能保持较好的预测和筛选能力。"
    )
    add_figure(
        doc,
        "window",
        "图 12 窗位扰动情景下的动态超图迁移验证。WWR 不变但窗位重排会改变 tree-window-zone-time 关系。",
    )
    add_paragraph(
        doc,
        "WWR 敏感性分析进一步检验窗面积尺度变化对模型迁移的影响。WWR=25% 时，植被遮阳收益较温和；WWR=60% 时，窗太阳得热增加放大了树木遮阳收益，"
        "但采暖惩罚也随之上升。结果表明，动态超图关系具有一定可迁移性，但当窗面积和负荷尺度明显变化时，少量 EnergyPlus 样本校准可以有效降低系统偏差。"
    )
    add_figure(
        doc,
        "wwr",
        "图 13 WWR 目标情景下的迁移敏感性分析。WWR 改变会放大或削弱植物遮阳收益，并改变优化方案的能耗权衡。",
    )


def add_discussion_conclusions(doc: Document) -> None:
    doc.add_heading("4 讨论", level=1)
    add_paragraph(
        doc,
        "本文结果说明，动态超图的价值不只在于提高预测精度，更在于把植物布局的能耗影响拆解为可解释的空间和时间路径。"
        "与固定候选点编码相比，动态超图不依赖某一组点位的编号；与普通布局统计相比，它保留了树木、窗户、热区和季节时段之间的高阶关系。"
        "这对于后续扩展到 L 形、凹形或回字形建筑尤其重要，因为复杂建筑中同一朝向立面可能对应不同热区，单纯的 east/south/west/north 聚合会丢失空间异质性。"
    )
    add_paragraph(
        doc,
        "墙面遮阳特征被作为补充消融测试。加入 opaque-wall shading descriptors 后，冷负荷、总 HVAC 和峰值冷负荷 RMSE 略有下降，但采暖 RMSE 上升，Pareto F1 没有改善。"
        "这说明在当前 WWR=40% 的中型办公楼中，窗太阳得热变化是树木影响建筑负荷的主导路径；墙面遮阳的作用链更长，受到墙体热容、室外对流和传热滞后的影响，"
        "用简化墙面吸收太阳辐射指标表达时容易引入噪声。因此，主模型暂不保留墙面遮阳特征。"
    )
    add_paragraph(
        doc,
        "本文也存在若干限制。第一，树冠采用简化几何和季节透射率 schedule，没有模拟树木生理过程、叶面积指数变化和风环境影响。第二，研究不做 CFD，"
        "因此不讨论蒸腾、空气流动和微气候耦合作用。第三，代理模型仍依赖目标建筑类型下的 EnergyPlus 样本训练；当建筑形体、窗墙比、气候城市和 HVAC 系统发生较大变化时，"
        "需要重新构建动态超图，并通过少量目标情景样本进行校准。第四，当前优化仅处理树位和树木数量，尚未纳入树种、养护成本、景观偏好和实际场地约束。"
    )
    add_paragraph(
        doc,
        "未来工作可从三个方向扩展：一是将当前代表时间组 ray tracing 与更高时间分辨率的遮阳并集计算对比，以量化时间聚合误差；二是扩展到更复杂的建筑形体，"
        "将 facade 从简单朝向组升级为带朝向属性的具体立面片段；三是把生态、成本和空间使用约束纳入多目标优化，使结果更接近实际景观与建筑协同设计。"
    )

    doc.add_heading("5 结论", level=1)
    add_paragraph(
        doc,
        "本文提出并验证了一种基于动态超图的建筑周边植物配置优化方法。以南京中型办公楼为例，研究表明："
        "第一，植物遮阳能够稳定降低冷负荷、总 HVAC 和峰值冷负荷，但会增加采暖负荷，且树木数量增加后边际收益递减。"
        "第二，年平滑 ray-traced 动态超图代理模型能够以较低误差预测 EnergyPlus 全年模拟结果，并保持较好的 Pareto 筛选一致性。"
        "第三，机制解释显示，不同立面和时间组承担不同角色：南向遮阳主要影响采暖惩罚，西向热区全年冷负荷响应最强，东向窗遮阳对当前上午峰值冷负荷更敏感。"
        "第四，代理优化得到的代表布局经 EnergyPlus 复算验证，能够在总能耗降低、削峰和采暖惩罚控制之间形成可解释的权衡。"
    )
    add_paragraph(
        doc,
        "总体而言，动态超图为植物-建筑能耗关系提供了一种介于物理模拟和机器学习之间的结构化表达。它既保留 EnergyPlus 的物理评价基础，"
        "又把 tree-window/facade-zone-time 的高阶遮阳路径转化为可用于预测、解释和优化的代理特征。"
    )

    doc.add_heading("数据和代码可用性", level=1)
    add_paragraph(
        doc,
        "本文使用的 IDF、EPW、EnergyPlus 批量结果、动态超图特征、代理模型训练结果和绘图数据均保存在本地项目目录中。正式投稿时，建议整理为可公开复现实验包，"
        "包括基准 IDF、候选树位表、样本生成脚本、EnergyPlus 输出摘要、代理模型训练脚本和主要图表源数据。"
    )
    doc.add_heading("参考文献", level=1)
    add_paragraph(
        doc,
        "正式投稿前需补充完整参考文献，包括 DOE/PNNL prototype buildings、EnergyPlus、GB 55015-2021、建筑植物遮阳能耗研究、超图学习和多目标优化等文献。"
    )


def main() -> None:
    DOC_DIR.mkdir(parents=True, exist_ok=True)
    missing = [str(p) for p in FIGURES.values() if not p.exists()]
    if missing:
        raise FileNotFoundError("\n".join(missing))

    doc = Document()
    style_document(doc)
    add_front_matter(doc)
    add_introduction(doc)
    add_methods(doc)
    add_results(doc)
    add_discussion_conclusions(doc)

    doc.save(OUT_DOC)
    try:
        doc.save(OUT_DOC_CN)
        saved_cn = OUT_DOC_CN
    except PermissionError:
        saved_cn = DOC_DIR / "动态超图植物配置优化_正式论文整理稿_latest.docx"
        doc.save(saved_cn)
    print(OUT_DOC)
    print(saved_cn)


if __name__ == "__main__":
    main()
