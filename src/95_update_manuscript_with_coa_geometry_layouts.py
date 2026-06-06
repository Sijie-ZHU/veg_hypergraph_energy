"""Refresh the manuscript CoA section with geometry and optimized-layout figures."""

from __future__ import annotations

import shutil
from pathlib import Path

import pandas as pd
from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml.ns import qn
from docx.shared import Inches, Pt


PROJECT_ROOT = Path(__file__).resolve().parents[1]
WORK_ROOT = PROJECT_ROOT.parent
DOC_DIR = WORK_ROOT / "output" / "doc"

INPUT_DOCX = DOC_DIR / "formal_manuscript_reorganized_coa_adaptability_final.docx"
OUTPUT_DOCX = DOC_DIR / "formal_manuscript_reorganized_coa_geometry_layouts.docx"
OUTPUT_DOCX_CN = DOC_DIR / "动态超图植物配置优化_正式论文整理稿_CoA几何与优化布局更新.docx"

FIG_GEOM = PROJECT_ROOT / "outputs" / "figures" / "nature_coa_geometry_overview.png"
FIG_VERIFY = PROJECT_ROOT / "outputs" / "figures" / "nature_coa_full_optimization_verification.png"
FIG_LAYOUTS = PROJECT_ROOT / "outputs" / "figures" / "nature_coa_optimized_layouts.png"
SUMMARY_CSV = PROJECT_ROOT / "outputs" / "tables" / "coa_complex_adaptability_summary.csv"
METRICS_CSV = PROJECT_ROOT / "outputs" / "tables" / "coa_full_surrogate_metrics.csv"
VERIFY_CSV = PROJECT_ROOT / "outputs" / "tables" / "coa_full_optimization_verification_results.csv"
REPORT_MD = PROJECT_ROOT / "outputs" / "reports" / "coa_geometry_layout_section_text.md"


def set_run_font(run, size: float = 10.5, bold: bool | None = None) -> None:
    run.font.name = "Times New Roman"
    run._element.rPr.rFonts.set(qn("w:eastAsia"), "宋体")
    run.font.size = Pt(size)
    if bold is not None:
        run.bold = bold


def style_paragraph(para, size: float = 10.5) -> None:
    para.paragraph_format.first_line_indent = Pt(21)
    para.paragraph_format.space_after = Pt(3)
    para.paragraph_format.line_spacing = 1.15
    for run in para.runs:
        set_run_font(run, size)


def style_caption(para) -> None:
    para.paragraph_format.first_line_indent = Pt(0)
    para.paragraph_format.space_before = Pt(3)
    para.paragraph_format.space_after = Pt(6)
    for run in para.runs:
        set_run_font(run, 9.0)


def find_heading(doc: Document, prefix: str):
    for para in doc.paragraphs:
        if para.text.strip().startswith(prefix):
            return para
    raise ValueError(f"Heading not found: {prefix}")


def clear_between(doc: Document, start_para, end_para) -> None:
    body = doc.element.body
    children = list(body)
    start_idx = children.index(start_para._p)
    end_idx = children.index(end_para._p)
    for element in children[start_idx + 1 : end_idx]:
        body.remove(element)


def add_paragraph_before(anchor, text: str, *, caption: bool = False):
    para = anchor.insert_paragraph_before(text)
    if caption:
        style_caption(para)
    else:
        style_paragraph(para)
    return para


def add_picture_before(anchor, image_path: Path, width_inches: float) -> None:
    para = anchor.insert_paragraph_before("")
    para.alignment = WD_ALIGN_PARAGRAPH.CENTER
    para.paragraph_format.first_line_indent = Pt(0)
    para.paragraph_format.space_after = Pt(3)
    run = para.add_run()
    run.add_picture(str(image_path), width=Inches(width_inches))


def add_table_before(anchor, rows: list[list[str]]) -> None:
    doc = anchor.part.document
    table = doc.add_table(rows=len(rows), cols=len(rows[0]))
    table.style = "Table Grid"
    for r_idx, row in enumerate(rows):
        for c_idx, value in enumerate(row):
            cell = table.cell(r_idx, c_idx)
            cell.text = str(value)
            for paragraph in cell.paragraphs:
                paragraph.paragraph_format.first_line_indent = Pt(0)
                paragraph.paragraph_format.space_after = Pt(0)
                for run in paragraph.runs:
                    set_run_font(run, 8.5, bold=(r_idx == 0))
    anchor._p.addprevious(table._tbl)


def summary_value(summary: pd.DataFrame, item: str) -> int:
    return int(summary.loc[summary["item"].eq(item), "value"].iloc[0])


def metrics_text(metrics: pd.DataFrame) -> str:
    order = ["Cooling", "Heating", "Total HVAC", "Peak cooling"]
    by_label = metrics.set_index("target_label")
    parts = []
    for label in order:
        row = by_label.loc[label]
        parts.append(f"{label} RMSE={row.RMSE:.3f}, R²={row.R2:.3f}")
    return "；".join(parts)


def verification_error_text(verify: pd.DataFrame) -> str:
    pairs = [
        ("Cooling", "pred_annual_cooling_kwh_pct_change", "verified_annual_cooling_kwh_pct_change"),
        ("Heating", "pred_annual_heating_kwh_pct_change", "verified_annual_heating_kwh_pct_change"),
        ("Total HVAC", "pred_annual_total_hvac_kwh_pct_change", "verified_annual_total_hvac_kwh_pct_change"),
        ("Peak cooling", "pred_peak_cooling_kw_pct_change", "verified_peak_cooling_kw_pct_change"),
    ]
    parts = []
    for label, pred_col, verified_col in pairs:
        mae = (verify[pred_col] - verify[verified_col]).abs().mean()
        parts.append(f"{label} MAE={mae:.3f} 个百分点")
    return "；".join(parts)


def verification_table_rows(verify: pd.DataFrame) -> list[list[str]]:
    order = {
        "Total optimum": 0,
        "Peak optimum": 1,
        "Cost-balanced": 2,
        "Heating-preserving": 3,
        "Best N=4": 4,
        "Best N=12": 5,
    }
    rows = [["方案类型", "布局编号", "树木数", "总HVAC变化", "峰值冷负荷变化", "采暖变化"]]
    for row in verify.assign(order=verify["representative_type"].map(order)).sort_values("order").itertuples():
        rows.append(
            [
                str(row.representative_type),
                str(row.layout_id),
                str(int(row.N_tree)),
                f"{float(row.verified_annual_total_hvac_kwh_pct_change):+.2f}%",
                f"{float(row.verified_peak_cooling_kw_pct_change):+.2f}%",
                f"{float(row.verified_annual_heating_kwh_pct_change):+.2f}%",
            ]
        )
    return rows


def main() -> None:
    doc = Document(INPUT_DOCX)
    summary = pd.read_csv(SUMMARY_CSV)
    metrics = pd.read_csv(METRICS_CSV)
    verify = pd.read_csv(VERIFY_CSV)

    heading_36 = find_heading(doc, "3.6")
    heading_4 = find_heading(doc, "4 讨论")
    heading_36.text = "3.6 复杂办公原型的目标建筑级适应性检验"
    for run in heading_36.runs:
        set_run_font(run, 12.0, True)
    clear_between(doc, heading_36, heading_4)

    n_candidates = summary_value(summary, "Geometry-band candidate tree positions")
    n_zones = summary_value(summary, "CoA thermal zones")
    n_windows = summary_value(summary, "CoA windows")
    n_training = summary_value(summary, "EnergyPlus training layouts")
    n_random = summary_value(summary, "Random stratified EnergyPlus layouts")
    n_pool = summary_value(summary, "Optimization candidate pool")
    n_pareto = summary_value(summary, "Predicted Pareto candidates")
    n_reps = summary_value(summary, "Selected representative layouts")

    p1 = (
        "为了检验本文方法是否可以用于更复杂的建筑形体和热区划分，本研究进一步采用 CoA 南京办公建筑原型进行目标建筑级适应性检验。"
        "该模型来自中国办公建筑原型模型库，具有非单一矩形外轮廓、凹陷边界、更多外墙片段和更细碎的 room-outline 热区。"
        "因此，它不适合继续沿用主模型中完全按规则东、南、西、北立面生成树位的逻辑。"
        "本研究在该建筑上改用几何种植带方法：沿外轮廓、凹陷边界和外角点生成候选树位，并把局部墙面朝向作为候选点属性和抽样约束。"
        "动态超图仍按同一原则构建，即由树位、窗面、热区和时间组之间的遮阳路径形成特征。"
    )
    p2 = (
        f"图 14 给出了 CoA 原型的几何表达。该建筑共识别出 {n_zones} 个热区和 {n_windows} 个窗面。"
        f"为了便于与后续热区级结果对应，图中分别给出三层热区编号；一层平面同时显示 {n_candidates} 个候选树位。"
        "候选点均位于建筑外部种植带，角点、外轮廓和凹陷边界在图中被保留，而不再被强行合并为单一全局立面。"
        "这种表达方式比单纯散点图更适合复杂外轮廓，因为它能够直接说明候选树位、窗面和热区之间的几何关系。"
    )
    p3 = (
        f"训练数据由 {n_training} 个 EnergyPlus 全年样本组成，其中 {n_random} 个为分层随机布局，另有 1 个无树基准。"
        "随机样本按树木数量、近远距离和局部朝向覆盖进行分层，以避免复杂外轮廓下某些方向或角部树位被系统性遗漏。"
        f"代理优化阶段进一步生成 {n_pool} 个候选布局，并重新构建目标建筑专属的 ray-traced 动态超图特征。"
        "这里的“目标建筑专属”并不表示方法改变，而是指候选树位、窗面采样点、窗-热区归属关系和季节时段遮阳权重均在 CoA 建筑上重新计算。"
    )
    p4 = (
        f"目标建筑代理模型在测试集上的表现为：{metrics_text(metrics)}。"
        "四个目标的 R² 均高于 0.97，说明在候选点逻辑、窗户分布和热区划分明显变化后，动态超图特征仍能支持稳定预测。"
        "采暖目标的 RMSE 高于冷负荷和峰值冷负荷，这与植物遮阳问题的物理特征一致：冷负荷和峰值冷负荷主要受窗太阳得热削减控制，"
        "而采暖能耗还受到冬季太阳得热、内热、围护结构热惯性和运行时段共同影响。"
    )
    p5 = (
        f"优化候选池中共有 {n_pareto} 个布局位于预测 Pareto 集。"
        f"在此基础上，本文结合总能耗最优、峰值最优、成本平衡、采暖保护和固定树木数量表现，筛选出 {n_reps} 个代表方案进行 EnergyPlus 复算。"
        f"复算误差较小：{verification_error_text(verify)}。"
        "这说明该代理模型不仅能在测试集上保持较高拟合度，也能为复杂形体中的优化筛选提供可靠排序。"
    )
    p6 = (
        "图 16 展示了 6 类代表性优化布局。复杂外轮廓中仍存在高价值树位，但最优解并不只是简单增加树木数量。"
        "16 棵树方案通常给出更强的总能耗降低和峰值冷负荷削减；8 棵树的成本平衡方案已经获得接近的削峰收益；"
        "4 棵树方案虽然总收益较小，但仍能识别少数高价值位置。"
        "这说明动态超图在复杂建筑中的作用不是替代 EnergyPlus，而是在有限物理模拟样本基础上，把树木-窗户-热区-时段关系转化为可搜索的优化空间。"
    )
    p7 = (
        "需要强调的是，本节展示的是目标建筑级再训练后的适应性，而不是把 Medium Office 主模型直接零样本迁移到 CoA 原型。"
        "当建筑外轮廓、窗户位置和热区划分发生明显变化时，候选点编号和简单方位统计不再具有稳定含义。"
        "相反，ray-traced 动态超图可以在目标建筑上重新定义遮阳路径：每个候选树位通过实际太阳方向、窗面采样点和窗-热区归属关系，与对应热区和季节时段重新建立连接。"
        "因此，该方法具有目标建筑级适应性，但仍需要为新的复杂建筑重新生成样本并训练代理模型。"
    )

    add_paragraph_before(heading_4, p1)
    add_picture_before(heading_4, FIG_GEOM, 6.8)
    add_paragraph_before(
        heading_4,
        "图 14 CoA 复杂办公原型的几何、窗位、逐层热区和候选树位。a，建筑三维轴测图，蓝色为窗面，屋面颜色表示顶层热区分块。b，按朝向投影的外立面窗面分布。c，一层热区编号和候选树位编号。d-e，二层和三层热区编号。候选树位均位于建筑外部种植带，编号用于与后续优化布局和热区结果对应。",
        caption=True,
    )
    add_paragraph_before(heading_4, p2)
    add_table_before(
        heading_4,
        [
            ["项目", "取值"],
            ["热区数量", str(n_zones)],
            ["窗面数量", str(n_windows)],
            ["候选树位数量", str(n_candidates)],
            ["EnergyPlus 训练样本", str(n_training)],
            ["分层随机样本", str(n_random)],
            ["优化候选池", str(n_pool)],
            ["预测 Pareto 候选", str(n_pareto)],
            ["复算代表方案", str(n_reps)],
        ],
    )
    add_paragraph_before(heading_4, "表 9 CoA 复杂办公原型适应性检验的数据规模。", caption=True)
    add_paragraph_before(heading_4, p3)
    add_paragraph_before(heading_4, p4)
    add_picture_before(heading_4, FIG_VERIFY, 6.6)
    add_paragraph_before(
        heading_4,
        "图 15 CoA 目标建筑代理模型与优化复算验证。a，代理预测值与 EnergyPlus 复算值的对比。b，代表方案的预测误差。c，复算后的总 HVAC 与峰值冷负荷权衡。d，不同代表方案下的热区级冷负荷降低。",
        caption=True,
    )
    add_paragraph_before(heading_4, p5)
    add_picture_before(heading_4, FIG_LAYOUTS, 6.8)
    add_paragraph_before(
        heading_4,
        "图 16 CoA 代表优化布局。每个子图显示一类经代理筛选并由 EnergyPlus 复算的代表方案。灰色点为候选树位，彩色圆点为被选树位；标题给出布局编号、树木数量以及相对无树基准的总 HVAC、峰值冷负荷和采暖能耗变化。",
        caption=True,
    )
    add_table_before(heading_4, verification_table_rows(verify))
    add_paragraph_before(heading_4, "表 10 CoA 代表优化方案的 EnergyPlus 复算结果。负值表示相对无树基准降低。", caption=True)
    add_paragraph_before(heading_4, p6)
    add_paragraph_before(heading_4, p7)

    doc.save(OUTPUT_DOCX)
    shutil.copy2(OUTPUT_DOCX, OUTPUT_DOCX_CN)
    REPORT_MD.parent.mkdir(parents=True, exist_ok=True)
    REPORT_MD.write_text("\n\n".join([p1, p2, p3, p4, p5, p6, p7]), encoding="utf-8")
    print(f"Wrote {OUTPUT_DOCX}")
    print(f"Wrote {OUTPUT_DOCX_CN}")


if __name__ == "__main__":
    main()
