"""Update the manuscript with final CoA complex-form adaptability results.

This script replaces Section 3.6 and refreshes the first Discussion and
Conclusion paragraphs using the latest 601-sample CoA experiment.
"""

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

INPUT_DOCX = DOC_DIR / "formal_manuscript_reorganized_coa_adaptability_updated.docx"
OUTPUT_DOCX = DOC_DIR / "formal_manuscript_reorganized_coa_adaptability_final.docx"
OUTPUT_DOCX_CN = DOC_DIR / "动态超图植物配置优化_正式论文整理稿_CoA复杂形体适应性最终版.docx"

FIG_ADAPT = PROJECT_ROOT / "outputs" / "figures" / "nature_coa_complex_adaptability.png"
FIG_VERIFY = PROJECT_ROOT / "outputs" / "figures" / "nature_coa_full_optimization_verification.png"
SUMMARY_CSV = PROJECT_ROOT / "outputs" / "tables" / "coa_complex_adaptability_summary.csv"
METRICS_CSV = PROJECT_ROOT / "outputs" / "tables" / "coa_full_surrogate_metrics.csv"
VERIFY_CSV = PROJECT_ROOT / "outputs" / "tables" / "coa_full_optimization_verification_results.csv"
REPORT_MD = PROJECT_ROOT / "outputs" / "reports" / "coa_complex_adaptability_final_text.md"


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


def paragraph_index(doc: Document, target) -> int:
    for idx, para in enumerate(doc.paragraphs):
        if para._p is target._p:
            return idx
    raise ValueError("Paragraph not found")


def clear_between(doc: Document, start_para, end_para) -> None:
    body = doc.element.body
    children = list(body)
    start_idx = children.index(start_para._p)
    end_idx = children.index(end_para._p)
    for element in children[start_idx + 1 : end_idx]:
        body.remove(element)


def add_paragraph_before(anchor, text: str, *, style: str | None = None, caption: bool = False):
    para = anchor.insert_paragraph_before(text)
    if style:
        para.style = style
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
            cell.text = value
            for paragraph in cell.paragraphs:
                paragraph.paragraph_format.first_line_indent = Pt(0)
                paragraph.paragraph_format.space_after = Pt(0)
                for run in paragraph.runs:
                    set_run_font(run, 8.5, bold=(r_idx == 0))
    anchor._p.addprevious(table._tbl)


def item_value(summary: pd.DataFrame, item: str) -> int:
    return int(summary.loc[summary["item"].eq(item), "value"].iloc[0])


def role_label(role: str) -> str:
    mapping = {
        "Total optimum": "总能耗最优",
        "Peak optimum": "峰值冷负荷最优",
        "Cost-balanced": "成本平衡",
        "Heating-preserving": "采暖保护",
        "Best N=4": "N=4 最优",
        "Best N=12": "N=12 最优",
    }
    return mapping.get(role, role)


def format_metric_text(metrics: pd.DataFrame) -> str:
    order = ["Cooling", "Heating", "Total HVAC", "Peak cooling"]
    metric_by_label = metrics.set_index("target_label")
    parts = []
    for label in order:
        row = metric_by_label.loc[label]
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


def replace_discussion_opening(doc: Document, summary: pd.DataFrame, metrics: pd.DataFrame) -> None:
    heading = find_heading(doc, "4 讨论")
    first_body = None
    for para in doc.paragraphs[paragraph_index(doc, heading) + 1 :]:
        if para.style.name.startswith("Heading"):
            break
        if para.text.strip():
            first_body = para
            break
    if first_body is None:
        return
    first_body.text = (
        "本文结果说明，动态超图的价值不只在于提高预测精度，更在于把植物布局的能耗影响拆解为可解释的空间和时间路径。"
        "与固定候选点编码相比，动态超图不依赖某一组点位编号；与普通布局统计相比，它保留了树木、窗户、热区和季节时段之间的高阶关系。"
        f"CoA 复杂办公原型的补充检验进一步表明，该流程可以扩展到更细碎的 room-outline 外轮廓和更多热区：目标建筑包含 "
        f"{item_value(summary, 'CoA thermal zones')} 个热区、{item_value(summary, 'CoA windows')} 个窗面和 "
        f"{item_value(summary, 'Geometry-band candidate tree positions')} 个几何种植带候选树位。"
        f"在 {item_value(summary, 'EnergyPlus training layouts')} 个目标建筑级 EnergyPlus 样本上再训练后，四个预测目标的测试集 R² 均不低于 "
        f"{metrics['R2'].min():.3f}，说明模型可以在非矩形外轮廓和多热区建筑中重新建立有效的 tree-window-zone-time 关系。"
        "不过，这种适应性不是零样本泛化。复杂形体下应在目标建筑上重新生成候选树位、重新计算树木-窗户-热区-时段关系，并使用目标建筑级 EnergyPlus 样本进行再训练。"
    )
    style_paragraph(first_body)


def replace_conclusion_opening(doc: Document) -> None:
    heading = find_heading(doc, "5 结论")
    first_body = None
    for para in doc.paragraphs[paragraph_index(doc, heading) + 1 :]:
        if para.style.name.startswith("Heading"):
            break
        if para.text.strip():
            first_body = para
            break
    if first_body is None:
        return
    first_body.text = (
        "本文提出并验证了一种基于动态超图的建筑周边植物配置优化方法。以南京中型办公楼为主实验对象，研究表明："
        "第一，植物遮阳能够稳定降低冷负荷、总 HVAC 和峰值冷负荷，但会增加采暖负荷，且树木数量增加后边际收益递减。"
        "第二，年平滑 ray-traced 动态超图代理模型能够以较低误差预测 EnergyPlus 全年模拟结果，并保持较好的 Pareto 筛选一致性。"
        "第三，机制解释显示，不同立面和时间组承担不同角色：南向遮阳主要影响采暖惩罚，西向热区全年冷负荷响应最强，东向窗遮阳对当前上午峰值冷负荷更敏感。"
        "第四，代理优化得到的代表布局经 EnergyPlus 复算验证，能够在总能耗降低、削峰和采暖惩罚控制之间形成可解释的权衡。"
        "第五，CoA 复杂办公原型检验显示，当候选树位和动态超图在目标建筑上重新构建并再训练时，该方法可以用于非矩形外轮廓和多热区建筑的优化筛选；"
        "这说明方法具有目标建筑级适应性，但不等同于无需再训练的跨建筑零样本泛化。"
    )
    style_paragraph(first_body)


def write_section_text_report(text_blocks: list[str]) -> None:
    REPORT_MD.parent.mkdir(parents=True, exist_ok=True)
    REPORT_MD.write_text("\n\n".join(text_blocks) + "\n", encoding="utf-8")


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

    n_candidates = item_value(summary, "Geometry-band candidate tree positions")
    n_zones = item_value(summary, "CoA thermal zones")
    n_windows = item_value(summary, "CoA windows")
    n_training = item_value(summary, "EnergyPlus training layouts")
    n_random = item_value(summary, "Random stratified EnergyPlus layouts")
    n_pool = item_value(summary, "Optimization candidate pool")
    n_pareto = item_value(summary, "Predicted Pareto candidates")
    n_reps = item_value(summary, "Selected representative layouts")

    p1 = (
        "为了检验本文方法是否可以用于更复杂的建筑形体和热区划分，本研究进一步采用 CoA 南京办公建筑原型进行目标建筑级适应性检验。"
        "该模型来自中国办公建筑原型模型库，具有非单一矩形外轮廓、凹陷边界、更多外墙片段和更细碎的 room-outline 热区。"
        "因此，它不适合继续沿用主模型中按规则东、南、西、北立面生成树位的逻辑。"
        "本研究在该建筑上改用几何种植带方法：沿外轮廓、凹陷边界和外角点生成候选树位，并将局部墙面朝向作为候选点属性和抽样约束，而不是把全局方位作为唯一分层标签。"
    )
    p2 = (
        f"CoA 原型共识别出 {n_zones} 个热区和 {n_windows} 个窗面，并生成 {n_candidates} 个候选树位。"
        f"训练数据由 {n_training} 个 EnergyPlus 全年样本组成，其中 {n_random} 个为分层随机布局，另有 1 个无树基准。"
        "随机样本按树木数量、近远距离和局部朝向覆盖进行分层，以避免复杂外轮廓下某些方向或角部树位被系统性遗漏。"
        f"代理优化阶段进一步生成 {n_pool} 个候选布局，并重新构建目标建筑专属的 ray-traced 动态超图特征。"
        "这里的“专属”并不表示方法改变，而是指候选树位、窗面采样点、窗-热区归属关系和季节时段遮阳权重均在 CoA 建筑上重新计算。"
    )
    p3 = (
        f"目标建筑代理模型在测试集上的表现为：{format_metric_text(metrics)}。"
        "四个目标的 R² 均高于 0.97，说明在候选点逻辑、窗户分布和热区划分明显变化后，动态超图特征仍然能够支持稳定预测。"
        "采暖目标的 RMSE 高于冷负荷和峰值冷负荷，这与植物遮阳问题的物理特征一致：夏季和峰值冷负荷主要受窗太阳得热削减控制，而采暖能耗还受到冬季太阳得热、内热、围护结构热惯性和运行时段共同影响。"
    )
    p4 = (
        f"优化候选池中共有 {n_pareto} 个布局位于预测 Pareto 集，并从中筛选出 {n_reps} 个代表方案进行 EnergyPlus 复算。"
        f"复算结果显示，代理模型在代表方案上的误差较小：{verification_error_text(verify)}。"
        "因此，该代理模型不仅能在测试集上保持较高拟合度，也能为复杂形体中的优化筛选提供可靠排序。"
    )
    p5 = (
        "复算后的代表方案显示，复杂外轮廓中仍存在高价值树位，但最优解并不只是简单增加树木数量。"
        "16 棵树方案通常给出更强的总能耗降低和峰值冷负荷削减；8 棵树的成本平衡方案则已经获得接近的削峰收益；4 棵树方案虽然总收益较小，但仍能识别少数高价值位置。"
        "这说明动态超图在复杂建筑中的作用不是替代 EnergyPlus，而是在有限物理模拟样本基础上，把树木-窗户-热区-时段关系转化为可搜索的优化空间。"
    )
    p6 = (
        "需要强调的是，本节展示的是目标建筑级再训练后的适应性，而不是把 Medium Office 主模型直接迁移到 CoA 原型。"
        "当建筑外轮廓、窗户位置和热区划分发生明显变化时，候选点编号和简单方位统计都不再具有稳定含义。"
        "相反，ray-traced 动态超图可以在目标建筑上重新定义遮阳路径：每个候选树位通过实际太阳方向、窗面采样点和窗-热区归属关系，与对应热区和季节时段相连。"
        "因此，该方法对复杂形体的适应性来自重新构建物理关系，而不是依赖原建筑的固定点位编码。"
    )

    for text in [p1, p2]:
        add_paragraph_before(heading_4, text)

    table9 = [
        ["项目", "数值", "说明"],
        ["热区数量", str(n_zones), "room-outline 热区划分"],
        ["窗面数量", str(n_windows), "用于 tree-window-zone 关系重建"],
        ["候选树位", str(n_candidates), "几何种植带候选点"],
        ["EnergyPlus 样本", str(n_training), "含 1 个无树基准"],
        ["分层随机样本", str(n_random), "按树木数量、距离和局部朝向覆盖分层"],
        ["优化候选池", str(n_pool), "由代理模型快速筛选"],
        ["预测 Pareto 候选", str(n_pareto), "三目标权衡候选"],
        ["复算代表方案", str(n_reps), "回到 EnergyPlus 全年复算"],
    ]
    add_paragraph_before(heading_4, "表 9 CoA 复杂办公原型适应性检验的数据规模。", caption=True)
    add_table_before(heading_4, table9)

    add_paragraph_before(heading_4, p3)
    add_picture_before(heading_4, FIG_ADAPT, 6.55)
    add_paragraph_before(
        heading_4,
        (
            "图 14 CoA 复杂办公原型的目标建筑级适应性检验。"
            "a，复杂外轮廓与几何种植带候选树位，填充区域表示建筑占地，候选点位于外部种植带而不是建筑内部。"
            "b，目标建筑专属代理模型在测试集上的 RMSE 和 R²。"
            "c，2400 个优化候选布局的代理预测结果，空心点为预测 Pareto 候选，星号为筛选出的代表方案。"
            "d，36 个热区在不同树木数量下的 EnergyPlus 热区级中位冷负荷降低，说明复杂热区响应存在明显空间异质性。"
        ),
        caption=True,
    )

    add_paragraph_before(heading_4, p4)
    add_picture_before(heading_4, FIG_VERIFY, 6.35)
    add_paragraph_before(
        heading_4,
        (
            "图 15 CoA 代表优化方案的 EnergyPlus 复算验证。"
            "a，代理预测值与 EnergyPlus 复算值的对比，点越接近 1:1 线表示预测越可靠。"
            "b，6 个代表方案的复算总 HVAC 和峰值冷负荷降低幅度。"
        ),
        caption=True,
    )

    order = ["Total optimum", "Peak optimum", "Cost-balanced", "Heating-preserving", "Best N=4", "Best N=12"]
    verify["role_order"] = verify["representative_type"].map({role: idx for idx, role in enumerate(order)}).fillna(99)
    verify = verify.sort_values("role_order")
    table10 = [["类型", "布局编号", "树木数", "总 HVAC 变化 (%)", "峰值冷负荷变化 (%)", "采暖变化 (%)"]]
    for row in verify.itertuples():
        table10.append(
            [
                role_label(str(row.representative_type)),
                str(row.layout_id),
                str(int(row.N_tree)),
                f"{float(row.verified_annual_total_hvac_kwh_pct_change):.2f}",
                f"{float(row.verified_peak_cooling_kw_pct_change):.2f}",
                f"{float(row.verified_annual_heating_kwh_pct_change):.2f}",
            ]
        )
    add_paragraph_before(heading_4, "表 10 CoA 代表优化方案的 EnergyPlus 复算结果。负值表示相对无树基准降低。", caption=True)
    add_table_before(heading_4, table10)
    add_paragraph_before(heading_4, p5)
    add_paragraph_before(heading_4, p6)

    replace_discussion_opening(doc, summary, metrics)
    replace_conclusion_opening(doc)

    doc.save(OUTPUT_DOCX)
    shutil.copy2(OUTPUT_DOCX, OUTPUT_DOCX_CN)
    write_section_text_report(["# 3.6 复杂办公原型的目标建筑级适应性检验", p1, p2, p3, p4, p5, p6])

    print(OUTPUT_DOCX)
    print(OUTPUT_DOCX_CN)
    print(REPORT_MD)


if __name__ == "__main__":
    main()
