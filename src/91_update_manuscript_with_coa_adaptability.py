"""Update the manuscript with the CoA complex-form adaptability analysis."""

from __future__ import annotations

import shutil
from pathlib import Path

import pandas as pd
from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.shared import Inches, Pt


PROJECT_ROOT = Path(__file__).resolve().parents[1]
WORK_ROOT = PROJECT_ROOT.parent
DOC_DIR = WORK_ROOT / "output" / "doc"
INPUT_DOCX = DOC_DIR / "formal_manuscript_reorganized_coa_full_method.docx"
OUTPUT_DOCX = DOC_DIR / "formal_manuscript_reorganized_coa_adaptability_updated.docx"
OUTPUT_DOCX_CN = DOC_DIR / "动态超图植物配置优化_正式论文整理稿_CoA复杂形体适应性更新.docx"

FIG_ADAPT = PROJECT_ROOT / "outputs" / "figures" / "nature_coa_complex_adaptability.png"
SUMMARY_CSV = PROJECT_ROOT / "outputs" / "tables" / "coa_complex_adaptability_summary.csv"
METRICS_CSV = PROJECT_ROOT / "outputs" / "tables" / "coa_full_surrogate_metrics.csv"
LAYOUTS_CSV = PROJECT_ROOT / "data" / "complex_geometry" / "coa_full_method" / "coa_full_layout_samples.csv"
PRED_CSV = PROJECT_ROOT / "outputs" / "tables" / "coa_full_optimization_candidate_predictions.csv"
REPS_CSV = PROJECT_ROOT / "outputs" / "tables" / "coa_full_optimization_representatives.csv"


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


def paragraph_index(doc: Document, target) -> int:
    for idx, para in enumerate(doc.paragraphs):
        if para._p is target._p:
            return idx
    raise ValueError("Paragraph not found")


def set_run_font(run, size: float | None = None, bold: bool | None = None) -> None:
    run.font.name = "Times New Roman"
    if size is not None:
        run.font.size = Pt(size)
    if bold is not None:
        run.bold = bold


def add_paragraph_before(anchor, text: str, style: str | None = None):
    para = anchor.insert_paragraph_before(text)
    if style:
        para.style = style
    for run in para.runs:
        set_run_font(run, 10.5)
    return para


def add_picture_before(anchor, image_path: Path, width_inches: float) -> None:
    paragraph = anchor.insert_paragraph_before("")
    paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = paragraph.add_run()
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
                for run in paragraph.runs:
                    set_run_font(run, 9.0, bold=(r_idx == 0))
    anchor._p.addprevious(table._tbl)


def item_value(summary: pd.DataFrame, item: str) -> int:
    return int(summary.loc[summary["item"].eq(item), "value"].iloc[0])


def representative_label(label: str) -> str:
    mapping = {
        "Total optimum": "总能耗最优",
        "Peak optimum": "峰值冷负荷最优",
        "Cost-balanced": "少树成本平衡",
        "Heating-preserving": "采暖保护型",
    }
    if label.startswith("Best N="):
        return f"{label.replace('Best ', '')} 最优"
    return mapping.get(label, label)


def update_discussion(doc: Document, summary: pd.DataFrame) -> None:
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
        f"CoA 复杂办公原型的补充检验进一步表明，该流程可以扩展到更细碎的 room-outline 外轮廓和更多热区：目标建筑中包含 "
        f"{item_value(summary, 'CoA thermal zones')} 个热区、{item_value(summary, 'CoA windows')} 个窗面和 "
        f"{item_value(summary, 'Geometry-band candidate tree positions')} 个几何种植带候选树位，仍可重新构建 ray-traced 动态超图、训练代理模型并进行候选池优化。"
        "不过，这种适应性不是零样本泛化。复杂形体下应在目标建筑上重新生成候选树位、重新计算树木-窗户-热区-时段关系，并使用目标建筑级 EnergyPlus 样本进行再训练。"
    )
    for run in first_body.runs:
        set_run_font(run, 10.5)


def update_conclusion(doc: Document) -> None:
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
    if "CoA 复杂办公原型检验" not in first_body.text:
        first_body.text = (
            first_body.text
            + "第五，CoA 复杂办公原型检验显示，当候选树位和动态超图在目标建筑上重新构建时，该方法可以用于非矩形外轮廓和多热区建筑的优化筛选；"
            "这说明方法具有目标建筑级适应性，但不等同于无需再训练的跨建筑零样本泛化。"
        )
    for run in first_body.runs:
        set_run_font(run, 10.5)


def main() -> None:
    doc = Document(INPUT_DOCX)
    summary = pd.read_csv(SUMMARY_CSV)
    metrics = pd.read_csv(METRICS_CSV)
    layouts = pd.read_csv(LAYOUTS_CSV)
    pred = pd.read_csv(PRED_CSV)
    reps = pd.read_csv(REPS_CSV)

    heading_36 = find_heading(doc, "3.6")
    heading_4 = find_heading(doc, "4 讨论")
    heading_36.text = "3.6 复杂办公原型的适应性检验"
    for run in heading_36.runs:
        set_run_font(run, 12.0, bold=True)
    clear_between(doc, heading_36, heading_4)

    n_candidates = item_value(summary, "Geometry-band candidate tree positions")
    n_zones = item_value(summary, "CoA thermal zones")
    n_windows = item_value(summary, "CoA windows")
    n_training = item_value(summary, "EnergyPlus training layouts")
    n_random = item_value(summary, "Random stratified EnergyPlus layouts")
    n_pool = item_value(summary, "Optimization candidate pool")
    n_pareto = item_value(summary, "Predicted Pareto candidates")
    n_reps = item_value(summary, "Selected representative layouts")

    add_paragraph_before(
        heading_4,
        (
            "为了检验本文方法是否可以用于更复杂的建筑形体和热区划分，本研究进一步采用 CoA 南京办公建筑原型进行适应性检验。"
            "该模型来自中国办公建筑原型模型库，具有非单一矩形外轮廓、凹陷边界、更多外墙片段和更细碎的 room-outline 热区。"
            "因此，它不适合继续沿用主模型中按规则东、南、西、北立面生成树位的逻辑。本文在该建筑上改用几何种植带方法："
            "沿外轮廓、凹陷边界和外角点分别生成候选树位，并把局部墙面方向仅作为元数据，而不再作为布局分层的主标签。"
        ),
    )
    add_paragraph_before(
        heading_4,
        (
            f"CoA 原型共识别出 {n_zones} 个热区和 {n_windows} 个窗面，并生成 {n_candidates} 个候选树位。"
            f"训练数据由 {n_training} 个 EnergyPlus 全年样本组成，其中 {n_random} 个为分层随机布局，另有 1 个无树基准。"
            "由于本节的目的不是解释单一机制，而是检验完整流程能否在复杂形体上运行，因此不再设置机制型典型布局。"
            "代理优化阶段进一步生成较大的候选池，并使用目标建筑专属的 ray-traced 动态超图特征进行快速筛选。"
        ),
    )

    table9 = [
        ["项目", "取值"],
        ["CoA 热区数量", str(n_zones)],
        ["窗面数量", str(n_windows)],
        ["候选树位数量", str(n_candidates)],
        ["EnergyPlus 训练样本", str(n_training)],
        ["分层随机样本", str(n_random)],
        ["优化候选池", str(n_pool)],
        ["预测 Pareto 候选", str(n_pareto)],
        ["代表优化方案", str(n_reps)],
    ]
    add_paragraph_before(heading_4, "表 9 CoA 复杂办公原型适应性检验的数据规模。")
    add_table_before(heading_4, table9)

    test = metrics[metrics["split"].eq("test")].copy()
    metric_text = "；".join(f"{row.target_label} RMSE={float(row.RMSE):.3f}, R²={float(row.R2):.3f}" for row in test.itertuples())
    add_paragraph_before(
        heading_4,
        (
            f"目标建筑专属代理模型在 72 个测试样本上的表现为：{metric_text}。"
            "可以看到，冷负荷、总 HVAC 和峰值冷负荷的误差均保持在较低水平，采暖目标的误差相对较高，但仍具有较高的 R²。"
            "这与植物遮阳问题的物理特征一致：夏季和峰值冷负荷主要受窗太阳得热削减控制，而采暖能耗还受到冬季太阳得热、内热、围护结构热惯性和运行时段共同影响。"
        ),
    )
    add_picture_before(heading_4, FIG_ADAPT, 6.55)
    add_paragraph_before(
        heading_4,
        (
            "图 14 CoA 复杂办公原型的适应性检验。a，复杂外轮廓与几何种植带候选树位。候选点按外轮廓、凹陷边界和外角点分组，避免在复杂形体中强行使用全局立面标签。"
            "b，目标建筑专属代理模型在测试集上的 RMSE 和 R²。c，2400 个优化候选布局的代理预测结果，空心点为预测 Pareto 候选，星号为筛选出的代表方案。"
            "d，36 个热区在不同树木数量下的 EnergyPlus 热区级中位冷负荷降低。该热图来自训练样本的热区级 EnergyPlus 输出，用于说明复杂热区响应的空间异质性。"
        ),
    )

    add_paragraph_before(
        heading_4,
        (
            f"优化候选池包含 {n_pool} 个布局，其中 {n_pareto} 个位于预测 Pareto 集。"
            "代理模型没有简单地把所有最优方案推向同一种树木数量，而是在总能耗降低、峰值冷负荷削减和采暖惩罚之间形成权衡。"
            "从候选池分布看，树木数量增加通常可以带来更强的冷负荷和削峰收益，但也更容易增加冬季采暖能耗。"
            "因此，对于复杂办公原型，优化结果仍应以 Pareto 方案族的形式解释，而不是只报告单一最优点。"
        ),
    )

    table10 = [["类型", "布局编号", "树木数", "种植带类型", "距离模式", "总 HVAC 变化 (%)", "峰值冷负荷变化 (%)", "采暖变化 (%)"]]
    for row in reps.itertuples():
        table10.append(
            [
                representative_label(str(row.representative_type)),
                str(row.layout_id),
                str(int(row.N_tree)),
                str(row.context_pattern),
                str(row.distance_pattern),
                f"{float(row.pred_annual_total_hvac_kwh_pct_change):.2f}",
                f"{float(row.pred_peak_cooling_kw_pct_change):.2f}",
                f"{float(row.pred_annual_heating_kwh_pct_change):.2f}",
            ]
        )
    add_paragraph_before(heading_4, "表 10 代理模型筛选出的 CoA 代表优化方案。数值为代理模型预测值，负值表示相对无树基准降低。")
    add_table_before(heading_4, table10)

    total_best = reps.loc[reps["representative_type"].eq("Total optimum")].iloc[0]
    peak_best = reps.loc[reps["representative_type"].eq("Peak optimum")].iloc[0]
    cost_best = reps.loc[reps["representative_type"].eq("Cost-balanced")].iloc[0]
    add_paragraph_before(
        heading_4,
        (
            f"代表方案进一步说明了该方法在复杂形体上的适应性。总能耗最优方案 {total_best.layout_id} 使用 {int(total_best.N_tree)} 棵树，"
            f"预测总 HVAC 降低 {abs(float(total_best.pred_annual_total_hvac_kwh_pct_change)):.2f}%，峰值冷负荷降低 {abs(float(total_best.pred_peak_cooling_kw_pct_change)):.2f}%，"
            f"但采暖能耗增加 {float(total_best.pred_annual_heating_kwh_pct_change):.2f}%。"
            f"峰值冷负荷最优方案 {peak_best.layout_id} 的削峰幅度更高，达到 {abs(float(peak_best.pred_peak_cooling_kw_pct_change)):.2f}%。"
            f"少树成本平衡方案 {cost_best.layout_id} 仅使用 {int(cost_best.N_tree)} 棵树，仍能预测实现 {abs(float(cost_best.pred_annual_total_hvac_kwh_pct_change)):.2f}% 的总 HVAC 降低。"
            "这些结果表明，复杂外轮廓中仍存在高价值树位，但其价值需要通过树木-窗户-热区-时段关系来识别。"
        ),
    )
    add_paragraph_before(
        heading_4,
        (
            "需要强调的是，本节展示的是目标建筑级再训练后的适应性，而不是把 Medium Office 主模型直接迁移到 CoA 原型。"
            "当建筑外轮廓、窗户位置和热区划分发生明显变化时，候选点编号和简单方位统计都不再具有稳定含义。"
            "相反，ray-traced 动态超图可以在目标建筑上重新定义遮阳路径：每个候选树位通过实际太阳方向、窗面采样点和窗-热区归属关系，与对应热区和季节时段相连。"
            "因此，该方法对复杂形体的适应性来自重新构建物理关系，而不是依赖原建筑的固定点位编码。"
        ),
    )

    update_discussion(doc, summary)
    update_conclusion(doc)
    doc.save(OUTPUT_DOCX)
    shutil.copy2(OUTPUT_DOCX, OUTPUT_DOCX_CN)
    print(OUTPUT_DOCX)
    print(OUTPUT_DOCX_CN)


if __name__ == "__main__":
    main()
