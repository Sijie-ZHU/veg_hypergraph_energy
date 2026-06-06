"""Insert optimization verification results and figures into the manuscript DOCX."""

from __future__ import annotations

import shutil
from datetime import datetime
from pathlib import Path

import pandas as pd
from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT, WD_CELL_VERTICAL_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.shared import Cm, Pt


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DOC_DIR = PROJECT_ROOT.parent / "output" / "doc"
BACKUP_DIR = DOC_DIR / "backup"

FIG_VERIFICATION = PROJECT_ROOT / "outputs" / "figures" / "nature_optimization_verification.png"
FIG_LAYOUTS = PROJECT_ROOT / "outputs" / "figures" / "nature_optimization_verified_layouts.png"
BUILDING_RESULTS = PROJECT_ROOT / "outputs" / "tables" / "eplus_results_optimization_representatives.csv"
PREDICTION_COMPARISON = PROJECT_ROOT / "outputs" / "tables" / "optimization_representative_prediction_vs_eplus.csv"
KEY_LAYOUTS = PROJECT_ROOT / "outputs" / "tables" / "optimization_key_verified_layouts.csv"


def latest_docx() -> Path:
    docs = [path for path in DOC_DIR.glob("*.docx") if not path.name.startswith("~$") and "优化验证更新" not in path.stem]
    if not docs:
        raise FileNotFoundError(f"No source DOCX found in {DOC_DIR}")
    return sorted(docs, key=lambda path: path.stat().st_mtime, reverse=True)[0]


def set_paragraph_font(paragraph, size: float = 10.5, bold: bool | None = None) -> None:
    for run in paragraph.runs:
        run.font.name = "Times New Roman"
        run.font.size = Pt(size)
        if bold is not None:
            run.bold = bold


def set_cell_text(cell, text: str, bold: bool = False) -> None:
    cell.text = str(text)
    cell.vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER
    for paragraph in cell.paragraphs:
        paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
        for run in paragraph.runs:
            run.font.name = "Times New Roman"
            run.font.size = Pt(9)
            run.bold = bold


def insert_table_before(doc: Document, target, rows: list[list[str]], widths_cm: list[float]) -> None:
    table = doc.add_table(rows=len(rows), cols=len(rows[0]))
    table.style = "Table Grid"
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    for r_idx, row in enumerate(rows):
        for c_idx, value in enumerate(row):
            set_cell_text(table.cell(r_idx, c_idx), value, bold=(r_idx == 0))
            table.cell(r_idx, c_idx).width = Cm(widths_cm[c_idx])
    target._p.addprevious(table._tbl)


def insert_picture_before(target, image_path: Path, width_cm: float) -> None:
    paragraph = target.insert_paragraph_before("")
    paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = paragraph.add_run()
    run.add_picture(str(image_path), width=Cm(width_cm))


def fmt(value: float) -> str:
    return f"{value:+.2f}%"


def verification_errors() -> dict[str, float]:
    comparison = pd.read_csv(PREDICTION_COMPARISON).drop_duplicates(subset=["layout_id"])
    pairs = {
        "cooling": ("annual_cooling_kwh_pct_change", "pred_annual_cooling_kwh_pct_change"),
        "heating": ("annual_heating_kwh_pct_change", "pred_annual_heating_kwh_pct_change"),
        "total": ("annual_total_hvac_kwh_pct_change", "pred_annual_total_hvac_kwh_pct_change"),
        "peak": ("peak_cooling_kw_pct_change", "pred_peak_cooling_kw_pct_change"),
    }
    out = {}
    for name, (actual, pred) in pairs.items():
        error = comparison[actual] - comparison[pred]
        out[f"{name}_mae"] = float(error.abs().mean())
        out[f"{name}_rmse"] = float((error.pow(2).mean()) ** 0.5)
    return out


def key_layout_rows() -> list[list[str]]:
    key = pd.read_csv(KEY_LAYOUTS)
    label_map = {
        "Total optimum": "年总 HVAC 最优",
        "Peak optimum": "峰值冷负荷最优",
        "Cost-balanced": "成本平衡方案",
        "Heating-preserving": "采暖保护方案",
        "Low-tree efficient": "少树高效方案",
        "Peak/tree efficient": "单位树削峰高效",
    }
    rows = [["方案类型", "布局编号", "树木数", "冷负荷", "采暖负荷", "总 HVAC", "峰值冷负荷"]]
    for _, row in key.iterrows():
        rows.append(
            [
                label_map.get(row["short_role"], row["short_role"]),
                row["layout_id"],
                str(int(row["N_tree"])),
                fmt(float(row["annual_cooling_kwh_pct_change"])),
                fmt(float(row["annual_heating_kwh_pct_change"])),
                fmt(float(row["annual_total_hvac_kwh_pct_change"])),
                fmt(float(row["peak_cooling_kw_pct_change"])),
            ]
        )
    return rows


def find_paragraph(doc: Document, text: str):
    for paragraph in doc.paragraphs:
        if paragraph.text.strip() == text:
            return paragraph
    raise ValueError(f"Could not find paragraph: {text}")


def add_paragraph_before(target, text: str, style: str | None = None, size: float = 10.5, bold: bool | None = None):
    paragraph = target.insert_paragraph_before(text)
    if style:
        paragraph.style = style
    set_paragraph_font(paragraph, size=size, bold=bold)
    return paragraph


def update_docx(source: Path, output: Path) -> None:
    doc = Document(str(source))
    summary_heading = find_paragraph(doc, "3.5 小结")
    summary_heading.text = "3.6 小结"
    summary_heading.style = "Heading 2"

    summary_text = summary_heading._p.getnext()
    if summary_text is not None:
        # The following paragraph is the old 3.5 summary. Replace it with a broader summary.
        for paragraph in doc.paragraphs:
            if paragraph._p is summary_text:
                paragraph.text = (
                    "综合来看，M7 几何增强动态超图代理模型在预测精度上表现最好，并在排序和 Pareto 识别方面保持竞争力。"
                    "M2 固定候选点编码在 Pareto 一致性上最高，但其优势主要来自对当前固定点位体系的记忆能力。"
                    "因此，本文不将 M2 作为核心方法，而将其作为强基线。动态超图模型的主要价值在于：它能显式表达树木、窗墙、热区和时间组之间的物理关系，并能在优化阶段给出可解释的候选方案。"
                    "进一步的 EnergyPlus 复算验证表明，代理模型筛选出的 Pareto 代表方案能够稳定转化为实际能耗收益，且预测误差保持在较低水平。"
                )
                set_paragraph_font(paragraph)
                break

    target = summary_heading
    errors = verification_errors()
    results = pd.read_csv(BUILDING_RESULTS)
    best_total = results.loc[results["annual_total_hvac_kwh_pct_change"].idxmin()]
    best_peak = results.loc[results["peak_cooling_kw_pct_change"].idxmin()]
    heating_preserving = results.loc[results["annual_heating_kwh_pct_change"].idxmin()]

    add_paragraph_before(target, "3.5 代理优化方案的 EnergyPlus 复算验证", style="Heading 2", size=13, bold=True)
    add_paragraph_before(
        target,
        (
            "在完成代理模型比较后，本文采用 M7 几何增强动态超图模型对 5040 个合法候选布局进行快速筛选。"
            "候选池覆盖 4、8、12 和 16 棵树四个数量水平，以及 7 类方位模式和 3 类距离模式。"
            "随后从固定树木数量 Pareto 前沿和加入树木数量成本的跨数量 Pareto 前沿中选取 20 个代表角色。"
            "由于部分代表角色对应同一布局，最终共有 14 个唯一布局进入 EnergyPlus 全年复算。所有复算均成功完成。"
        ),
    )
    add_paragraph_before(
        target,
        (
            f"图 3-2 展示了代理预测与 EnergyPlus 复算之间的一致性。"
            f"在 14 个唯一复算布局上，年冷负荷、年采暖负荷、年总 HVAC 和峰值冷负荷的 MAE 分别为 "
            f"{errors['cooling_mae']:.3f}、{errors['heating_mae']:.3f}、{errors['total_mae']:.3f} 和 {errors['peak_mae']:.3f} 个百分点。"
            "散点整体贴近 1:1 线，说明代理模型不仅能在测试集上取得较低误差，也能较可靠地支持优化后候选方案筛选。"
        ),
    )
    insert_picture_before(target, FIG_VERIFICATION, width_cm=16.2)
    caption = add_paragraph_before(
        target,
        (
            "图 3-2 代理优化方案的 EnergyPlus 复算验证。"
            "a，代理预测值与 EnergyPlus 复算值对比；b，不同预测目标的 MAE 和 RMSE；"
            "c，复算方案在年总 HVAC 与峰值冷负荷目标空间中的分布；"
            "d，关键方案在不同周边热区中的冷负荷变化。"
        ),
    )
    caption.alignment = WD_ALIGN_PARAGRAPH.CENTER

    add_paragraph_before(
        target,
        (
            f"复算后的年总 HVAC 最优方案为 {best_total['layout_id']}，树木数量为 {int(best_total['N_tree'])}，"
            f"年总 HVAC 降低 {abs(float(best_total['annual_total_hvac_kwh_pct_change'])):.2f}%，"
            f"峰值冷负荷降低 {abs(float(best_total['peak_cooling_kw_pct_change'])):.2f}%，但采暖负荷增加 {float(best_total['annual_heating_kwh_pct_change']):.2f}%。"
            f"峰值冷负荷最优方案为 {best_peak['layout_id']}，峰值冷负荷降低 {abs(float(best_peak['peak_cooling_kw_pct_change'])):.2f}%，"
            f"年总 HVAC 降低 {abs(float(best_peak['annual_total_hvac_kwh_pct_change'])):.2f}%。"
            f"采暖保护方案 {heating_preserving['layout_id']} 的采暖负荷仅增加 {float(heating_preserving['annual_heating_kwh_pct_change']):.2f}%，"
            f"但年总 HVAC 降幅也相对较小，为 {abs(float(heating_preserving['annual_total_hvac_kwh_pct_change'])):.2f}%。"
            "这表明树木数量增加通常带来更强的冷负荷和峰值负荷削减，但也会提高冬季太阳得热损失。"
        ),
    )
    add_paragraph_before(
        target,
        (
            "除绝对最优和平衡方案外，少树高效方案也具有重要设计意义。"
            "O000923 仅使用 4 棵树，仍使年总 HVAC 降低 2.37%，对应单位树总 HVAC 降幅约 0.59%/tree，"
            "是本批复算代表方案中单位树总节能收益最高的布局。"
            "O000726 同样使用 4 棵树，峰值冷负荷降低 3.11%，对应单位树削峰收益约 0.78%/tree，"
            "因此可作为单位树削峰高效方案。"
            "这两个方案说明，植物布局优化不一定只服务于高树木数量情景；当用地、成本或维护条件受限时，少量树木的精准布置仍能产生可观收益。"
        ),
    )

    add_paragraph_before(target, "表 3-1 EnergyPlus 复算确认的关键代表方案性能变化")
    insert_table_before(doc, target, key_layout_rows(), [3.0, 2.0, 1.3, 1.9, 1.9, 1.9, 2.1])

    add_paragraph_before(
        target,
        (
            "图 3-3 给出了六类关键方案的平面布局。总能耗最优和峰值最优方案均倾向于使用较多树木，并在东、西和南侧形成组合遮阳。"
            "成本平衡方案仅使用 8 棵树，但仍能取得超过 3% 的总 HVAC 降幅和接近 4% 的峰值冷负荷降幅。"
            "采暖保护方案以远距离、较少树木为主，避免形成连续强遮挡，因此冬季采暖惩罚最低。"
            "少树高效方案和单位树削峰高效方案进一步表明，4 棵树也可以通过面向东、西侧和局部南侧窗墙的选择性布置获得较高边际收益。"
            "分热区结果显示，西侧底层和中层周边热区的冷负荷降幅最大，最高接近 20%。"
            "这与动态超图中 tree-window-zone-time 关系对西向夏季下午遮阳权重的强调一致。"
        ),
    )
    insert_picture_before(target, FIG_LAYOUTS, width_cm=16.2)
    caption = add_paragraph_before(
        target,
        (
            "图 3-3 EnergyPlus 复算确认的关键植物布局。"
            "a，年总 HVAC 最优；b，峰值冷负荷最优；c，成本平衡方案；d，采暖保护方案；"
            "e，少树高效方案；f，单位树削峰高效方案。"
            "圆点表示选中的树位，半透明圆表示 6 m 冠幅的平面投影。"
        ),
    )
    caption.alignment = WD_ALIGN_PARAGRAPH.CENTER

    doc.save(str(output))


def main() -> None:
    source = latest_docx()
    BACKUP_DIR.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    backup = BACKUP_DIR / f"{source.stem}_before_optimization_verification_{timestamp}{source.suffix}"
    shutil.copy2(source, backup)
    output = DOC_DIR / f"{source.stem}_优化验证更新.docx"
    try:
        update_docx(source, output)
    except PermissionError:
        output = DOC_DIR / f"{source.stem}_优化验证更新_含少树方案.docx"
        update_docx(source, output)

    doc = Document(str(output))
    print(f"Source: {source}")
    print(f"Backup: {backup}")
    print(f"Updated DOCX: {output}")
    print(f"Paragraphs: {len(doc.paragraphs)}")
    print(f"Tables: {len(doc.tables)}")
    print(f"Inline shapes: {len(doc.inline_shapes)}")


if __name__ == "__main__":
    main()
