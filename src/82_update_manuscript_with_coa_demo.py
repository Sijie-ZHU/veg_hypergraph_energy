from __future__ import annotations

from pathlib import Path
import shutil

import pandas as pd
from docx import Document
from docx.shared import Inches


WORK_ROOT = Path.cwd().parents[0]
REPO_ROOT = Path.cwd()
DOC_DIR = WORK_ROOT / "output" / "doc"
INPUT_DOCX = DOC_DIR / "formal_manuscript_reorganized.docx"
OUTPUT_DOCX = DOC_DIR / "formal_manuscript_reorganized_coa_complex_demo.docx"
OUTPUT_DOCX_CN = DOC_DIR / "动态超图植物配置优化_正式论文整理稿_CoA复杂形态验证.docx"

FIG_PATH = REPO_ROOT / "outputs" / "figures" / "nature_coa_complex_applicability_demo.png"
RESULTS_CSV = REPO_ROOT / "outputs" / "tables" / "coa_complex_eplus_results.csv"
SUMMARY_CSV = REPO_ROOT / "outputs" / "tables" / "coa_complex_applicability_summary.csv"


def find_paragraph(doc: Document, text: str):
    for para in doc.paragraphs:
        if para.text.strip() == text:
            return para
    raise ValueError(f"Paragraph not found: {text}")


def paragraph_index(doc: Document, target) -> int:
    target_element = target._p
    for idx, para in enumerate(doc.paragraphs):
        if para._p is target_element:
            return idx
    raise ValueError("Paragraph is not part of the document")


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
                    run.font.name = "Times New Roman"
                    run.font.size = None
                    run.bold = r_idx == 0
    anchor._p.addprevious(table._tbl)


def add_picture_before(anchor, image_path: Path, width_inches: float = 6.2) -> None:
    doc = anchor.part.document
    paragraph = doc.add_paragraph()
    run = paragraph.add_run()
    run.add_picture(str(image_path), width=Inches(width_inches))
    paragraph.alignment = 1
    anchor._p.addprevious(paragraph._p)


def add_reference_if_missing(doc: Document) -> None:
    ref_heading = find_paragraph(doc, "参考文献")
    refs = doc.paragraphs[paragraph_index(doc, ref_heading) + 1 :]
    existing = "\n".join(p.text for p in refs)
    ref_text = (
        "An J, Wu Y, Gui C, Yan D. Chinese prototype building models for simulating the "
        "energy performance of the nationwide building stock. Building Simulation, 2023, "
        "16(8): 1559-1582. https://doi.org/10.1007/s12273-023-1058-5."
    )
    if "10.1007/s12273-023-1058-5" not in existing:
        doc.add_paragraph(ref_text)


def update_discussion(doc: Document) -> None:
    discussion = find_paragraph(doc, "4 讨论")
    first = None
    for para in doc.paragraphs[paragraph_index(doc, discussion) + 1 :]:
        if para.style.name.startswith("Heading"):
            break
        if para.text.strip():
            first = para
            break
    if first is not None:
        first.text = (
            "本文结果说明，动态超图的价值不只在于提高预测精度，更在于把植物布局的能耗影响拆解为可解释的空间和时间路径。"
            "与固定候选点编码相比，动态超图不依赖某一组点位的编号；与普通布局统计相比，它保留了树木、窗户、热区和季节时段之间的高阶关系。"
            "CoA 复杂办公原型的补充测试进一步说明，只要能够从 IDF 中提取外立面、窗户和热区映射，候选树位生成、树冠写入和 EnergyPlus 复算流程就可以迁移到更复杂的平面形态。"
            "不过，该测试仍是流程适用性展示，而不是完整的跨建筑泛化证明；若要在复杂形态上获得与主模型同等强度的代理优化结论，仍需要重新构建该建筑的动态超图样本集并训练或校准代理模型。"
        )


def main() -> None:
    if not INPUT_DOCX.exists():
        raise FileNotFoundError(INPUT_DOCX)
    if not FIG_PATH.exists():
        raise FileNotFoundError(FIG_PATH)

    results = pd.read_csv(RESULTS_CSV)
    summary = pd.read_csv(SUMMARY_CSV).set_index("metric")["value"].to_dict()
    veg = results[results["layout_id"].ne("CA000")].copy()
    best = veg.loc[veg["annual_total_hvac_kwh_pct_change"].idxmin()]

    doc = Document(INPUT_DOCX)
    discussion = find_paragraph(doc, "4 讨论")

    discussion.insert_paragraph_before("3.6 复杂办公原型的适用性展示", style="Heading 2")
    discussion.insert_paragraph_before(
        (
            "为了检验该流程是否只能用于规则矩形办公楼，本文进一步选取一个更复杂的南京办公建筑原型作为补充测试。"
            "该原型来自中国建筑原型模型库研究，保留了 room-outline 热区划分和更细碎的外墙、窗户几何。"
            "本文没有把该测试作为新的主训练集，而是将其作为外部适用性展示：从 IDF 中自动提取外墙、窗户和热区几何，沿实际外轮廓生成候选树位，写入双交叉椭圆树冠遮阳面，并对若干代表布局进行 EnergyPlus 全年复算。"
        )
    )
    discussion.insert_paragraph_before(
        (
            f"几何解析显示，该 CoA 原型包含 {int(float(summary['zones']))} 个热区、"
            f"{int(float(summary['building_surfaces']))} 个建筑表面、"
            f"{int(float(summary['fenestration_surfaces']))} 个窗面和 "
            f"{int(float(summary['exterior_wall_surfaces']))} 个室外墙面；建筑平面跨度约为 "
            f"{float(summary['span_x_m']):.1f} m x {float(summary['span_y_m']):.1f} m，高度约为 "
            f"{float(summary['height_m']):.1f} m。"
            f"在该外轮廓上共生成 {int(float(summary['candidate_positions']))} 个候选树位，并验证了包括无树基准在内的 "
            f"{int(float(summary['verified_layouts_including_baseline']))} 个布局。"
        )
    )

    table_rows = [
        ["布局", "树木数量", "总 HVAC 变化 (%)", "峰值冷负荷变化 (%)", "采暖变化 (%)"],
    ]
    for row in veg.sort_values("annual_total_hvac_kwh_pct_change").itertuples(index=False):
        table_rows.append(
            [
                f"{row.layout_id} {row.layout_name}",
                str(int(row.N_tree)),
                f"{float(row.annual_total_hvac_kwh_pct_change):.2f}",
                f"{float(row.peak_cooling_kw_pct_change):.2f}",
                f"{float(row.annual_heating_kwh_pct_change):.2f}",
            ]
        )
    discussion.insert_paragraph_before("表 9 CoA 复杂办公原型代表布局的 EnergyPlus 复算结果。负值表示相对无树基准降低。")
    add_table_before(discussion, table_rows)
    discussion.insert_paragraph_before("")

    discussion.insert_paragraph_before(
        (
            f"结果表明，复杂原型中不同树位布局仍呈现出与主模型一致的冷负荷收益和采暖惩罚权衡。"
            f"最佳总 HVAC 布局为 {best['layout_id']} ({best['layout_name']})，包含 {int(best['N_tree'])} 棵树，"
            f"全年总 HVAC 降低 {abs(float(best['annual_total_hvac_kwh_pct_change'])):.2f}%，"
            f"峰值冷负荷降低 {abs(float(best['peak_cooling_kw_pct_change'])):.2f}%，"
            f"同时采暖能耗增加 {float(best['annual_heating_kwh_pct_change']):.2f}%。"
            "近距离全立面布局的削峰效果最强，而远距离布局的总能耗收益较弱，说明树木距离和立面耦合关系在复杂外轮廓中仍然控制遮阳效应。"
        )
    )
    add_picture_before(discussion, FIG_PATH, width_inches=6.25)
    discussion.insert_paragraph_before(
        (
            "图 14 CoA 复杂办公原型的适用性展示。图 a 显示从 IDF 外轮廓生成的候选树位和最佳总能耗布局；"
            "图 b-c 比较代表布局经 EnergyPlus 复算得到的总 HVAC、峰值冷负荷和采暖惩罚；"
            "图 d 展示各布局在冷负荷、采暖、总 HVAC 和峰值冷负荷之间的响应廓线。"
        )
    )
    discussion.insert_paragraph_before(
        (
            "该结果的意义不在于证明 CoA 建筑上的全局最优树位，而在于验证本文方法的几何接口可以脱离规则矩形原型工作。"
            "对于实际复杂建筑，后续完整应用应进一步生成更大的分层样本集，重建 tree-window-zone-time 动态超图，并用目标建筑的 EnergyPlus 样本重新训练或少样本校准代理模型。"
        )
    )

    update_discussion(doc)
    add_reference_if_missing(doc)

    doc.save(OUTPUT_DOCX)
    shutil.copy2(OUTPUT_DOCX, OUTPUT_DOCX_CN)
    print(OUTPUT_DOCX)
    print(OUTPUT_DOCX_CN)


if __name__ == "__main__":
    main()
