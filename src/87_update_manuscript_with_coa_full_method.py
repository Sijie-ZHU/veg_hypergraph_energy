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
OUTPUT_DOCX = DOC_DIR / "formal_manuscript_reorganized_coa_full_method.docx"
OUTPUT_DOCX_CN = DOC_DIR / "动态超图植物配置优化_正式论文整理稿_CoA完整方法验证.docx"

FIG_SURROGATE = REPO_ROOT / "outputs" / "figures" / "nature_coa_full_surrogate_optimization.png"
FIG_VERIFY = REPO_ROOT / "outputs" / "figures" / "nature_coa_full_optimization_verification.png"
LAYOUTS_CSV = REPO_ROOT / "data" / "complex_geometry" / "coa_full_method" / "coa_full_layout_samples.csv"
PRED_CSV = REPO_ROOT / "outputs" / "tables" / "coa_full_optimization_candidate_predictions.csv"
METRICS_CSV = REPO_ROOT / "outputs" / "tables" / "coa_full_surrogate_metrics.csv"
VERIFY_CSV = REPO_ROOT / "outputs" / "tables" / "coa_full_optimization_verification_results.csv"


def find_paragraph(doc: Document, text: str):
    for para in doc.paragraphs:
        if para.text.strip() == text:
            return para
    raise ValueError(f"Paragraph not found: {text}")


def paragraph_index(doc: Document, target) -> int:
    for idx, para in enumerate(doc.paragraphs):
        if para._p is target._p:
            return idx
    raise ValueError("Paragraph not found by identity")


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
                    run.bold = r_idx == 0
    anchor._p.addprevious(table._tbl)


def add_picture_before(anchor, image_path: Path, width_inches: float) -> None:
    doc = anchor.part.document
    paragraph = doc.add_paragraph()
    run = paragraph.add_run()
    run.add_picture(str(image_path), width=Inches(width_inches))
    paragraph.alignment = 1
    anchor._p.addprevious(paragraph._p)


def add_reference_if_missing(doc: Document) -> None:
    existing = "\n".join(p.text for p in doc.paragraphs)
    if "10.1007/s12273-023-1058-5" in existing:
        return
    doc.add_paragraph(
        "An J, Wu Y, Gui C, Yan D. Chinese prototype building models for simulating the energy performance of the "
        "nationwide building stock. Building Simulation, 2023, 16(8): 1559-1582. https://doi.org/10.1007/s12273-023-1058-5."
    )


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
            "CoA 复杂办公原型的补充验证进一步表明，该流程可以从规则矩形建筑迁移到更细碎的 room-outline 外轮廓：候选树位、树冠遮阳、ray-traced 动态超图、代理模型筛选和 EnergyPlus 复算均可在目标建筑上重新构建。"
            "不过，这种迁移不是零成本泛化；复杂形态下仍需要目标建筑自己的训练样本和动态超图特征，才能形成可用于优化的代理模型。"
        )


def main() -> None:
    doc = Document(INPUT_DOCX)
    layouts = pd.read_csv(LAYOUTS_CSV)
    pred = pd.read_csv(PRED_CSV)
    metrics = pd.read_csv(METRICS_CSV)
    verify = pd.read_csv(VERIFY_CSV)

    discussion = find_paragraph(doc, "4 讨论")

    discussion.insert_paragraph_before("3.6 复杂办公原型的完整方法验证", style="Heading 2")
    discussion.insert_paragraph_before(
        (
            "为了检验本文方法是否可以用于更复杂的建筑形态，本文进一步采用 CoA 南京办公建筑原型进行补充验证。"
            "该原型来自中国建筑原型模型库研究，包含更细碎的 room-outline 热区划分、非单一矩形外轮廓和更多外墙片段。"
            "与前述窗位扰动和 WWR 敏感性不同，本节不采用零样本迁移，而是在 CoA 建筑上重新执行完整流程："
            "提取外墙和窗户几何、生成候选树位、构建训练布局、运行 EnergyPlus、计算 CoA 专属 ray-traced 动态超图特征、训练代理模型、筛选优化候选，并对代表方案进行 EnergyPlus 全年复算。"
        )
    )
    discussion.insert_paragraph_before(
        (
            f"CoA 外轮廓共生成 52 个候选树位。训练集包含 {len(layouts)} 个 EnergyPlus 样本，其中 "
            f"{int((layouts['sample_type'] == 'random_stratified').sum())} 个为分层随机布局，"
            f"{int((layouts['sample_type'] == 'typical').sum())} 个为典型机制布局，另有 1 个无树基准。"
            f"代理优化阶段生成 {len(pred)} 个候选布局，其中 {int(pred['is_pareto'].sum())} 个位于预测 Pareto 集。"
        )
    )

    workflow_rows = [
        ["项目", "取值"],
        ["候选树位", "52"],
        ["EnergyPlus 训练样本", str(len(layouts))],
        ["分层随机样本", str(int((layouts["sample_type"] == "random_stratified").sum()))],
        ["典型机制样本", str(int((layouts["sample_type"] == "typical").sum()))],
        ["代理优化候选池", str(len(pred))],
        ["预测 Pareto 候选", str(int(pred["is_pareto"].sum()))],
        ["EnergyPlus 复算代表方案", str(len(verify))],
    ]
    discussion.insert_paragraph_before("表 9 CoA 复杂办公原型完整方法验证的数据规模。")
    add_table_before(discussion, workflow_rows)

    test = metrics[metrics["split"].eq("test")]
    rmse_text = "，".join(f"{r.target_label} RMSE={float(r.RMSE):.3f}" for r in test.itertuples())
    discussion.insert_paragraph_before(
        (
            f"CoA 专属代理模型在随机测试集上的误差为：{rmse_text}。"
            "由于 CoA 训练样本数明显小于主模型，采暖预测误差高于冷负荷和总 HVAC；但总 HVAC 与峰值冷负荷仍能保持可用于候选筛选的精度。"
            "候选池结果表明，树木数量增加后冷负荷和削峰收益上升，但采暖惩罚也随之增加，因此复杂形态中仍需要成本和采暖约束来筛选可接受布局。"
        )
    )
    add_picture_before(discussion, FIG_SURROGATE, 6.25)
    discussion.insert_paragraph_before(
        (
            "图 14 CoA 复杂办公原型上的代理模型与候选池优化。图 a 为 CoA 专属代理模型的测试集 RMSE；"
            "图 b 为代理模型预测的三目标候选池，黑色空心点表示预测 Pareto 候选；图 c 为筛选出的 EnergyPlus 复算代表布局。"
        )
    )

    verify_rows = [["类型", "布局", "树木数量", "总 HVAC 变化 (%)", "峰值冷负荷变化 (%)", "采暖变化 (%)"]]
    for row in verify.itertuples(index=False):
        verify_rows.append(
            [
                str(row.representative_type),
                str(row.layout_id),
                str(int(row.N_tree)),
                f"{float(row.verified_annual_total_hvac_kwh_pct_change):.2f}",
                f"{float(row.verified_peak_cooling_kw_pct_change):.2f}",
                f"{float(row.verified_annual_heating_kwh_pct_change):.2f}",
            ]
        )
    discussion.insert_paragraph_before("表 10 CoA 复杂办公原型优化代表方案的 EnergyPlus 复算结果。负值表示相对无树基准降低。")
    add_table_before(discussion, verify_rows)
    discussion.insert_paragraph_before(
        (
            "EnergyPlus 复算验证表明，代理模型筛选出的代表方案均能降低总 HVAC 和峰值冷负荷。"
            "总能耗最优方案 CO00307 包含 12 棵树，复算后总 HVAC 降低 2.23%，峰值冷负荷降低 3.37%，采暖能耗增加 5.75%。"
            "16 棵树方案 CO00362 的总 HVAC 降低略高，为 2.35%，但采暖惩罚也更高。"
            "少树方案 CO00076 和 CO00132 仅使用 4 棵树，仍能实现约 1.43-1.52% 的总 HVAC 降低和 2.33-2.60% 的峰值冷负荷降低，说明复杂外轮廓中也存在高价值树位。"
        )
    )
    add_picture_before(discussion, FIG_VERIFY, 6.25)
    discussion.insert_paragraph_before(
        (
            "图 15 CoA 复杂办公原型优化方案的 EnergyPlus 复算验证。图 a 对比代理模型预测值与 EnergyPlus 复算值；"
            "图 b 显示代表优化布局的总 HVAC 和峰值冷负荷复算降低幅度。"
        )
    )
    discussion.insert_paragraph_before(
        (
            "因此，CoA 验证不是简单的几何可视化，而是一个小规模完整闭环。"
            "它证明本文方法可以在目标建筑上重新构建样本、超图和代理模型，并完成优化筛选与物理复算。"
            "同时，该结果也限定了结论边界：复杂形态下不应直接套用规则矩形建筑训练得到的代理模型，而应至少进行目标建筑级的少量 EnergyPlus 采样和模型再训练。"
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
