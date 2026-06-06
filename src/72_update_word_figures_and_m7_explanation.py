"""Refresh manuscript figures and replace the M7 explanation section.

This script starts from the latest 3.1-3.6 manuscript draft, reinserts the
current figure files, replaces the old zone-only explanation section with the
new M7 mechanism/optimization explanation, and writes a new DOCX.
"""

from __future__ import annotations

import shutil
from pathlib import Path

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml.ns import qn
from docx.shared import Cm


PROJECT_ROOT = Path(__file__).resolve().parents[1]
ROOT = PROJECT_ROOT.parent
DOC_DIR = ROOT / "output" / "doc"
FIG_DIR = PROJECT_ROOT / "outputs" / "figures"

SOURCE_DOC = DOC_DIR / "paper_palette_unified_3_1_3_6.docx"
OUT_DOC = DOC_DIR / "paper_figures_and_m7_explanation_updated.docx"

FIG_SURROGATE = FIG_DIR / "nature_surrogate_combined_comparison.png"
FIG_PARETO = FIG_DIR / "nature_optimization_candidate_pareto.png"
FIG_VERIFY = FIG_DIR / "nature_optimization_verification.png"
FIG_LAYOUTS = FIG_DIR / "nature_optimization_verified_layouts.png"
FIG_M7_MECHANISM = FIG_DIR / "nature_m7_mechanism_explanation.png"
FIG_M7_OPTIMIZATION = FIG_DIR / "nature_m7_optimization_explanation.png"
FIG_WINDOW = FIG_DIR / "window_perturbation_transfer.png"
FIG_WWR = FIG_DIR / "wwr_sensitivity_transfer.png"


def set_east_asian_font(run, font_name: str = "宋体") -> None:
    run.font.name = font_name
    run._element.rPr.rFonts.set(qn("w:eastAsia"), font_name)


def set_paragraph_text(paragraph, text: str) -> None:
    paragraph.clear()
    run = paragraph.add_run(text)
    set_east_asian_font(run)


def replace_picture(paragraph, image_path: Path, width_cm: float = 16.0) -> None:
    if not image_path.exists():
        raise FileNotFoundError(image_path)
    paragraph.clear()
    paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
    paragraph.add_run().add_picture(str(image_path), width=Cm(width_cm))


def remove_legacy_path_table(doc: Document) -> None:
    """Remove the old table headed by tree-path attribution columns."""
    for table in list(doc.tables):
        if not table.rows or not table.columns:
            continue
        first = table.cell(0, 0).text.strip()
        second = table.cell(0, 1).text.strip() if len(table.columns) > 1 else ""
        if first == "树位" and second == "立面":
            table._element.getparent().remove(table._element)
            return


def check_paths() -> None:
    for path in [
        SOURCE_DOC,
        FIG_SURROGATE,
        FIG_PARETO,
        FIG_VERIFY,
        FIG_LAYOUTS,
        FIG_M7_MECHANISM,
        FIG_M7_OPTIMIZATION,
        FIG_WINDOW,
        FIG_WWR,
    ]:
        if not path.exists():
            raise FileNotFoundError(path)


def main() -> None:
    check_paths()
    shutil.copy2(SOURCE_DOC, OUT_DOC)
    doc = Document(OUT_DOC)

    # Refresh already existing manuscript figures.
    replace_picture(doc.paragraphs[83], FIG_SURROGATE, width_cm=16.5)
    replace_picture(doc.paragraphs[89], FIG_PARETO, width_cm=16.0)
    replace_picture(doc.paragraphs[93], FIG_VERIFY, width_cm=16.0)
    replace_picture(doc.paragraphs[98], FIG_LAYOUTS, width_cm=16.0)
    replace_picture(doc.paragraphs[119], FIG_WINDOW, width_cm=16.0)
    replace_picture(doc.paragraphs[125], FIG_WWR, width_cm=16.0)

    remove_legacy_path_table(doc)

    # Replace old Section 3.7 with the current M7 explanation.
    replacements = {
        100: "3.7 M7 机制解释与优化解释",
        101: (
            "为解释最终 M7 代理模型捕捉到的遮阳机制，本文将输入特征划分为五个物理组："
            "几何布局特征、整体多树重叠遮阳特征、立面级年平滑遮阳特征、热区级年平滑遮阳特征，"
            "以及冬季南向太阳得热敏感时段特征。分组置换重要性通过随机打乱某一组特征并记录测试集 "
            "RMSE 的增加量，衡量模型对该物理信息的依赖程度。由于不同组之间存在相关性，该重要性表示"
            "模型预测依赖，而不是严格的独立因果贡献。"
        ),
        102: (
            "结果表明，整体多树重叠遮阳特征是四个预测目标中最重要的特征组。该组对冷负荷、采暖负荷、"
            "总 HVAC 和峰值冷负荷的归一化重要性均为 1.00，说明模型首先依赖树群在全年代表太阳时段内"
            "阻断的可用太阳辐射量来判断能耗响应。几何布局特征仍然提供稳定的辅助信息，其归一化重要性"
            "在冷负荷、总 HVAC 和峰值冷负荷中分别约为 0.14、0.14 和 0.21。这说明树木数量、方位、近远"
            "距离、角点和分散程度等布局描述不能完全替代 ray-traced 动态超图，但可以补充解释树群整体形态。"
        ),
        103: (
            "采暖负荷解释中，冬季南向太阳得热敏感时段特征具有明显作用，其归一化重要性约为 0.41，仅次于"
            "整体重叠遮阳特征。该结果符合建筑热工机理：冬季采暖不只取决于树木是否遮挡，更取决于树木是否"
            "遮挡了采暖期间本可进入南向窗的有效太阳得热。立面级解释也显示，南向遮阳特征对采暖负荷和总 "
            "HVAC 负荷预测最敏感；峰值冷负荷预测中，东向特征的重要性最高，说明当前南京气象和办公运行时段下，"
            "峰值负荷排序并不完全由单一西晒机制控制。"
        ),
        104: (
            "热区级解释显示，南侧热区特征对采暖负荷、总 HVAC 和冷负荷预测最敏感；西侧热区和东侧热区对"
            "冷负荷和峰值冷负荷也有贡献。EnergyPlus 热区响应验证了模型解释的方向：617 个植物布局样本中，"
            "西侧周边热区的中位冷负荷降低最显著，底层、西侧中间层和西侧顶层分别约为 10.98%、9.91% 和 7.22%。"
            "楼层差异也较明显，底层和中间层通常比顶层受益更大，这与树冠高度和窗户遮挡范围一致。"
        ),
        105: (
            "为解释优化得到的关键布局，本文进一步采用 leave-one-tree-out 边际贡献分析。对于某一优化方案中"
            "的树木集合 S，依次移除其中一棵树 i，并用 M7 重新预测剩余布局 S\\{i} 的能耗结果。树 i 的边际"
            "贡献定义为完整布局预测值与移除该树后预测值之间的差值。该分析可以回答每棵树在当前组合中实际"
            "增加了多少收益，以及多树遮挡重叠是否导致某些树的边际收益下降。"
        ),
        106: (
            "树木数量分析显示，增加树木数量能够持续提高冷负荷和峰值冷负荷改善，但边际收益递减明显。最佳总 "
            "HVAC 布局在 N=4、8、12 和 16 时的预测总 HVAC 降幅分别为 2.28%、3.21%、3.88% 和 4.08%。"
            "从 4 棵增至 8 棵带来约 0.93 个百分点的额外总能耗收益，从 8 棵增至 12 棵带来约 0.66 个百分点，"
            "而从 12 棵增至 16 棵仅增加约 0.20 个百分点。与此同时，采暖惩罚在 N=8 以后保持在较高水平，"
            "说明继续增加树木并不总是成比例地转化为全年净收益。"
        ),
        107: (
            "单树边际贡献进一步说明，高价值树位通常集中在南侧、东侧和西侧近距离候选点。以 cost-balanced "
            "方案为例，P006 和 P001 两个南侧树位的总 HVAC 边际收益分别约为 0.44 和 0.43 个百分点，但它们"
            "同时带来约 2.39 和 2.45 个百分点的采暖惩罚。这说明南侧树具有较强全年影响，但必须通过数量和"
            "位置控制避免冬季太阳得热损失过大。东侧树 P018 和西侧树 P030 等候选点也表现出较高边际收益，"
            "其主要贡献时间组为 annual_occupied_solar，说明它们对办公使用时段内的有效太阳遮挡较稳定。"
        ),
        108: (
            "不同类型的优化方案体现出清晰的设计取向。总能耗最优和峰值冷负荷最优方案通常包含较多东、西侧"
            "树位，并辅以部分南侧树位和角点树位。少树高效方案倾向于选择能够命中高价值窗区的近距离东、西"
            "侧树位，因此在只有 4 棵树时仍可取得约 2.28% 的总 HVAC 降幅和约 2.89% 的峰值冷负荷降幅。"
            "采暖保护型方案则更多选择北侧或角点等直接太阳遮挡较弱的位置，因此总能耗收益较小，但能控制冬季"
            "采暖惩罚。"
        ),
        109: (
            "这些结果表明，优化并不是简单地“树越多越好”或“南侧树越多越好”。较优布局是在冷负荷收益、峰值"
            "负荷控制、冬季采暖惩罚和多树遮挡重叠之间形成平衡。M7 的动态超图特征能够将这种平衡分解到 "
            "tree-facade/window-zone-season/time 路径上，从而为植物配置提供可解释的设计依据。"
        ),
        111: (
            "图 3-7 M7 代理模型的机制解释。a 为五类物理特征组对四个预测目标的分组置换重要性；b 为不同立面"
            "遮阳特征的相对贡献；c 为热区级动态超图特征的相对贡献；d 为 EnergyPlus 样本中不同楼层和立面的"
            "中位冷负荷降低。图中数值为各目标内归一化后的 RMSE 增量或中位百分比变化。"
        ),
        112: (
            "在优化解释中，本文不只展示最终布局，还分析树木数量、单树边际贡献和关键布局组成。该解释用于"
            "区分三类设计机制：第一，增加树木数量带来的总体收益及其递减；第二，单棵树在当前组合中的净贡献；"
            "第三，不同设计角色对南、东、西、北和角部树位的依赖程度。"
        ),
        114: (
            "图 3-8 M7 优化结果的机制解释。a 为不同树木数量下最佳总 HVAC 布局的预测收益和采暖惩罚；b 为"
            " leave-one-tree-out 得到的单树冷负荷收益与采暖惩罚；c 为边际总 HVAC 收益最高的单树；d 为六类"
            "关键布局的方位组成。结果表明，少树方案依赖少数高价值树位，多树方案则依赖多个中等贡献路径的叠加。"
        ),
        115: "3.8 窗位扰动测试",
        117: (
            "图 3-9a 给出不同立面的窗位扰动幅度。南向窗整体向一个方向移动较明显，东向、西向和北向也产生"
            "不同程度的位置重排。图 3-9b 显示，窗位改变后，动态超图权重在不同时间组上的变化并不相同：冬季"
            "晴天和峰值冷负荷时段的权重变化更明显，而全年占用时段的中位变化较小。这说明即使 WWR 不变，"
            "tree-window-zone-season 关系仍会被窗位重排改变。"
        ),
        120: (
            "图 3-9 窗位扰动情景下的动态超图迁移验证。a 为各立面窗中心水平位移分布；b 为窗位扰动后不同"
            "时间组的动态超图权重变化，权重变化以基准情景总超图权重的百分比表示；c 为优化代表方案的总 "
            "HVAC 预测值与 EnergyPlus 复算值对比；d 为扰动窗位情景下候选布局池的预测分布。该图表明，在 "
            "WWR、运行条件和候选树位不变时，仅重建动态超图即可保持较好的预测和筛选能力。"
        ),
        121: "3.9 WWR 敏感性分析",
        126: (
            "图 3-10 WWR 目标情景下的迁移敏感性分析。a 为 WWR=25% 和 WWR=60% 无树基准相对 WWR=40% 源情景的"
            "负荷变化；b 为直接迁移和少样本校准后的总 HVAC 预测误差；c 为优化代表方案的总 HVAC 预测值与 "
            "EnergyPlus 复算值对比；d 为两个 WWR 目标情景下代表优化布局的复算总 HVAC 变化。该图表明，WWR "
            "改变会放大或削弱植物遮阳收益，因此需要在目标情景下重建动态超图；当窗户面积变化较大时，少量 "
            "EnergyPlus 样本可有效校准源模型的尺度偏差。"
        ),
        127: "3.10 阶段性结论",
    }

    for index, text in replacements.items():
        set_paragraph_text(doc.paragraphs[index], text)

    replace_picture(doc.paragraphs[110], FIG_M7_MECHANISM, width_cm=16.0)
    replace_picture(doc.paragraphs[113], FIG_M7_OPTIMIZATION, width_cm=16.0)

    # Refresh old figure numbering references in later conclusion text.
    set_paragraph_text(
        doc.paragraphs[128],
        (
            "目前结果已经形成从 EnergyPlus 批量模拟、M7 代理预测、优化复算、机制解释到外推情景验证的完整链条。"
            "第一，EnergyPlus 批量样本已经形成稳定的能耗响应规律：增加树木数量通常增强冷负荷和峰值冷负荷降低，"
            "但也提高采暖惩罚；近距离布局比远距离布局更有效，角部和东西向树位具有较强的高阶耦合意义。第二，"
            "动态超图权重与物理模拟结果之间具有高相关性，说明关系表示并非装饰性特征。第三，M7 ray-traced 动态"
            "超图代理模型在预测误差、排序一致性和 Pareto 筛选中表现稳定，并能通过 EnergyPlus 复算验证关键布局。"
        ),
    )

    joined = "\n".join(p.text for p in doc.paragraphs)
    if "M8" in joined or "M9" in joined:
        raise RuntimeError("Unexpected M8/M9 token found in updated manuscript.")
    if "图 3-7 热区级" in joined or "表 3-2 全年总 HVAC 最优方案" in joined:
        raise RuntimeError("Legacy Section 3.7 wording was not fully replaced.")

    doc.save(OUT_DOC)
    print(OUT_DOC)


if __name__ == "__main__":
    main()
