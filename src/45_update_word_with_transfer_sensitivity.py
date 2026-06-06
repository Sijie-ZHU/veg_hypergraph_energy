"""Insert window-position transfer and WWR sensitivity sections into the manuscript DOCX."""

from __future__ import annotations

from pathlib import Path

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.shared import Cm, Pt


def project_root() -> Path:
    for path in Path("E:/").iterdir():
        if (path / "output" / "doc").exists() and (path / "veg_hypergraph_energy").exists():
            return path
    raise FileNotFoundError("Cannot locate project root under E:/")


ROOT = project_root()
DOC_DIR = ROOT / "output" / "doc"
FIG_DIR = ROOT / "veg_hypergraph_energy" / "outputs" / "figures"
SOURCE_DOC = max(
    [path for path in DOC_DIR.glob("*.docx") if not path.name.startswith("~$")],
    key=lambda path: path.stat().st_mtime,
)
OUTPUT_DOC = DOC_DIR / "动态超图植物配置优化_论文框架与方法结果_完整图文更新_迁移敏感性更新.docx"
WINDOW_FIG = FIG_DIR / "window_perturbation_transfer.png"
WWR_FIG = FIG_DIR / "wwr_sensitivity_transfer.png"


def insert_paragraph_before(ref_p, text: str = "", style: str | None = None):
    new_p = OxmlElement("w:p")
    ref_p._p.addprevious(new_p)
    p = ref_p._parent.add_paragraph()
    p._p = new_p
    p._element = new_p
    if style:
        p.style = style
    if text:
        p.add_run(text)
    return p


def insert_picture_before(ref_p, image_path: Path, width_cm: float = 15.8):
    p = insert_paragraph_before(ref_p, style="Normal")
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = p.add_run()
    run.add_picture(str(image_path), width=Cm(width_cm))
    return p


def set_normal_paragraph(p):
    p.paragraph_format.first_line_indent = Cm(0.74)
    p.paragraph_format.space_after = Pt(6)


def set_caption(p):
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.first_line_indent = Cm(0)
    p.paragraph_format.space_before = Pt(3)
    p.paragraph_format.space_after = Pt(9)
    for run in p.runs:
        run.font.size = Pt(9)
        run.font.bold = False


def find_para(doc: Document, prefix: str):
    for p in doc.paragraphs:
        if p.text.strip().startswith(prefix):
            return p
    raise ValueError(f"Cannot find paragraph starting with: {prefix}")


def add_blocks_before(ref_p, blocks: list[tuple[str, str]]):
    for text, style in blocks:
        p = insert_paragraph_before(ref_p, text, style)
        if style == "Normal":
            set_normal_paragraph(p)


def main() -> None:
    doc = Document(SOURCE_DOC)

    results_heading = find_para(doc, "3 结果与讨论")
    method_blocks = [
        ("2.9 迁移测试与敏感性分析设计", "Heading 2"),
        (
            "为了检验 M8 动态超图代理模型在几何变化和窗墙比变化下的稳健性，本文在主情景之外增加两个外推验证。第一个是窗位扰动测试，第二个是 WWR 敏感性分析。二者均保留南京气象文件、围护结构热工参数、运行日程、热区划分、候选树位和树冠参数，只改变与窗户相关的几何条件。这样可以把模型泛化能力的来源拆开讨论：窗位扰动主要检验 tree-window 几何关系变化，WWR 敏感性则进一步引入窗户面积和太阳得热尺度变化。",
            "Normal",
        ),
        (
            "窗位扰动测试以 WWR=40% 的基准模型为源情景。扰动时保持各立面总 WWR 不变，仅改变离散竖向窗条在立面上的水平位置。扰动后重新计算窗户与树位之间的 ray-traced 动态超图权重，并将源情景训练得到的 M8 模型直接用于预测扰动情景。该测试不做目标情景少样本校准，因为它的目的不是重新拟合模型，而是判断动态超图在重建 tree-window-zone-season 关系后，能否直接适应新的窗位几何。",
            "Normal",
        ),
        (
            "WWR 敏感性分析仍以 WWR=40% 为源情景，将 WWR=25% 和 WWR=60% 作为目标情景。与窗位扰动不同，WWR 改变会同时改变窗户面积、太阳得热尺度和负荷基准。因此，各目标情景下重新生成窗户、重新构建动态超图，并比较源模型直接迁移、12 个目标情景样本的少样本仿射校准，以及优化代表方案的 EnergyPlus 全年复算结果。",
            "Normal",
        ),
    ]
    add_blocks_before(results_heading, method_blocks)

    conclusion_heading = find_para(doc, "3.8 阶段性结论")
    conclusion_heading.text = "3.10 阶段性结论"
    ref = conclusion_heading

    window_blocks = [
        ("3.8 窗位扰动测试", "Heading 2"),
        (
            "窗位扰动测试用于隔离 tree-window 几何关系变化的影响。扰动后，各立面的总 WWR 与基准模型完全一致，最大 WWR 偏差为 0.00000000；窗中心水平位移的平均绝对值为 2.376 m，最大绝对值为 5.639 m。这说明该情景没有改变围护结构面积和太阳得热总量，而是有意改变树位与窗条之间的相对关系。",
            "Normal",
        ),
        (
            "图 3-8a 给出不同立面的窗位扰动幅度。南向窗整体向一个方向移动较明显，东向、西向和北向也产生不同程度的位置重排。图 3-8b 显示，窗位改变后，动态超图权重在不同时间组上的变化并不相同：冬季晴天和峰值冷负荷时段的权重变化更明显，而全年占用时段的中位变化较小。这说明即使 WWR 不变，tree-window-zone-season 关系仍会被窗位重排改变。",
            "Normal",
        ),
        (
            "M8 源模型在扰动窗位情景下不重新训练，也不进行目标情景校准，只重建动态超图后直接预测。6 个优化代表方案的 EnergyPlus 复算结果表明，模型对总 HVAC 变化的 MAE 为 0.075 个百分点，RMSE 为 0.096 个百分点；对峰值冷负荷变化的 MAE 为 0.180 个百分点，RMSE 为 0.240 个百分点。图 3-8c 中预测值与 EnergyPlus 复算值接近 1:1 线，说明对于只改变窗位而不改变 WWR 的情景，动态超图重建已经能够提供足够稳定的迁移预测。",
            "Normal",
        ),
    ]
    add_blocks_before(ref, window_blocks)
    insert_picture_before(ref, WINDOW_FIG, 15.8)
    cap = insert_paragraph_before(
        ref,
        "图 3-8 窗位扰动情景下的动态超图迁移验证。a 为各立面窗中心水平位移分布；b 为窗位扰动后不同时间组的动态超图权重变化，权重变化以基准情景总超图权重的百分比表示；c 为优化代表方案的总 HVAC 预测值与 EnergyPlus 复算值对比；d 为扰动窗位情景下候选布局池的预测分布。该图表明，在 WWR、运行条件和候选树位不变时，仅重建动态超图即可保持较好的预测和筛选能力。",
        "Normal",
    )
    set_caption(cap)

    wwr_blocks = [
        ("3.9 WWR 敏感性分析", "Heading 2"),
        (
            "WWR 敏感性分析用于检验窗户面积变化后 M8 的迁移能力。与窗位扰动不同，WWR 改变不仅调整 tree-window 几何关系，还改变窗户面积和太阳得热总量，因此会改变无树基准负荷和植物遮阳收益的尺度。以 WWR=40% 为源情景时，WWR=25% 目标情景的无树总 HVAC 负荷相对源情景降低 5.78%，峰值冷负荷降低 9.26%；WWR=60% 目标情景的无树总 HVAC 负荷增加 7.69%，峰值冷负荷增加 11.37%。",
            "Normal",
        ),
        (
            "在两个目标情景中，本文均重新生成窗户并重建 overlap-aware ray-traced 动态超图。直接迁移可以保持基本排序能力，但由于窗户面积和太阳得热尺度发生变化，目标情景中存在系统偏差。少样本校准后，总 HVAC 预测误差明显降低：WWR=25% 的总 HVAC RMSE 由 0.446 个百分点降至 0.056 个百分点，WWR=60% 由 0.611 个百分点降至 0.166 个百分点。优化代表方案的 EnergyPlus 复算也显示，校准后 WWR=25% 的总 HVAC MAE 从 0.387 降至 0.078 个百分点，WWR=60% 从 0.714 降至 0.393 个百分点。",
            "Normal",
        ),
        (
            "优化结果呈现清晰的 WWR 依赖性。WWR=25% 时，植物布局的收益较温和，全年总能耗最优方案的总 HVAC 降低为 3.47%，峰值冷负荷降低为 4.07%，采暖负荷增加为 12.54%。WWR=60% 时，窗户太阳得热增加使树木遮阳收益放大，全年总能耗最优方案的总 HVAC 降低达到 5.99%，峰值冷负荷降低 6.21%，但采暖负荷增加也升至 17.37%。这说明高 WWR 建筑更依赖树木与窗户的精确几何关系，同时也更需要控制冬季遮阳惩罚。",
            "Normal",
        ),
    ]
    add_blocks_before(ref, wwr_blocks)
    insert_picture_before(ref, WWR_FIG, 15.8)
    cap = insert_paragraph_before(
        ref,
        "图 3-9 WWR 目标情景下的迁移敏感性分析。a 为 WWR=25% 和 WWR=60% 无树基准相对 WWR=40% 源情景的负荷变化；b 为直接迁移和少样本校准后的总 HVAC 预测误差；c 为优化代表方案的总 HVAC 预测值与 EnergyPlus 复算值对比；d 为两个 WWR 目标情景下代表优化布局的复算总 HVAC 变化。该图表明，WWR 改变会放大或削弱植物遮阳收益，因此需要在目标情景下重建动态超图；当窗户面积变化较大时，少量 EnergyPlus 样本可有效校准源模型的尺度偏差。",
        "Normal",
    )
    set_caption(cap)

    for p in doc.paragraphs:
        txt = p.text.strip()
        if txt.startswith("目前结果已经形成从 EnergyPlus 批量模拟"):
            p.text = (
                "目前结果已经形成从 EnergyPlus 批量模拟、M8 代理预测、优化复算、热区级超图解释到外推情景验证的完整链条。第一，EnergyPlus 批量样本已经形成稳定的能耗响应规律：增加树木数量通常增强冷负荷和峰值冷负荷降低，但也提高采暖惩罚；近距离布局比远距离布局更有效，角部和东西向树位具有较强的高阶耦合意义。第二，动态超图权重与物理模拟结果之间具有高相关性，说明关系表示并非装饰性特征。第三，M8 重叠修正 ray tracing 动态超图代理模型在预测误差、排序一致性和 Pareto 筛选中表现稳定，并能通过 EnergyPlus 复算验证关键布局。第四，窗位扰动和 WWR 敏感性分析进一步表明，模型在几何关系改变后可以通过重建动态超图实现迁移；当 WWR 改变导致负荷尺度变化时，少量目标情景样本可以有效校正源模型偏差。"
            )
        elif txt.startswith("后续工作建议聚焦三点"):
            p.text = (
                "后续工作建议聚焦三点：其一，将当前代表时间组 ray tracing 扩展为 8760 h 逐时遮阳面积和多树阴影并集，进一步提高超边权重的物理精度；其二，补充树高、树冠尺寸和城市气候等更广泛情景下的迁移性检验，评估 M8 在植物参数和气象变化后的稳健性；其三，在优化部分加入更细致的维护成本、种植面积或树种约束，使优化结果更接近实际景观设计决策。"
            )

    doc.save(OUTPUT_DOC)
    print(OUTPUT_DOC)


if __name__ == "__main__":
    main()
