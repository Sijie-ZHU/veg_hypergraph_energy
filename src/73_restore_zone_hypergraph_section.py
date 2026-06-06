"""Restore the dedicated zone-level dynamic-hypergraph explanation section.

The latest manuscript already contains the current M7 mechanism and optimization
figures. This script inserts the zone-level explanation as a separate section,
renumbers the following result sections and figure captions, and writes a new
DOCX without changing earlier simulation/model-comparison content.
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

SOURCE_DOC = DOC_DIR / "paper_figures_and_m7_explanation_updated.docx"
OUT_DOC = DOC_DIR / "paper_figures_m7_zone_explanation_updated.docx"
OUT_DOC_CN = DOC_DIR / "动态超图植物配置优化_论文框架与方法结果_热区超图解释更新.docx"
FIG_ZONE = FIG_DIR / "nature_zone_hypergraph_explanation.png"


def set_east_asian_font(run, font_name: str = "宋体") -> None:
    run.font.name = font_name
    run._element.rPr.rFonts.set(qn("w:eastAsia"), font_name)


def set_paragraph_text(paragraph, text: str) -> None:
    paragraph.clear()
    run = paragraph.add_run(text)
    set_east_asian_font(run)


def add_text_before(anchor, text: str, style=None):
    paragraph = anchor.insert_paragraph_before(text, style=style)
    for run in paragraph.runs:
        set_east_asian_font(run)
    return paragraph


def add_picture_before(anchor, image_path: Path, width_cm: float = 16.0):
    if not image_path.exists():
        raise FileNotFoundError(image_path)
    paragraph = anchor.insert_paragraph_before()
    paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
    paragraph.add_run().add_picture(str(image_path), width=Cm(width_cm))
    return paragraph


def find_paragraph(doc: Document, text: str) -> int:
    for index, paragraph in enumerate(doc.paragraphs):
        if paragraph.text.strip() == text:
            return index
    raise ValueError(f"Paragraph not found: {text}")


def replace_text_in_range(doc: Document, start: int, end: int, old: str, new: str) -> None:
    for paragraph in doc.paragraphs[start:end]:
        if old in paragraph.text:
            set_paragraph_text(paragraph, paragraph.text.replace(old, new))


def insert_zone_section(doc: Document) -> None:
    anchor = doc.paragraphs[find_paragraph(doc, "3.8 窗位扰动测试")]
    normal_style = doc.paragraphs[101].style
    heading_style = anchor.style

    zone_texts = [
        (
            "3.8 热区级动态超图解释",
            heading_style,
        ),
        (
            "总体特征重要性能够说明 M7 依赖哪些物理信息，但还不能回答遮阳影响最终落到哪些热区、楼层和时间路径上。"
            "因此，本文进一步构建热区级动态超图解释，将布局层面的遮阳收益分解到 tree-window/facade-zone-time 路径。"
            "该分析的目的不是替代 EnergyPlus 的热平衡计算，而是把代理模型使用的动态关系映射回建筑热区，使优化结果具有可读的建筑物理含义。",
            normal_style,
        ),
        (
            "热区级权重来自 ray-traced 动态超图。对于每一类代表时间组，窗面采样射线首先判断是否穿过一棵或多棵树冠，"
            "再按树冠透射率计算多树重叠后的有效遮挡量。布局层面的权重保留多树阴影并集；为了展示单棵树到热区的路径，"
            "图中进一步将同一条射线上的 overlap-corrected blocked beam weight 在被击中的树木之间等分。"
            "这种等分只用于解释 tree-zone-time 路径，不改变 M7 代理模型的训练输入。",
            normal_style,
        ),
        (
            "图 3-9a 和图 3-9b 对比了六类代表优化布局中的超图路径权重与 EnergyPlus 热区冷负荷响应。"
            "全年总能耗最优、峰值最优和成本平衡方案的直接遮阳路径主要集中在底层和中间层的西侧、东侧热区，"
            "这与 EnergyPlus 中西侧和东侧周边热区冷负荷降幅较大的结果一致。采暖保护型方案的直接遮阳路径较弱，"
            "说明它通过减少高太阳得热窗口的遮挡来控制冬季采暖惩罚。",
            normal_style,
        ),
    ]

    for text, style in zone_texts:
        add_text_before(anchor, text, style=style)

    add_picture_before(anchor, FIG_ZONE, width_cm=16.0)
    add_text_before(
        anchor,
        (
            "图 3-9 热区级动态超图解释。a 为六类代表布局中不同热区获得的 M7 直接冷负荷遮阳路径权重占比；"
            "b 为相同布局的 EnergyPlus 热区冷负荷降低；c 为全部样本中热区级 M7 cooling weight 与 EnergyPlus "
            "热区冷负荷降低之间的关系；d 为各热区中直接遮阳权重与冷负荷响应的相关性；e 为全年总 HVAC 最优方案中"
            "主要 zone-time 路径的组成；f 为不同代表布局中 top-k tree-zone-time 路径的累积贡献。"
            "该图说明，M7 不只给出整栋建筑能耗预测，还能把遮阳作用定位到具体立面、楼层、热区和时间组。",
        ),
        style=normal_style,
    )
    add_text_before(
        anchor,
        (
            "从所有周边热区来看，M7 cooling weight 与 EnergyPlus 热区冷负荷降低之间的 Pearson 相关系数为 0.71。"
            "其中，底层西侧和中间层西侧的相关性最高，分别约为 0.96 和 0.94；底层南侧为 0.92；"
            "底层和中间层东侧分别约为 0.85 和 0.83。顶部热区和部分北侧热区的直接遮阳权重接近零，"
            "但仍可能出现小幅冷负荷变化，这反映了建筑热容、区间传热和 HVAC 系统响应带来的间接影响。"
            "因此，热区级超图更适合解释直接太阳遮挡路径，而 EnergyPlus 仍负责完整的热平衡响应。",
        ),
        style=normal_style,
    )
    add_text_before(
        anchor,
        (
            "图 3-9e 进一步显示，全年总 HVAC 最优方案的关键路径不是单一热区或单一时间组，而是由西侧夏季下午、"
            "东侧峰值冷负荷时段、南侧冬季晴天和占用太阳时段共同组成。"
            "这解释了为什么总能耗最优布局不是简单地把所有树放在某一个立面，而是在东、西、南和角部树位之间形成组合。"
            "图 3-9f 也表明，多树方案的贡献更分散：总能耗最优方案的前 10 条路径贡献约 38.6%，前 20 条路径贡献约 64.1%；"
            "少树高效和峰值/单树高效方案则更依赖少数高价值路径，前 10 条路径贡献分别约 66.6% 和 81.3%。",
        ),
        style=normal_style,
    )


def renumber_following_sections(doc: Document) -> None:
    window_idx = find_paragraph(doc, "3.8 窗位扰动测试")
    set_paragraph_text(doc.paragraphs[window_idx], "3.9 窗位扰动测试")

    wwr_idx = find_paragraph(doc, "3.9 WWR 敏感性分析")
    set_paragraph_text(doc.paragraphs[wwr_idx], "3.10 WWR 敏感性分析")

    conclusion_idx = find_paragraph(doc, "3.10 阶段性结论")
    set_paragraph_text(doc.paragraphs[conclusion_idx], "3.11 阶段性结论")

    # The inserted zone figure takes Fig. 3-9, so later figure numbers shift.
    window_idx = find_paragraph(doc, "3.9 窗位扰动测试")
    wwr_idx = find_paragraph(doc, "3.10 WWR 敏感性分析")
    conclusion_idx = find_paragraph(doc, "3.11 阶段性结论")
    replace_text_in_range(doc, window_idx + 1, wwr_idx, "图 3-9", "图 3-10")
    replace_text_in_range(doc, wwr_idx + 1, conclusion_idx, "图 3-10", "图 3-11")


def main() -> None:
    if not SOURCE_DOC.exists():
        raise FileNotFoundError(SOURCE_DOC)
    if not FIG_ZONE.exists():
        raise FileNotFoundError(FIG_ZONE)

    shutil.copy2(SOURCE_DOC, OUT_DOC)
    doc = Document(OUT_DOC)
    insert_zone_section(doc)
    renumber_following_sections(doc)

    joined = "\n".join(paragraph.text for paragraph in doc.paragraphs)
    if "M8" in joined or "M9" in joined:
        raise RuntimeError("Unexpected M8/M9 token found in updated manuscript.")
    for required in [
        "3.8 热区级动态超图解释",
        "图 3-9 热区级动态超图解释",
        "3.9 窗位扰动测试",
        "图 3-10 窗位扰动情景",
        "3.10 WWR 敏感性分析",
        "图 3-11 WWR 目标情景",
    ]:
        if required not in joined:
            raise RuntimeError(f"Required text not found: {required}")

    doc.save(OUT_DOC)
    shutil.copy2(OUT_DOC, OUT_DOC_CN)
    print(OUT_DOC)
    print(OUT_DOC_CN)


if __name__ == "__main__":
    main()
