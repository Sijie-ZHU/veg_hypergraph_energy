"""Update Section 3.7 after revising the M7 mechanism figure.

The update clarifies that facade-level values in Fig. 3-7 are normalized
model-sensitivity values, not absolute energy contributions. It also explains
why east-facing window blocking is important for peak cooling in the present
case and why transition occupied solar blocking has a small nonzero association
with peak cooling.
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

SOURCE_DOC = DOC_DIR / "paper_figures_m7_zone_explanation_regrouped.docx"
OUT_DOC = DOC_DIR / "paper_figures_m7_mechanism_east_peak_explained.docx"
OUT_DOC_CN = DOC_DIR / "动态超图植物配置优化_论文框架与方法结果_机制解释_东向峰值说明.docx"
FIG_M7_MECHANISM = FIG_DIR / "nature_m7_mechanism_explanation.png"


def set_east_asian_font(run, font_name: str = "宋体") -> None:
    run.font.name = font_name
    run._element.rPr.rFonts.set(qn("w:eastAsia"), font_name)


def set_paragraph_text(paragraph, text: str) -> None:
    paragraph.clear()
    run = paragraph.add_run(text)
    set_east_asian_font(run)


def replace_picture(paragraph, image_path: Path, width_cm: float = 16.0) -> None:
    paragraph.clear()
    paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
    paragraph.add_run().add_picture(str(image_path), width=Cm(width_cm))


def find_paragraph(doc: Document, prefix: str) -> int:
    for idx, paragraph in enumerate(doc.paragraphs):
        if paragraph.text.strip().startswith(prefix):
            return idx
    raise ValueError(f"Paragraph not found: {prefix}")


def main() -> None:
    if not SOURCE_DOC.exists():
        raise FileNotFoundError(SOURCE_DOC)
    if not FIG_M7_MECHANISM.exists():
        raise FileNotFoundError(FIG_M7_MECHANISM)

    shutil.copy2(SOURCE_DOC, OUT_DOC)
    doc = Document(OUT_DOC)

    heading_idx = find_paragraph(doc, "3.7 M7 机制解释")
    caption_idx = find_paragraph(doc, "图 3-7 M7")

    replacements = {
        heading_idx + 1: (
            "为解释最终 M7 代理模型捕捉到的遮阳机制，本文将输入特征按信息来源重新划分为四类："
            "布局描述特征、整栋窗太阳遮挡指标、按立面聚合的窗太阳遮挡指标，以及与热区关联的窗太阳遮挡指标。"
            "其中，窗太阳遮挡指标并不是机器学习模型内部的回归权重，而是基于 IDF 几何、EPW 太阳辐射、太阳位置、树木布局和窗位关系，"
            "经 ray tracing 后处理得到的物理输入特征。它们描述某一布局在特定空间范围和时间组内减少了多少潜在窗太阳得热。"
        ),
        heading_idx + 2: (
            "图 3-7a 的分组置换重要性显示，整栋窗太阳遮挡指标是四个预测目标中最重要的输入块。"
            "这说明，对于当前规则矩形办公楼，模型首先依赖整栋建筑尺度的 overlap-corrected window solar blocking 来判断植物布局的总体能耗效应。"
            "布局描述特征仍然提供辅助信息，尤其对峰值冷负荷预测有一定贡献，说明树木数量、方位、距离、角点和树群离散程度等几何信息"
            "可以补充 ray-traced 遮阳指标未完全表达的布局形态差异。"
        ),
        heading_idx + 3: (
            "需要强调的是，图 3-7b 表示的是模型对不同立面窗太阳遮挡指标的相对敏感性，而不是各立面对全年能耗贡献的绝对大小。"
            "因此，东向在峰值冷负荷列中最高，并不意味着东向树对全年冷负荷改善一定超过西向树。"
            "在本模型的无树基准中，峰值冷负荷发生在 2017-07-31 10:00；该时刻东向窗太阳得热约为 14.32 kWh，高于南向的 8.43 kWh 和西向的 4.28 kWh。"
            "因此，东向窗遮挡指标对峰值冷负荷排序更敏感是合理的。相反，EnergyPlus 热区级结果表明，西向周边热区的全年冷负荷降低最显著，"
            "底层、中层和顶层西向热区的中位冷负荷降幅分别约为 10.98%、9.91% 和 7.22%。"
        ),
        heading_idx + 4: (
            "图 3-7c 进一步将遮阳指标按时间组展开。Annual occupied 对冷负荷和总 HVAC 的重要性最高，说明全年占用太阳时段内的累计遮阳强度"
            "能够代表多数布局的总体冷负荷收益；Heating occupied 和 Winter south solar top 30% 对采暖预测更敏感，体现了冬季南向有利太阳得热被遮挡后的采暖惩罚。"
            "Transition occupied 对峰值冷负荷存在小幅非零重要性，这里不应解释为过渡季遮阳直接导致夏季峰值负荷变化。更合理的理解是，"
            "过渡季占用太阳时段与冷负荷季及峰值时段共享一部分太阳高度、方位和 tree-window 几何关系，因而在机器学习模型中起到辅助识别布局遮阳形态的相关性描述符作用。"
        ),
    }
    for idx, text in replacements.items():
        set_paragraph_text(doc.paragraphs[idx], text)

    replace_picture(doc.paragraphs[caption_idx - 1], FIG_M7_MECHANISM, width_cm=16.0)
    set_paragraph_text(
        doc.paragraphs[caption_idx],
        (
            "图 3-7 M7 代理模型的机制解释。a 为按输入信息块划分的分组置换重要性，其中 Layout descriptors 表示树木数量、方位、距离、"
            "角点和离散程度等布局描述；Whole building window solar blocking 表示整栋建筑尺度的窗太阳遮挡指标；"
            "Facade window solar blocking 表示按立面聚合的窗太阳遮挡指标；Zone linked window solar blocking 表示与热区关联的窗太阳遮挡指标。"
            "b 为不同立面窗太阳遮挡指标的相对模型敏感性；c 为不同时间组窗太阳遮挡指标的相对模型敏感性；"
            "d 为 EnergyPlus 样本中不同楼层和立面的中位冷负荷降低。图 a-c 中数值为各预测目标内部归一化后的 RMSE 增量，"
            "用于表示模型敏感性，而不是绝对能耗贡献；图 d 中数值为中位百分比变化。"
        ),
    )

    joined = "\n".join(p.text for p in doc.paragraphs)
    required = [
        "峰值冷负荷发生在 2017-07-31 10:00",
        "Transition occupied 对峰值冷负荷存在小幅非零重要性",
        "不是绝对能耗贡献",
    ]
    for token in required:
        if token not in joined:
            raise RuntimeError(f"Expected wording missing: {token}")
    for token in ["Building shading weights", "Facade shading weights", "Zone shading weights"]:
        if token in joined:
            raise RuntimeError(f"Legacy wording remains: {token}")

    doc.save(OUT_DOC)
    shutil.copy2(OUT_DOC, OUT_DOC_CN)
    print(OUT_DOC)
    print(OUT_DOC_CN)


if __name__ == "__main__":
    main()
