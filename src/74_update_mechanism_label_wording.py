"""Update M7 mechanism figure labels and caption in the latest manuscript."""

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

SOURCE_DOC = DOC_DIR / "paper_figures_m7_zone_explanation_updated.docx"
OUT_DOC = DOC_DIR / "paper_figures_m7_zone_explanation_labels_updated.docx"
OUT_DOC_CN = DOC_DIR / "动态超图植物配置优化_论文框架与方法结果_热区超图解释_标签更新.docx"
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


def find_caption(doc: Document, prefix: str) -> int:
    for index, paragraph in enumerate(doc.paragraphs):
        if paragraph.text.strip().startswith(prefix):
            return index
    raise ValueError(f"Caption not found: {prefix}")


def main() -> None:
    if not SOURCE_DOC.exists():
        raise FileNotFoundError(SOURCE_DOC)
    if not FIG_M7_MECHANISM.exists():
        raise FileNotFoundError(FIG_M7_MECHANISM)

    shutil.copy2(SOURCE_DOC, OUT_DOC)
    doc = Document(OUT_DOC)

    caption_idx = find_caption(doc, "图 3-7 M7")
    replace_picture(doc.paragraphs[caption_idx - 1], FIG_M7_MECHANISM, width_cm=16.0)
    set_paragraph_text(
        doc.paragraphs[caption_idx],
        (
            "图 3-7 M7 代理模型的机制解释。a 为五类物理特征组对四个预测目标的分组置换重要性，"
            "其中 Layout descriptors 表示树木数量、方位、距离、角点和离散程度等布局描述，"
            "Overlap-corrected shading 表示考虑多树重叠后的总遮阳权重，Facade shading weights 和 "
            "Zone shading weights 分别表示立面和热区层面的遮阳权重，Winter south solar loss 表示冬季南向"
            "有利太阳得热被遮挡的权重；b 为不同立面的遮阳机制贡献；c 为不同方位热区的遮阳贡献；"
            "d 为 EnergyPlus 样本中不同楼层和立面的中位冷负荷降低。图中数值为各目标内归一化后的 "
            "RMSE 增量或中位百分比变化。"
        ),
    )

    joined = "\n".join(paragraph.text for paragraph in doc.paragraphs)
    for token in ["Overall overlap", "Annual facade", "Annual zone", "Winter south-solar", "M8", "M9"]:
        if token in joined:
            raise RuntimeError(f"Unexpected token remains in manuscript: {token}")
    if "Overlap-corrected shading" not in joined:
        raise RuntimeError("Updated feature label not found in manuscript.")

    doc.save(OUT_DOC)
    shutil.copy2(OUT_DOC, OUT_DOC_CN)
    print(OUT_DOC)
    print(OUT_DOC_CN)


if __name__ == "__main__":
    main()
