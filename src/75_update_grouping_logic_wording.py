"""Update manuscript wording after regrouping M7 mechanism features by level."""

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

SOURCE_DOC = DOC_DIR / "paper_figures_m7_zone_explanation_labels_updated.docx"
OUT_DOC = DOC_DIR / "paper_figures_m7_zone_explanation_regrouped.docx"
OUT_DOC_CN = DOC_DIR / "动态超图植物配置优化_论文框架与方法结果_热区超图解释_分组逻辑更新.docx"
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


def main() -> None:
    if not SOURCE_DOC.exists():
        raise FileNotFoundError(SOURCE_DOC)
    if not FIG_M7_MECHANISM.exists():
        raise FileNotFoundError(FIG_M7_MECHANISM)

    shutil.copy2(SOURCE_DOC, OUT_DOC)
    doc = Document(OUT_DOC)

    replace_picture(doc.paragraphs[110], FIG_M7_MECHANISM, width_cm=16.0)
    set_paragraph_text(
        doc.paragraphs[101],
        (
            "为避免将不同物理含义的时间特征和空间特征混在同一层级，本文将 M7 输入特征按信息聚合层级重新划分为四组。"
            "第一组为 Layout descriptors，即不依赖 ray tracing 的布局描述，包括树木数量、方位、距离、角点、重心、"
            "分散度和熵等；第二组为 Building shading weights，即整栋建筑层面的多树重叠校正遮阳权重；"
            "第三组为 Facade shading weights，即东、南、西、北立面层面的遮阳权重；第四组为 Zone shading weights，"
            "即周边热区层面的遮阳权重。不同时间组，包括冷负荷季、采暖季、过渡季、全年占用太阳时段、峰值冷负荷时段"
            "以及 heating_solar_south_top30，均被纳入相应的 building/facade/zone 遮阳权重组，而不是作为并列的单独特征组。"
        ),
    )
    set_paragraph_text(
        doc.paragraphs[102],
        (
            "分组置换重要性通过随机打乱某一组特征并记录测试集 RMSE 的增加量来衡量模型依赖。结果表明，"
            "Building shading weights 是四个预测目标中最重要的特征组，其归一化重要性均为 1.00。"
            "这说明 M7 首先依赖整栋建筑尺度的 overlap-corrected ray-traced shading 来判断植物布局的总体能耗效应。"
            "Layout descriptors 仍然提供辅助信息，其在冷负荷、总 HVAC 和峰值冷负荷中的归一化重要性分别约为 0.13、"
            "0.13 和 0.21，说明树木数量、方位、距离和角点等几何描述不能替代动态遮阳权重，但能够补充树群整体形态信息。"
        ),
    )
    set_paragraph_text(
        doc.paragraphs[103],
        (
            "Facade shading weights 和 Zone shading weights 的全局置换重要性较低，并不表示立面和热区信息没有物理意义。"
            "原因是整栋建筑遮阳权重本身已经吸收了大量同源 ray-tracing 信息，立面和热区特征与其存在明显相关性。"
            "因此，图 3-7a 更适合被解读为不同空间聚合层级对预测误差的边际贡献，而图 3-7b 和图 3-7c 则进一步展开"
            "立面和热区内部的物理差异。立面级解释显示，南向遮阳对采暖负荷和总 HVAC 负荷预测最敏感；"
            "峰值冷负荷预测中，东向特征的重要性最高，说明当前南京气象和办公运行时段下，峰值负荷排序并不完全由单一西晒机制控制。"
        ),
    )
    set_paragraph_text(
        doc.paragraphs[104],
        (
            "heating_solar_south_top30 不再作为图 3-7a 中的独立并列组，而是作为采暖敏感时间组进入 building、facade 和 zone "
            "三类遮阳权重。这样处理更符合层级逻辑：图 3-7a 回答模型依赖哪一层空间信息，图 3-7b 和图 3-7c 再回答这些遮阳信息"
            "主要来自哪些立面和热区。EnergyPlus 热区响应验证了模型解释的方向：617 个植物布局样本中，西侧周边热区的中位冷负荷降低最显著，"
            "底层、西侧中间层和西侧顶层分别约为 10.98%、9.91% 和 7.22%。楼层差异也较明显，底层和中间层通常比顶层受益更大，"
            "这与树冠高度和窗户遮挡范围一致。"
        ),
    )
    set_paragraph_text(
        doc.paragraphs[111],
        (
            "图 3-7 M7 代理模型的机制解释。a 为按信息聚合层级划分的分组置换重要性：Layout descriptors 表示树木数量、"
            "方位、距离、角点和离散程度等布局描述，Building shading weights 表示整栋建筑层面的多树重叠校正遮阳权重，"
            "Facade shading weights 表示立面层面的遮阳权重，Zone shading weights 表示热区层面的遮阳权重；"
            "b 为不同立面的遮阳机制贡献；c 为不同方位热区的遮阳贡献；d 为 EnergyPlus 样本中不同楼层和立面的中位冷负荷降低。"
            "图中数值为各目标内归一化后的 RMSE 增量或中位百分比变化。"
        ),
    )

    joined = "\n".join(paragraph.text for paragraph in doc.paragraphs)
    for token in ["Overall overlap", "Winter south solar loss", "五类物理特征组", "Winter south-solar", "M8", "M9"]:
        if token in joined:
            raise RuntimeError(f"Unexpected token remains in manuscript: {token}")
    if "Building shading weights" not in joined or "按信息聚合层级" not in joined:
        raise RuntimeError("Updated grouping wording not found.")

    doc.save(OUT_DOC)
    shutil.copy2(OUT_DOC, OUT_DOC_CN)
    print(OUT_DOC)
    print(OUT_DOC_CN)


if __name__ == "__main__":
    main()
