"""Apply formal paper-facing model names to the manuscript DOCX."""

from __future__ import annotations

import shutil
from pathlib import Path

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml.ns import qn
from docx.shared import Cm


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DOC_DIR = PROJECT_ROOT.parent / "output" / "doc"
FIG_PATH = PROJECT_ROOT / "outputs" / "figures" / "nature_surrogate_combined_comparison.png"


def latest_source_doc() -> Path:
    candidates = [
        path
        for path in DOC_DIR.glob("*.docx")
        if "M0-M8" in path.name and "模型命名更新" not in path.name and not path.name.startswith("~$")
    ]
    if not candidates:
        raise FileNotFoundError(f"No manuscript DOCX found in {DOC_DIR}")
    return max(candidates, key=lambda path: path.stat().st_mtime)


def set_font(run) -> None:
    run.font.name = "Times New Roman"
    run._element.rPr.rFonts.set(qn("w:eastAsia"), "宋体")


def set_text(paragraph, text: str) -> None:
    paragraph.clear()
    run = paragraph.add_run(text)
    set_font(run)


def update_model_table(doc: Document) -> None:
    rows = [
        ("Layout baseline", "M0", "Conventional layout descriptors", "Basic literature-style baseline"),
        ("Layout baseline", "M1", "Geometry-enhanced layout descriptors", "Tests geometric descriptors"),
        ("Site-specific baseline", "M2", "Fixed candidate-position encoding", "Strong but non-transferable fixed-site baseline"),
        ("Hypergraph ablation", "M3", "Static hypergraph descriptors", "Tests hypergraph structure without time groups"),
        ("Hypergraph ablation", "M4", "Dynamic hypergraph descriptors", "Tests tree-window/facade-zone-time representation"),
        ("Hybrid", "M5", "Conventional descriptors + static hypergraph", "Tests added value of static hypergraph descriptors"),
        ("Hybrid", "M6", "Conventional descriptors + dynamic hypergraph", "Tests added value of dynamic hypergraph descriptors"),
        ("Low-cost approximation", "M7", "Geometric-potential dynamic hypergraph", "Low-cost dynamic approximation"),
        ("Proposed model", "M8", "Ray-traced dynamic hypergraph", "Main physically explicit model"),
    ]
    for table in doc.tables:
        if not table.rows:
            continue
        header = [cell.text.strip() for cell in table.rows[0].cells]
        if header[:4] != ["Group", "Model", "Feature representation", "Purpose"]:
            continue
        for row_index, row_values in enumerate(rows, start=1):
            for col_index, value in enumerate(row_values):
                table.cell(row_index, col_index).text = value
        return


def update_paragraphs(doc: Document) -> None:
    replacements = {
        "最终主模型 M8 在 ray tracing 基础上进一步引入按树木数计算的重叠遮阳": (
            "主模型 M8 采用 ray-traced dynamic hypergraph 表示。其权重计算在 ray tracing 基础上进一步引入按树木数计算的多树遮阳综合透射。"
            "具体地，对每个布局、代表时间、窗面采样点和太阳射线，同时测试所有被选中的树；若同一条射线被 n 棵树截获，则综合遮挡率写为 1-tau^n，"
            "其中每棵树在该射线上最多计数一次，即使双交叉椭圆树冠被穿过两个面也仍按一棵树处理。随后将该遮挡权重按时间组、立面和热区聚合，作为 M8 的动态超图输入。"
            "因此，M7 表示低成本的 geometric-potential dynamic hypergraph，M8 表示 ray-traced dynamic hypergraph。当前 M8 仍采用代表时间组而非 8760 h 全年逐时 ray tracing；"
            "全年逐时遮阳面积和更完整的墙面遮阳并集可作为后续扩展。"
        ),
        "图 3-3 比较了主要输入表示": (
            "图 3-3 比较了主要输入表示。M7 是 geometric-potential dynamic hypergraph，M8 是 ray-traced dynamic hypergraph；"
            "多树遮挡的综合透射作为 M8 的权重计算细节处理。以年总 HVAC 为例，M0 的测试 RMSE 为 0.144 个百分点，M1 降至 0.118，"
            "M7 降至 0.089，M8 进一步降至 0.080，R2 为 0.984。峰值冷负荷方面，M0 的 RMSE 为 0.240，M7 为 0.154，M8 降至 0.114，R2 为 0.980。"
            "这说明几何增强特征已经能明显改善常规统计基线，而加入动态超图和 ray tracing 权重后，模型对全年能耗和峰值响应的预测都进一步提高。"
        ),
        "从误差结构看": (
            "从误差结构看，M8 在四个预测目标上均取得最低测试 RMSE，说明 ray-traced dynamic hypergraph 不仅改善峰值冷负荷预测，也改善了采暖负荷和全年总 HVAC 的估计。"
            "与 M7 相比，M8 的冷负荷 RMSE 从 0.091 降至 0.085，采暖负荷 RMSE 从 0.340 降至 0.278，总 HVAC RMSE 从 0.089 降至 0.080。"
            "因此，M7 可以作为低成本近似模型保留，而 M8 更适合作为论文主模型，因为它在较高预测精度之外，还把遮阳权重定义为 tree-window-zone-time 关系中的物理路径。"
        ),
        "热区级解释的目的": (
            "热区级解释的目的，是把“某个布局为什么有效”从整栋建筑指标拆解到具体的 tree-window-zone-time 路径。"
            "这里的解释不是对代理模型进行黑箱特征重要性排序，而是直接使用 M8 的 ray-traced 动态超边权重：先在同一窗面采样射线上合成多棵树的遮挡，"
            "再把权重映射到对应热区，并按布局、热区和时间组聚合。这样可以同时回答三个问题：哪些热区获得了主要遮阳收益，哪些时间组贡献最大，以及哪些具体树位构成了主导路径。"
        ),
        "图 3-7 热区级 M8 动态超图解释": (
            "图 3-7 热区级 M8 动态超图解释。a 为六类关键布局的 ray-traced 冷却路径权重占比；b 为相同布局的 EnergyPlus 热区冷负荷降低；"
            "c 为全部样本的热区冷却权重与热区冷负荷降低关系；d 为各外围热区中直接遮阳权重对冷负荷响应的解释力；"
            "e 为全年总 HVAC 最优方案中的主要 zone-time 路径；f 为关键布局中 Top-k 归因路径的累积权重贡献。"
            "该图表明，动态超图不仅能预测整栋能耗，也能把优化结果追溯到具体热区、时间组和高阶遮阳路径。"
        ),
    }
    text_replacements = {
        "M8 表示考虑多树重叠的 ray-traced 动态超图主模型": "M8 表示 ray-traced dynamic hypergraph 主模型",
        "考虑多树重叠的 ray-traced 动态超图": "ray-traced dynamic hypergraph",
        "overlap-aware ray-traced 动态超图": "ray-traced 动态超图",
        "M8 重叠修正 ray tracing 动态超图代理模型": "M8 ray-traced 动态超图代理模型",
        "重叠修正 ray-traced 动态超边": "ray-traced 动态超边",
        "重叠修正 ray-traced 冷却路径权重占比": "ray-traced 冷却路径权重占比",
    }
    for paragraph in doc.paragraphs:
        original = paragraph.text.strip()
        if not original:
            continue
        replaced = None
        for prefix, new_text in replacements.items():
            if original.startswith(prefix):
                replaced = new_text
                break
        if replaced is None:
            replaced = original
            for old, new in text_replacements.items():
                replaced = replaced.replace(old, new)
        if replaced != original:
            set_text(paragraph, replaced)


def replace_surrogate_figure(doc: Document) -> None:
    if not FIG_PATH.exists():
        return
    caption = None
    for paragraph in doc.paragraphs:
        if paragraph.text.strip().startswith("图 3-3 代理模型比较"):
            caption = paragraph
            break
    if caption is None:
        return
    previous = caption._p.getprevious()
    if previous is not None and previous.xpath(".//w:drawing"):
        previous.getparent().remove(previous)
    image_paragraph = caption.insert_paragraph_before("")
    image_paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
    image_paragraph.add_run().add_picture(str(FIG_PATH), width=Cm(16.5))


def main() -> None:
    source = latest_source_doc()
    out_doc = source.with_name(f"{source.stem}_模型命名更新.docx")
    shutil.copy2(source, out_doc)
    doc = Document(out_doc)
    update_model_table(doc)
    update_paragraphs(doc)
    replace_surrogate_figure(doc)
    doc.save(out_doc)
    print(out_doc)


if __name__ == "__main__":
    main()
