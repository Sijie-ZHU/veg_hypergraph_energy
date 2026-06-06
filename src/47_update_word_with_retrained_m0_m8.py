"""Update manuscript DOCX after retraining M0-M8 on the 618-sample dataset."""

from __future__ import annotations

import shutil
from pathlib import Path

import pandas as pd
from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.shared import Cm


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DOC_DIR = PROJECT_ROOT.parent / "output" / "doc"
SOURCE_DOC_PATTERN = "*迁移敏感性更新.docx"
OUT_DOC = DOC_DIR / "动态超图植物配置优化_论文框架与方法结果_完整图文更新_M0-M8重训更新.docx"
FIG_PATH = PROJECT_ROOT / "outputs" / "figures" / "nature_surrogate_combined_comparison.png"
PREDICTION_TABLE = PROJECT_ROOT / "outputs" / "tables" / "surrogate_model_comparison_prediction_table.csv"
OPTIMIZATION_TABLE = PROJECT_ROOT / "outputs" / "tables" / "surrogate_model_comparison_optimization_table.csv"


def latest_source_doc() -> Path:
    docs = [path for path in DOC_DIR.glob(SOURCE_DOC_PATTERN) if not path.name.startswith("~$")]
    if not docs:
        raise FileNotFoundError(f"No DOCX found under {DOC_DIR} matching {SOURCE_DOC_PATTERN}")
    return max(docs, key=lambda path: path.stat().st_mtime)


def fmt(value: float) -> str:
    return f"{value:.3f}"


def load_stats() -> dict[str, dict[str, float]]:
    prediction = pd.read_csv(PREDICTION_TABLE).set_index("model_id")
    optimization = pd.read_csv(OPTIMIZATION_TABLE).set_index("model_id")
    stats: dict[str, dict[str, float]] = {}
    for model_id in prediction.index:
        stats[model_id] = {
            "cooling_rmse": float(prediction.loc[model_id, "Cooling_RMSE"]),
            "cooling_r2": float(prediction.loc[model_id, "Cooling_R2"]),
            "heating_rmse": float(prediction.loc[model_id, "Heating_RMSE"]),
            "heating_r2": float(prediction.loc[model_id, "Heating_R2"]),
            "total_rmse": float(prediction.loc[model_id, "Total HVAC_RMSE"]),
            "total_r2": float(prediction.loc[model_id, "Total HVAC_R2"]),
            "peak_rmse": float(prediction.loc[model_id, "Peak cooling_RMSE"]),
            "peak_r2": float(prediction.loc[model_id, "Peak cooling_R2"]),
            "pareto_f1": float(optimization.loc[model_id, "pareto_f1"]),
            "total_top10": float(optimization.loc[model_id, "Total HVAC_top10"]),
            "peak_top10": float(optimization.loc[model_id, "Peak cooling_top10"]),
        }
    return stats


def set_paragraph_text(paragraph, text: str) -> None:
    paragraph.clear()
    run = paragraph.add_run(text)
    run.font.name = "宋体"


def delete_paragraph(paragraph) -> None:
    element = paragraph._element
    element.getparent().remove(element)
    paragraph._p = paragraph._element = None


def update_model_table(doc: Document) -> None:
    for table in doc.tables:
        if not table.rows:
            continue
        header = [cell.text.strip() for cell in table.rows[0].cells]
        if header[:4] != ["Group", "Model", "Feature representation", "Purpose"]:
            continue
        rows = [
            ("Layout baseline", "M0", "Conventional layout counts", "Basic literature-style baseline"),
            ("Layout baseline", "M1", "Geometry-enhanced layout features", "Tests geometric descriptors"),
            ("Site-specific baseline", "M2", "68 binary candidate-position variables", "Strong but non-transferable fixed-site baseline"),
            ("Hypergraph ablation", "M3", "Static hypergraph only", "Tests hypergraph structure without time groups"),
            ("Hypergraph ablation", "M4", "Dynamic hypergraph only", "Tests tree-window/facade-zone-time representation"),
            ("Hybrid", "M5", "M0 + static hypergraph", "Tests added value of static HG features"),
            ("Hybrid", "M6", "M0 + dynamic hypergraph", "Tests added value of dynamic HG features"),
            ("Low-cost approximation", "M7", "M1 + geometric-potential dynamic HG", "Low-cost dynamic approximation"),
            ("Proposed model", "M8", "Ray-traced dynamic hypergraph", "Main physically explicit model"),
        ]
        for row_index, row_values in enumerate(rows, start=1):
            for col_index, value in enumerate(row_values):
                table.cell(row_index, col_index).text = value
        return
    raise RuntimeError("Could not find the M0-M8 model table.")


def update_paragraphs(doc: Document, stats: dict[str, dict[str, float]]) -> None:
    m0 = stats["M0"]
    m2 = stats["M2"]
    m7 = stats["M7"]
    m8 = stats["M8"]

    replacements = {
        "代理模型统一采用 LightGBM 回归器": (
            "代理模型统一采用 LightGBM 回归器，比较时只改变输入特征表示，以避免模型结构差异干扰对动态超图特征的判断。"
            "新版数据集包含 576 个分层随机布局和 41 个典型布局；分层随机布局按 4/1/1 重复拆分为 384 个训练样本、96 个验证样本和 96 个测试样本。"
            "41 个典型布局不参与训练，作为外部机制样本。模型输出包括年冷负荷变化率、年采暖负荷变化率、年总 HVAC 负荷变化率和峰值冷负荷变化率，"
            "并同时考察预测精度、Top-k 排序一致性、Pareto 集合一致性和学习曲线。"
        ),
        "为避免模型编号含义混淆": (
            "为避免模型编号含义混淆，本文将代理模型比较组织为六类：布局基线、场地绑定基线、超图消融、混合模型、低成本近似模型和最终提出模型。"
            "其中，M2 使用 68 个候选树位的 0/1 编码，作为强场地绑定基线；M7 和 M8 的超图结构相同，差别在于超边权重来源。"
            "M7 使用累计几何潜力权重，是计算成本较低的动态超图近似；M8 使用考虑多树阴影重叠的代表时段 ray tracing 权重，是本文主代理模型。"
        ),
        "图 3-3 比较了主要输入表示": (
            "图 3-3 比较了主要输入表示。M7 是累计几何潜力动态超图模型，M8 是考虑多树重叠的 ray tracing 动态超图主模型。"
            f"以年总 HVAC 为例，M0 的测试 RMSE 为 {fmt(m0['total_rmse'])} 个百分点，M7 降至 {fmt(m7['total_rmse'])} 个百分点，"
            f"M8 为 {fmt(m8['total_rmse'])} 个百分点。M7 在全年总量预测上最低，说明低成本几何潜力权重已经捕捉到主要能耗趋势。"
            f"峰值冷负荷方面，M0 的 RMSE 为 {fmt(m0['peak_rmse'])}，M7 为 {fmt(m7['peak_rmse'])}，"
            f"M8 降至 {fmt(m8['peak_rmse'])}，R2 为 {fmt(m8['peak_r2'])}。这表明考虑树木重叠和实际窗面射线关系后，"
            "模型对峰值时段的局部遮阳响应更敏感。"
        ),
        "从误差结构看，M8 的优势主要体现在两个方面": (
            "从误差结构看，M7 和 M8 的优势不同。M7 在冷负荷、采暖负荷和年总 HVAC 预测上取得最低 RMSE，说明累计几何潜力权重适合快速估计全年能耗趋势。"
            "M8 则在峰值冷负荷上表现最好，RMSE 低于 M7，并且直接表达同一太阳射线被多棵树遮挡时的综合透射效果。"
            "因此，M8 的价值不在于所有指标都压过 M7，而在于它用更接近物理过程的方式表达 tree-window-zone-time 关系，"
            "特别适合解释峰值冷负荷、局部遮阳和多树协同效应。"
        ),
        "固定点位编码 M2 的表现仍然很强": (
            "固定点位编码 M2 在 Pareto 集识别上仍然很强，这一点并不矛盾。M2 直接把 68 个候选点的 0/1 状态输入模型，相当于让模型记住当前场地的点位经验。"
            "在候选点数量、建筑尺寸、窗户分布和气候文件都不变时，它可以成为一个很强的 site-specific baseline。"
            "但这种表示几乎不能迁移到新的候选点系统；一旦改变点间距、建筑尺寸、WWR、窗户位置或气候城市，原来的 68 维位置含义就会失效。"
            "相比之下，M8 的输入是由树冠、太阳射线、窗户、热区和时间组计算出来的关系权重。即使未来候选点数量或窗户分布变化，仍可以用同一规则重建超图特征。"
        ),
        "M2 固定候选点编码在 Pareto F1 上仍然很高": (
            f"M2 固定候选点编码在 Pareto F1 上最高，为 {fmt(m2['pareto_f1'])}，说明在固定候选点系统内，0/1 点位向量对“哪个布局好”有很强的记忆能力。"
            f"M7 和 M8 的 Pareto F1 分别为 {fmt(m7['pareto_f1'])} 和 {fmt(m8['pareto_f1'])}，均高于 M0 的 {fmt(m0['pareto_f1'])}。"
            "这说明动态超图特征在保留较好优化筛选能力的同时，提供了比固定点位编码更清晰的物理解释路径。"
            "因此本文将 M2 作为强场地绑定基线保留，将 M8 作为主代理模型；M7 则作为低成本近似模型，用于说明不做 ray tracing 时仍能获得相当好的全年能耗预测。"
        ),
        "图 3-3 代理模型比较": (
            "图 3-3 代理模型比较。a 为四个目标的测试 RMSE；b 为 M0、M7 和 M8 的总 HVAC 预测散点；"
            "c-d 为 Top-10 排序和 Pareto 集一致性；e-f 为学习曲线。M7 在年冷负荷、采暖负荷和总 HVAC 预测上误差最低，"
            "M8 在峰值冷负荷预测上误差最低，并显式考虑多树阴影重叠。综合物理可解释性、峰值响应和可扩展性，本文将 M8 作为主代理模型，"
            "同时保留 M7 作为低成本动态超图近似。"
        ),
    }

    for paragraph in doc.paragraphs:
        text = paragraph.text.strip()
        for prefix, replacement in replacements.items():
            if text.startswith(prefix):
                set_paragraph_text(paragraph, replacement)
                break


def replace_surrogate_figure(doc: Document) -> None:
    caption = None
    for paragraph in doc.paragraphs:
        if paragraph.text.strip().startswith("图 3-3 代理模型比较"):
            caption = paragraph
            break
    if caption is None:
        raise RuntimeError("Could not find Figure 3-3 caption.")

    previous = caption._p.getprevious()
    if previous is not None and previous.xpath(".//w:drawing"):
        previous.getparent().remove(previous)

    image_paragraph = caption.insert_paragraph_before("")
    image_paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
    image_paragraph.add_run().add_picture(str(FIG_PATH), width=Cm(16.5))


def main() -> None:
    source = latest_source_doc()
    if not FIG_PATH.exists():
        raise FileNotFoundError(FIG_PATH)
    shutil.copy2(source, OUT_DOC)
    doc = Document(OUT_DOC)
    stats = load_stats()
    update_model_table(doc)
    update_paragraphs(doc, stats)
    replace_surrogate_figure(doc)
    doc.save(OUT_DOC)
    print(f"Updated manuscript: {OUT_DOC}")


if __name__ == "__main__":
    main()
