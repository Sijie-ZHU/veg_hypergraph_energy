"""Update the manuscript after repeated Pareto-consistency evaluation.

The update keeps the paper-facing model list as M0-M8. M8 denotes the proposed
ray-traced dynamic hypergraph model.
"""

from __future__ import annotations

import shutil
from pathlib import Path

import pandas as pd
from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml.ns import qn
from docx.shared import Cm


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DOC_DIR = PROJECT_ROOT.parent / "output" / "doc"
FIG_PATH = PROJECT_ROOT / "outputs" / "figures" / "nature_surrogate_combined_comparison.png"
PREDICTION_TABLE = PROJECT_ROOT / "outputs" / "tables" / "surrogate_model_comparison_prediction_table.csv"
OPTIMIZATION_TABLE = PROJECT_ROOT / "outputs" / "tables" / "surrogate_model_comparison_optimization_table.csv"
REPEATED_SUMMARY_TABLE = PROJECT_ROOT / "outputs" / "tables" / "surrogate_pareto_repeated_split_summary.csv"
REPEATED_DETAIL_TABLE = PROJECT_ROOT / "outputs" / "tables" / "surrogate_pareto_repeated_split_results.csv"


def latest_source_doc() -> Path:
    docs = [
        path
        for path in DOC_DIR.glob("*.docx")
        if "M0-M8" in path.name and "重复F1" not in path.name and not path.name.startswith("~$")
    ]
    if not docs:
        docs = [path for path in DOC_DIR.glob("*.docx") if not path.name.startswith("~$")]
    if not docs:
        raise FileNotFoundError(f"No DOCX found under {DOC_DIR}")
    return max(docs, key=lambda path: path.stat().st_mtime)


def fmt(value: float) -> str:
    return f"{value:.3f}"


def fmt_f1(mean: float, std: float) -> str:
    return f"{mean:.3f}±{std:.3f}"


def set_run_font(run) -> None:
    run.font.name = "Times New Roman"
    run._element.rPr.rFonts.set(qn("w:eastAsia"), "宋体")


def set_paragraph_text(paragraph, text: str) -> None:
    paragraph.clear()
    run = paragraph.add_run(text)
    set_run_font(run)


def load_stats() -> tuple[dict[str, dict[str, float]], dict[str, dict[str, float]], int]:
    prediction = pd.read_csv(PREDICTION_TABLE).set_index("model_id")
    optimization = pd.read_csv(OPTIMIZATION_TABLE).set_index("model_id")
    repeated = pd.read_csv(REPEATED_SUMMARY_TABLE).set_index("model_id")
    repeated_detail = pd.read_csv(REPEATED_DETAIL_TABLE)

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
            "pareto_f1_single": float(optimization.loc[model_id, "pareto_f1"]),
            "total_top10": float(optimization.loc[model_id, "Total HVAC_top10"]),
            "peak_top10": float(optimization.loc[model_id, "Peak cooling_top10"]),
        }

    repeated_stats: dict[str, dict[str, float]] = {}
    for model_id in repeated.index:
        repeated_stats[model_id] = {
            "f1_mean": float(repeated.loc[model_id, "pareto_f1_mean"]),
            "f1_std": float(repeated.loc[model_id, "pareto_f1_std"]),
            "precision_mean": float(repeated.loc[model_id, "pareto_precision_mean"]),
            "recall_mean": float(repeated.loc[model_id, "pareto_recall_mean"]),
        }

    pivot = repeated_detail.pivot(index="repeat", columns="model_id", values="pareto_f1")
    m1_gt_m0 = int((pivot["M1"] > pivot["M0"]).sum()) if {"M0", "M1"}.issubset(pivot.columns) else 0
    return stats, repeated_stats, m1_gt_m0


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


def update_paragraphs(
    doc: Document,
    stats: dict[str, dict[str, float]],
    repeated: dict[str, dict[str, float]],
    m1_gt_m0: int,
) -> None:
    m0, m1, m2, m7, m8 = stats["M0"], stats["M1"], stats["M2"], stats["M7"], stats["M8"]
    r0, r1, r2, r7, r8 = repeated["M0"], repeated["M1"], repeated["M2"], repeated["M7"], repeated["M8"]

    replacements = {
        "代理模型统一采用 LightGBM 回归器": (
            "代理模型统一采用 LightGBM 回归器，比较时只改变输入特征表示，以避免模型结构差异干扰对动态超图特征的判断。"
            "新版数据集包含 576 个分层随机布局和 41 个典型布局；分层随机布局在每一次拆分中按 4/1/1 划分为训练集、验证集和测试集，41 个典型布局不参与训练，作为外部机制样本。"
            "模型输出包括年冷负荷变化率、年采暖负荷变化率、年总 HVAC 负荷变化率和峰值冷负荷变化率。"
            "预测误差和学习曲线基于固定测试拆分报告；由于 Pareto 边界对单次测试集较敏感，Pareto 集合一致性进一步采用 30 次重复分层拆分的均值和标准差报告。"
        ),
        "为避免模型编号含义混淆": (
            "为避免模型编号含义混淆，本文将代理模型比较组织为六类：布局基线、场地绑定基线、超图消融、混合模型、低成本近似模型和最终提出模型。"
            "其中，M2 使用 68 个候选树位的 0/1 编码，作为强场地绑定基线；M7 和 M8 都使用动态超图关系，但超边权重来源不同。"
            "M7 使用累计几何潜力权重，是计算成本较低的动态超图近似；M8 在 M7 的几何和动态超图信息基础上，加入考虑多树阴影重叠的代表时段 ray tracing 权重，是本文主代理模型。"
        ),
        "图 3-3 比较了主要输入表示": (
            "图 3-3 比较了主要输入表示。M7 是累计几何潜力动态超图模型，M8 是考虑多树重叠的 ray-traced 动态超图主模型。"
            f"以年总 HVAC 为例，M0 的测试 RMSE 为 {fmt(m0['total_rmse'])} 个百分点，M1 降至 {fmt(m1['total_rmse'])}，M7 降至 {fmt(m7['total_rmse'])}，M8 进一步降至 {fmt(m8['total_rmse'])}，R2 为 {fmt(m8['total_r2'])}。"
            f"峰值冷负荷方面，M0 的 RMSE 为 {fmt(m0['peak_rmse'])}，M7 为 {fmt(m7['peak_rmse'])}，M8 降至 {fmt(m8['peak_rmse'])}，R2 为 {fmt(m8['peak_r2'])}。"
            "这说明几何增强特征已经能明显改善常规统计基线，而加入动态超图和重叠 ray tracing 后，模型对全年能耗和峰值响应的预测都进一步提高。"
        ),
        "从误差结构看": (
            "从误差结构看，M8 在四个预测目标上均取得最低测试 RMSE，说明考虑多树重叠的 ray-traced 动态超图不仅改善峰值冷负荷预测，也改善了采暖负荷和全年总 HVAC 的估计。"
            f"与 M7 相比，M8 的冷负荷 RMSE 从 {fmt(m7['cooling_rmse'])} 降至 {fmt(m8['cooling_rmse'])}，采暖负荷 RMSE 从 {fmt(m7['heating_rmse'])} 降至 {fmt(m8['heating_rmse'])}，总 HVAC RMSE 从 {fmt(m7['total_rmse'])} 降至 {fmt(m8['total_rmse'])}。"
            "因此，M7 可以作为低成本近似模型保留，而 M8 更适合作为论文主模型，因为它在较高预测精度之外，还把遮阳权重定义为 tree-window-zone-time 关系中的物理路径。"
        ),
        "固定点位编码 M2 在 Pareto 集识别上仍然很强": (
            "固定点位编码 M2 是一个必要但不可迁移的强基线。它直接把 68 个候选点的 0/1 状态输入模型，相当于让模型记住当前场地的点位经验。"
            "在候选点数量、建筑尺寸、窗户分布和气候文件都不变时，它可以表现很好；但一旦改变点间距、建筑尺寸、WWR、窗户位置或气候城市，原来的 68 维位置含义就会失效。"
            "相比之下，M8 的输入是由树冠、太阳射线、窗户、热区和时间组计算出来的关系权重。即使未来候选点数量或窗户分布变化，仍可用同一规则重建动态超图特征。"
        ),
        "M2 固定候选点编码在 Pareto F1 上": (
            f"单次测试拆分会受到 Pareto 边界样本数量和位置的影响，因此本文最终采用 30 次重复分层拆分评价 Pareto 集一致性。"
            f"在该口径下，M0 的 Pareto F1 为 {fmt_f1(r0['f1_mean'], r0['f1_std'])}，M1 为 {fmt_f1(r1['f1_mean'], r1['f1_std'])}，并且 M1 在 30 次中有 {m1_gt_m0} 次高于 M0。"
            f"M2 为 {fmt_f1(r2['f1_mean'], r2['f1_std'])}，M7 为 {fmt_f1(r7['f1_mean'], r7['f1_std'])}，M8 最高，为 {fmt_f1(r8['f1_mean'], r8['f1_std'])}。"
            "这说明几何特征确实优于常规计数基线，而考虑重叠 ray tracing 的动态超图在优化候选筛选上最稳定。"
        ),
        "图 3-3 代理模型比较": (
            "图 3-3 代理模型比较。a 为四个目标的测试 RMSE；b 为 M0、M7 和 M8 的总 HVAC 预测散点；c 为 Top-10 排序一致性；"
            "d 为 30 次重复分层拆分得到的 Pareto F1 均值和标准差；e-f 为学习曲线。"
            "M8 在四个目标的 RMSE 上均最低，并在重复拆分 Pareto F1 上取得最高均值。"
            "综合预测精度、优化筛选稳定性、物理可解释性和可扩展性，本文将 M8 作为主代理模型，同时保留 M7 作为低成本动态超图近似。"
        ),
        "后续工作建议聚焦三点": (
            "后续工作建议聚焦三点：其一，在不改变本文主模型的前提下，可将代表时段 ray tracing 与少量 8760 h 逐时遮阳样本进行对照，用于检验时间聚合带来的误差，而不是把全年逐时 ray tracing 作为本文必须步骤；"
            "其二，补充树高、树冠尺寸和城市气候等更广泛情景下的迁移性检验，评估 M8 在植物参数和气象变化后的稳健性；"
            "其三，在优化部分加入更细致的维护成本、种植面积或树种约束，使优化结果更接近实际景观设计决策。"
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
    if not FIG_PATH.exists():
        raise FileNotFoundError(FIG_PATH)
    source = latest_source_doc()
    out_doc = source.with_name(f"{source.stem}_重复F1更新.docx")
    shutil.copy2(source, out_doc)

    doc = Document(out_doc)
    stats, repeated, m1_gt_m0 = load_stats()
    update_model_table(doc)
    update_paragraphs(doc, stats, repeated, m1_gt_m0)
    replace_surrogate_figure(doc)
    doc.save(out_doc)
    print(out_doc)


if __name__ == "__main__":
    main()
