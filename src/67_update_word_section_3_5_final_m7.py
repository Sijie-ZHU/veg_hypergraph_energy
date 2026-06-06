"""Update Section 3.5 in the manuscript with final M7 optimization results."""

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
SOURCE_DOC = DOC_DIR / "动态超图植物配置优化_论文框架与方法结果_完整图文更新_最终M7更新.docx"
OUT_DOC = DOC_DIR / "动态超图植物配置优化_论文框架与方法结果_完整图文更新_最终M7更新_3.5更新.docx"
FIG_PATH = PROJECT_ROOT / "outputs" / "figures" / "nature_optimization_candidate_pareto.png"
SUMMARY_CSV = PROJECT_ROOT / "outputs" / "tables" / "optimization_candidate_pool_summary.csv"
REPS_CSV = PROJECT_ROOT / "outputs" / "tables" / "optimization_representative_layouts.csv"


def set_font(run) -> None:
    run.font.name = "Times New Roman"
    run._element.rPr.rFonts.set(qn("w:eastAsia"), "宋体")


def set_text(paragraph, text: str) -> None:
    paragraph.clear()
    run = paragraph.add_run(text)
    set_font(run)


def summary_value(summary: pd.DataFrame, summary_type: str, category: str) -> float:
    row = summary[
        summary["summary_type"].eq(summary_type)
        & summary["category"].astype(str).eq(str(category))
    ].iloc[0]
    return float(row["value"])


def fmt(value: float) -> str:
    return f"{value:.2f}"


def replace_picture(paragraph, image_path: Path, width_cm: float = 16.0) -> None:
    paragraph.clear()
    paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = paragraph.add_run()
    run.add_picture(str(image_path), width=Cm(width_cm))


def main() -> None:
    if not SOURCE_DOC.exists():
        raise FileNotFoundError(SOURCE_DOC)
    if not FIG_PATH.exists():
        raise FileNotFoundError(FIG_PATH)
    shutil.copy2(SOURCE_DOC, OUT_DOC)

    summary = pd.read_csv(SUMMARY_CSV)
    reps = pd.read_csv(REPS_CSV)
    doc = Document(OUT_DOC)

    pool_total = int(summary_value(summary, "pool_total", "all"))
    fixed_total = int(summary_value(summary, "fixed_n_pareto_total", "all"))
    cross_total = int(summary_value(summary, "cross_n_cost_pareto_total", "all"))
    by_n = {
        int(n): int(summary_value(summary, "fixed_n_pareto_by_N", str(n)))
        for n in [4, 8, 12, 16]
    }
    total_min = summary_value(summary, "prediction_min", "pred_annual_total_hvac_kwh_pct_change")
    total_median = summary_value(summary, "prediction_median", "pred_annual_total_hvac_kwh_pct_change")
    total_max = summary_value(summary, "prediction_max", "pred_annual_total_hvac_kwh_pct_change")
    peak_min = summary_value(summary, "prediction_min", "pred_peak_cooling_kw_pct_change")
    peak_median = summary_value(summary, "prediction_median", "pred_peak_cooling_kw_pct_change")
    heating_min = summary_value(summary, "prediction_min", "pred_annual_heating_kwh_pct_change")
    heating_median = summary_value(summary, "prediction_median", "pred_annual_heating_kwh_pct_change")
    heating_max = summary_value(summary, "prediction_max", "pred_annual_heating_kwh_pct_change")

    best_total = reps[
        reps["representative_source"].eq("cost_aware")
        & reps["representative_criterion"].eq("minimum_total_hvac")
    ].iloc[0]
    cost_balanced = reps[
        reps["representative_source"].eq("cost_aware")
        & reps["representative_criterion"].eq("balanced_with_tree_count")
    ].iloc[0]
    low_tree = reps[
        reps["representative_source"].eq("cost_aware")
        & reps["representative_criterion"].eq("minimum_tree_count_then_total")
    ].iloc[0]

    set_text(
        doc.paragraphs[86],
        (
            f"基于最终 M7 代理模型，本文重新生成并筛选一个大规模合法候选池。候选池按照 4 个树木数量水平、"
            f"8 类方位模式、3 类距离模式和每层 60 次重复抽样构建，共得到 {pool_total} 个候选布局；"
            "所有布局均满足树间距、禁植点、候选树位和布置模式约束。与训练样本不同，这一候选池不再用于训练模型，"
            "而是用于检验 M7 是否能够在更大的设计空间中快速识别有潜力的植物配置。每个候选布局均重新计算 "
            "annual-smoothed ray-traced 动态超图特征和 heating_solar_south_top30 采暖敏感时间组特征，"
            "再由训练好的 M7 预测年冷负荷、年采暖负荷、年总 HVAC 和峰值冷负荷变化。"
        ),
    )
    set_text(
        doc.paragraphs[87],
        (
            "Pareto 分析采用两种口径。第一种是固定树木数量的 Pareto 分析，即分别在 N=4、8、12 和 16 的布局中，"
            "以年总 HVAC 变化、峰值冷负荷变化和采暖负荷变化为目标识别非支配解。该口径用于比较同一成本水平下的空间布置质量，"
            f"共得到 {fixed_total} 个固定 N Pareto 布局，其中 N=4、8、12 和 16 分别为 "
            f"{by_n[4]}、{by_n[8]}、{by_n[12]} 和 {by_n[16]} 个。第二种是跨 N 的成本感知 Pareto 分析，"
            f"在上述三个能耗目标之外加入树木数量 N 作为成本目标，共得到 {cross_total} 个非支配布局。"
            "因此，本节不是只寻找“树最多、遮阳最强”的方案，而是同时保留低成本、高削峰和全年能耗平衡等不同设计角色。"
        ),
    )
    set_text(
        doc.paragraphs[88],
        (
            f"候选池预测结果显示，年总 HVAC 变化范围约为 {fmt(total_min)}% 至 {fmt(total_max)}%，中位数为 {fmt(total_median)}%；"
            f"峰值冷负荷变化的中位数为 {fmt(peak_median)}%，最优值达到 {fmt(peak_min)}%；"
            f"采暖负荷均表现为增加，范围约为 +{fmt(heating_min)}% 至 +{fmt(heating_max)}%，中位数为 +{fmt(heating_median)}%。"
            f"年总 HVAC 最优和峰值冷负荷最优在当前候选池中均对应 {best_total['layout_id']}，为 {int(best_total['N_tree'])} 棵树方案，"
            f"预测总 HVAC 降低 {fmt(abs(best_total['pred_annual_total_hvac_kwh_pct_change']))}%，峰值冷负荷降低 "
            f"{fmt(abs(best_total['pred_peak_cooling_kw_pct_change']))}%，但采暖负荷增加 +{fmt(best_total['pred_annual_heating_kwh_pct_change'])}%。"
            f"相比之下，成本平衡方案 {cost_balanced['layout_id']} 使用 {int(cost_balanced['N_tree'])} 棵树，"
            f"预测总 HVAC 降低 {fmt(abs(cost_balanced['pred_annual_total_hvac_kwh_pct_change']))}%，峰值冷负荷降低 "
            f"{fmt(abs(cost_balanced['pred_peak_cooling_kw_pct_change']))}%，采暖惩罚为 +{fmt(cost_balanced['pred_annual_heating_kwh_pct_change'])}%。"
            f"少树高效方案 {low_tree['layout_id']} 仅使用 {int(low_tree['N_tree'])} 棵树，仍可获得 "
            f"{fmt(abs(low_tree['pred_annual_total_hvac_kwh_pct_change']))}% 的总 HVAC 降低。"
            "这说明优化结果不应只报告单一最优点，而应以 Pareto 集形式呈现不同树木数量、冷负荷收益和冬季采暖损失之间的权衡。"
        ),
    )
    replace_picture(doc.paragraphs[89], FIG_PATH)
    set_text(
        doc.paragraphs[90],
        (
            f"图 3-4 基于最终 M7 代理模型筛选得到的优化候选池与 Pareto 结构。"
            f"Pareto 解由年总 HVAC、峰值冷负荷和采暖负荷增加三个目标共同识别，图中 a-b 为年总 HVAC 与峰值冷负荷平面的二维投影，点颜色表示第三目标，即采暖负荷增加。"
            f"a，{pool_total} 个候选布局的预测分布，着色空心点表示将树木数量作为成本目标后的跨 N Pareto 解；"
            "b，固定树木数量条件下的三目标 Pareto 前沿投影，点形状表示树木数量，颜色表示采暖惩罚；"
            "c，树木数量增加带来的总 HVAC 收益变化，点颜色同样表示采暖惩罚，黑线表示各树木数量下的最佳值，灰线表示第 25 百分位；"
            "d，若干代表性成本-性能折中方案的预测总 HVAC、峰值冷负荷和采暖负荷变化。"
        ),
    )

    doc.save(OUT_DOC)
    print(OUT_DOC)


if __name__ == "__main__":
    main()
