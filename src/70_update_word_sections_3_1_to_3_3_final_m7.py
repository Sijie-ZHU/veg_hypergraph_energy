"""Update manuscript Sections 3.1-3.3 after the final north-side/M7 refresh."""

from __future__ import annotations

import shutil
from pathlib import Path

import numpy as np
import pandas as pd
from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml.ns import qn
from docx.shared import Cm


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DOC_DIR = PROJECT_ROOT.parent / "output" / "doc"
SOURCE_DOC = DOC_DIR / "动态超图植物配置优化_论文框架与方法结果_完整图文更新_最终M7更新_3.5_3.6更新.docx"
OUT_DOC = DOC_DIR / "动态超图植物配置优化_论文框架与方法结果_完整图文更新_最终M7更新_3.1-3.6更新.docx"

FIG_TYPICAL = PROJECT_ROOT / "outputs" / "figures" / "nature_typical_energy_results.png"
FIG_ENERGY_HYPERGRAPH = PROJECT_ROOT / "outputs" / "figures" / "nature_manuscript_energy_hypergraph.png"

RESULTS_ALL = PROJECT_ROOT / "outputs" / "tables" / "eplus_results_all_samples.csv"
RESULTS_RANDOM = PROJECT_ROOT / "outputs" / "tables" / "eplus_results_random.csv"
RESULTS_TYPICAL = PROJECT_ROOT / "outputs" / "tables" / "eplus_results_typical.csv"
LAYOUTS = PROJECT_ROOT / "data" / "processed" / "layout_samples.csv"
HYPER_CORR = PROJECT_ROOT / "data" / "hypergraph" / "hypergraph_weight_energy_correlations.csv"
ANNUAL_RAY = PROJECT_ROOT / "data" / "raytrace_hypergraph" / "layout_annual_smoothed_overlap_raytrace_summary.csv"
HEATING_RAY = PROJECT_ROOT / "data" / "raytrace_hypergraph" / "layout_heating_solar_selected_count_raytrace_summary.csv"


def set_font(run) -> None:
    run.font.name = "Times New Roman"
    run._element.rPr.rFonts.set(qn("w:eastAsia"), "宋体")


def set_text(paragraph, text: str) -> None:
    paragraph.clear()
    run = paragraph.add_run(text)
    set_font(run)


def replace_picture(paragraph, image_path: Path, width_cm: float = 16.0) -> None:
    paragraph.clear()
    paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = paragraph.add_run()
    run.add_picture(str(image_path), width=Cm(width_cm))


def reduction_columns(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["total_reduction"] = -df["annual_total_hvac_kwh_pct_change"]
    df["cooling_reduction"] = -df["annual_cooling_kwh_pct_change"]
    df["peak_reduction"] = -df["peak_cooling_kw_pct_change"]
    df["heating_penalty"] = df["annual_heating_kwh_pct_change"]
    return df


def f2(value: float) -> str:
    return f"{value:.2f}"


def corr(x: pd.Series, y: pd.Series) -> float:
    mask = np.isfinite(x.to_numpy(dtype=float)) & np.isfinite(y.to_numpy(dtype=float))
    return float(np.corrcoef(x[mask], y[mask])[0, 1])


def main() -> None:
    for path in [
        SOURCE_DOC,
        FIG_TYPICAL,
        FIG_ENERGY_HYPERGRAPH,
        RESULTS_ALL,
        RESULTS_RANDOM,
        RESULTS_TYPICAL,
        LAYOUTS,
        HYPER_CORR,
        ANNUAL_RAY,
        HEATING_RAY,
    ]:
        if not path.exists():
            raise FileNotFoundError(path)

    shutil.copy2(SOURCE_DOC, OUT_DOC)
    doc = Document(OUT_DOC)

    layouts = pd.read_csv(LAYOUTS)
    all_results = pd.read_csv(RESULTS_ALL)
    random_results = pd.read_csv(RESULTS_RANDOM)
    typical_results = pd.read_csv(RESULTS_TYPICAL)
    hyper_corr = pd.read_csv(HYPER_CORR)
    annual_ray = pd.read_csv(ANNUAL_RAY)
    heating_ray = pd.read_csv(HEATING_RAY)

    layout_meta = layouts[["layout_id", "orientation_pattern", "distance_pattern"]]
    all_veg = reduction_columns(
        all_results[all_results["sample_type"] != "baseline"].merge(layout_meta, on="layout_id", how="left")
    )
    random_veg = reduction_columns(random_results.merge(layout_meta, on="layout_id", how="left"))
    typical_veg = reduction_columns(
        typical_results[typical_results["layout_id"] != "L0000"].merge(layout_meta, on="layout_id", how="left")
    )

    n_typical = len(typical_veg)
    n_random = len(random_veg)
    n_all_veg = len(all_veg)

    typical_by_n = typical_veg.groupby("N_tree")[["total_reduction", "heating_penalty"]].median()
    typical_by_distance = typical_veg.groupby("distance_pattern")[["total_reduction", "heating_penalty"]].median()
    typical_orient = typical_veg.groupby("orientation_pattern")[["total_reduction", "peak_reduction"]].median()

    all_by_n = all_veg.groupby("N_tree")[["total_reduction", "cooling_reduction", "peak_reduction", "heating_penalty"]].median()
    best_random_total = random_veg.loc[random_veg["annual_total_hvac_kwh_pct_change"].idxmin()]
    best_random_cooling = random_veg.loc[random_veg["annual_cooling_kwh_pct_change"].idxmin()]

    corr_map = {
        row["weight_feature"]: float(row["pearson_r"])
        for _, row in hyper_corr.iterrows()
    }

    ray = all_results.merge(annual_ray, on=["layout_id", "layout_name", "sample_type", "N_tree"], how="left").merge(
        heating_ray, on=["layout_id", "layout_name", "sample_type", "N_tree"], how="left"
    )
    ray = ray[ray["N_tree"] > 0].copy()
    ray_total_r = corr(ray["annual_smooth_overlap_raytrace_abs_total_annual_occupied_solar"], -ray["annual_total_hvac_kwh_pct_change"])
    ray_cooling_r = corr(ray["annual_smooth_overlap_raytrace_abs_total_cooling_occupied_solar"], -ray["annual_cooling_kwh_pct_change"])
    ray_peak_r = corr(ray["annual_smooth_overlap_raytrace_abs_total_peak_cooling_top5"], -ray["peak_cooling_kw_pct_change"])
    ray_heating_r = corr(ray["annual_smooth_overlap_raytrace_abs_total_heating_occupied_solar"], ray["annual_heating_kwh_pct_change"])
    ray_heating_top30_r = corr(
        ray["heating_solar_count_raytrace_abs_total_heating_solar_south_top30"],
        ray["annual_heating_kwh_pct_change"],
    )

    set_text(
        doc.paragraphs[64],
        (
            f"典型方案用于解释植物布局的基本机制。与分层随机样本不同，{n_typical} 个典型方案不是为了覆盖全部组合空间，"
            "而是有意构造单立面树列、东西组合、南西组合、北侧树列、近远距离、分散/集中、南侧限制和角部增强等设计情景。"
            "因此，这一部分结果主要回答“什么样的布局为什么有效”，为后续动态超图解释和代理优化提供参照。"
            "北侧方案加入后，典型样本也可以检验低太阳基数立面是否会被模型误判为高收益遮阳区域。"
        ),
    )
    set_text(
        doc.paragraphs[65],
        (
            "典型方案不以“选出最优”为主要目的，而是用于观察布局响应在机制空间中的分布。按树木数量分组时，"
            f"N=4、8、12 的总 HVAC 中位降幅分别为 {f2(typical_by_n.loc[4, 'total_reduction'])}%、"
            f"{f2(typical_by_n.loc[8, 'total_reduction'])}% 和 {f2(typical_by_n.loc[12, 'total_reduction'])}%；"
            f"对应的采暖负荷中位增幅分别为 {f2(typical_by_n.loc[4, 'heating_penalty'])}%、"
            f"{f2(typical_by_n.loc[8, 'heating_penalty'])}% 和 {f2(typical_by_n.loc[12, 'heating_penalty'])}%。"
            "这说明树木数量增加会增强遮阳收益，但也同步放大冬季采暖惩罚。"
        ),
    )
    set_text(
        doc.paragraphs[66],
        (
            "距离分组进一步说明了这一权衡：near、mixed 和 far 方案的总 HVAC 中位降幅分别为 "
            f"{f2(typical_by_distance.loc['near', 'total_reduction'])}%、{f2(typical_by_distance.loc['mixed', 'total_reduction'])}% "
            f"和 {f2(typical_by_distance.loc['far', 'total_reduction'])}%；采暖负荷中位增幅分别为 "
            f"{f2(typical_by_distance.loc['near', 'heating_penalty'])}%、{f2(typical_by_distance.loc['mixed', 'heating_penalty'])}% "
            f"和 {f2(typical_by_distance.loc['far', 'heating_penalty'])}%。"
            "近距离树带通常收益更大，但冬季损失也更大。方位模式上，east-west、south-limited 和 south-west 的总 HVAC 或峰值冷负荷降幅更高，"
            f"其中 east-west 的峰值冷负荷中位降幅为 {f2(typical_orient.loc['east_west', 'peak_reduction'])}%，"
            f"south-limited 为 {f2(typical_orient.loc['south_limited', 'peak_reduction'])}%。"
            f"相比之下，north-dominant 的总 HVAC 中位降幅仅为 {f2(typical_orient.loc['north_dominant', 'total_reduction'])}%，"
            "说明北侧树位更多承担边界与角部对照作用，而不是主要节能来源。"
        ),
    )
    set_text(
        doc.paragraphs[67],
        (
            f"需要说明的是，图 3-1 的 {n_typical} 个典型方案是人为构造的机制性样本，目的在于展示不同布局策略的响应范围和物理解释，"
            "不作为严格统计推断的主要对象。因此，本文不在该图中标注组间显著性。若检验树木数量、方位模式或距离模式的组间差异，"
            f"应优先基于 {n_random} 个分层随机样本或全部 {n_all_veg} 个有树样本进行非参数检验或置换检验，并同时报告中位数差异和效应量。"
        ),
    )
    replace_picture(doc.paragraphs[68], FIG_TYPICAL, width_cm=16.0)
    set_text(
        doc.paragraphs[69],
        (
            f"图 3-1 典型方案的能耗响应分布与规律总结。a 展示全部 {n_typical} 个典型方案的冷负荷收益和采暖惩罚，并标注每个布局编号；"
            "b-d 统一以总 HVAC 降幅作为评价指标，分别比较树木数量、方位模式和距离模式的影响。"
            "c 中 S、W、E、N 分别表示 south、west、east 和 north；dom. 表示 dominant；bal. 表示 balanced；lim. 表示 limited。"
            "箱型图中的散点为单个典型方案。"
        ),
    )

    set_text(
        doc.paragraphs[71],
        (
            f"图 3-2 显示了 {n_all_veg} 个有树 EnergyPlus 样本的主要响应，另有 1 个无树基准用于计算变化率。"
            "总体上，树木数量增加会带来更明显的年冷负荷降低和峰值冷负荷降低，但也会增加冬季采暖负荷。"
            "这说明植物遮阳不是单调的全年节能问题，而是夏季收益和冬季太阳得热损失之间的权衡问题。"
            "从中位数看，N=4、8、12、16 时，总 HVAC 负荷降低分别约为 "
            f"{f2(all_by_n.loc[4, 'total_reduction'])}%、{f2(all_by_n.loc[8, 'total_reduction'])}%、"
            f"{f2(all_by_n.loc[12, 'total_reduction'])}% 和 {f2(all_by_n.loc[16, 'total_reduction'])}%。"
        ),
    )
    set_text(
        doc.paragraphs[72],
        (
            f"在 {n_random} 个分层随机样本中，全年总 HVAC 和峰值冷负荷表现最好的样本均为 {best_random_total['layout_id']} "
            f"（{best_random_total['layout_name']}），该方案包含 {int(best_random_total['N_tree'])} 棵树，"
            f"总 HVAC 变化为 {best_random_total['annual_total_hvac_kwh_pct_change']:.2f}%，"
            f"冷负荷变化为 {best_random_total['annual_cooling_kwh_pct_change']:.2f}%，"
            f"峰值冷负荷变化为 {best_random_total['peak_cooling_kw_pct_change']:.2f}%，"
            f"采暖负荷变化为 {best_random_total['annual_heating_kwh_pct_change']:+.2f}%。"
            f"若只看年冷负荷，最佳随机样本为 {best_random_cooling['layout_id']}（{best_random_cooling['layout_name']}），"
            f"冷负荷降低 {abs(best_random_cooling['annual_cooling_kwh_pct_change']):.2f}%，但采暖负荷增加 "
            f"{best_random_cooling['annual_heating_kwh_pct_change']:.2f}%。"
            "这些结果表明，最强遮阳布局通常出现在近距离和较高树木数量组合中，但其采暖惩罚也更明显。"
        ),
    )
    replace_picture(doc.paragraphs[73], FIG_ENERGY_HYPERGRAPH, width_cm=16.0)
    set_text(
        doc.paragraphs[74],
        (
            "图 3-2 EnergyPlus 样本能耗响应与动态超图权重关联。a-b 展示树木数量增加后总 HVAC 降幅和冷负荷-采暖权衡的变化；"
            "c 展示 576 个分层随机样本中不同方位模式和距离模式的总 HVAC 中位降幅；"
            "d-f 展示低成本动态超图权重与总能耗、冷负荷和冬季采暖惩罚之间的物理一致性。"
            "d-f 中的权重用于机制诊断，不等同于最终 M7 的 annual-smoothed ray-traced 权重。"
        ),
    )

    set_text(
        doc.paragraphs[76],
        (
            "动态超图权重与 EnergyPlus 输出之间呈现清晰的物理一致性。若把能耗降低表示为正值，总超图权重越大，年总 HVAC 降低越明显；"
            "冷负荷季权重越大，年冷负荷降低越明显；冬季晴天权重越大，采暖负荷增加越明显。"
            f"低成本几何潜力权重的相关性检验显示，total_weight 与年总 HVAC 变化率的相关系数为 {corr_map['total_weight']:.3f}，"
            f"cooling daytime 权重与年冷负荷变化率的相关系数为 {corr_map['weight_time_cooling_daytime']:.3f}，"
            f"winter sunny hours 权重与年采暖负荷变化率的相关系数为 {corr_map['weight_time_winter_sunny_hours']:.3f}。"
            "这些相关性说明，tree-window-zone-time 关系能够捕捉主要太阳遮挡机制，而不是仅仅记录树木数量。"
        ),
    )
    set_text(
        doc.paragraphs[77],
        (
            "同时，图 3-2d-f 也界定了低成本权重的边界：它对全年总量、冷负荷和采暖惩罚的方向判断较稳定，但对峰值冷负荷和局部立面效应的解释较弱，"
            f"例如 peak cooling hours 权重与峰值冷负荷变化率的相关系数为 {corr_map['weight_time_peak_cooling_hours']:.3f}。"
            "因此，本文最终没有把几何潜力权重作为主模型，而是进一步采用 annual-smoothed ray-traced 动态超图。"
            f"在最终 M7 特征中，annual occupied solar 权重与总 HVAC 降幅的相关系数为 {ray_total_r:.3f}，"
            f"cooling occupied solar 权重与冷负荷降幅的相关系数为 {ray_cooling_r:.3f}，"
            f"peak cooling top5 权重与峰值冷负荷降幅的相关系数为 {ray_peak_r:.3f}，"
            f"heating occupied solar 权重与采暖惩罚的相关系数为 {ray_heating_r:.3f}。"
            f"新增的 heating_solar_south_top30 时间组与采暖惩罚的相关系数为 {ray_heating_top30_r:.3f}。"
            "这表明最终 M7 的改进来自更接近物理过程的射线遮挡、时间组聚合和冬季南向太阳敏感时段，而不是简单增加特征数量。"
        ),
    )

    doc.save(OUT_DOC)

    check = Document(OUT_DOC)
    joined = "\n".join(p.text for p in check.paragraphs)
    table_text = "\n".join(cell.text for table in check.tables for row in table.rows for cell in row.cells)
    if "M8" in joined + table_text or "M9" in joined + table_text:
        raise RuntimeError("Unexpected M8/M9 token found in updated manuscript.")
    print(OUT_DOC)


if __name__ == "__main__":
    main()
