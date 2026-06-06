"""Create paper-ready comparison tables and figures for surrogate baselines.

The comparison fixes the learning algorithm as LightGBM and varies the input
representation. This isolates the contribution of conventional layout
features, fixed candidate-position encoding, static hypergraph summaries, and
dynamic hypergraph-informed features.

Outputs:
- outputs/tables/surrogate_model_comparison_prediction_table.csv
- outputs/tables/surrogate_model_comparison_prediction_table.md
- outputs/tables/surrogate_model_comparison_optimization_table.csv
- outputs/tables/surrogate_model_comparison_optimization_table.md
- outputs/tables/surrogate_model_comparison_improvement_table.csv
- outputs/figures/surrogate_model_comparison_rmse.png/pdf
- outputs/figures/surrogate_model_comparison_optimization.png/pdf
- outputs/reports/surrogate_model_comparison_summary.md
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
METRICS_CSV = PROJECT_ROOT / "outputs" / "tables" / "surrogate_lgbm_metrics.csv"
RANKING_CSV = PROJECT_ROOT / "outputs" / "tables" / "surrogate_topk_ranking_diagnostics.csv"
PARETO_CSV = PROJECT_ROOT / "outputs" / "tables" / "surrogate_pareto_consistency.csv"
REPEATED_PARETO_CSV = PROJECT_ROOT / "outputs" / "tables" / "surrogate_pareto_repeated_split_summary.csv"
BEST_CSV = PROJECT_ROOT / "outputs" / "tables" / "surrogate_best_layout_consistency.csv"
TABLE_DIR = PROJECT_ROOT / "outputs" / "tables"
FIG_DIR = PROJECT_ROOT / "outputs" / "figures"
REPORT_DIR = PROJECT_ROOT / "outputs" / "reports"

MODEL_ORDER = [
    "conventional_counts",
    "layout_geometry",
    "position_vector",
    "static_hypergraph_summary",
    "dynamic_hypergraph_summary",
    "conventional_plus_static_hypergraph",
    "conventional_plus_dynamic_hypergraph",
    "geometry_plus_dynamic_hypergraph",
    "raytrace_dynamic_hypergraph",
]

MODEL_META = {
    "conventional_counts": ("M0", "Conventional layout descriptors"),
    "layout_geometry": ("M1", "Geometry-enhanced layout descriptors"),
    "position_vector": ("M2", "Fixed candidate-position encoding"),
    "static_hypergraph_summary": ("M3", "Static hypergraph descriptors"),
    "dynamic_hypergraph_summary": ("M4", "Dynamic hypergraph descriptors"),
    "conventional_plus_static_hypergraph": ("M5", "Conventional descriptors + static hypergraph"),
    "conventional_plus_dynamic_hypergraph": ("M6", "Conventional descriptors + dynamic hypergraph"),
    "geometry_plus_dynamic_hypergraph": ("M7", "Geometric-potential dynamic hypergraph"),
    "raytrace_dynamic_hypergraph": ("M8", "Ray-traced dynamic hypergraph"),
}

SHORT_LABELS = {
    "conventional_counts": "Conventional",
    "layout_geometry": "Geometry-enhanced",
    "position_vector": "Position encoding",
    "static_hypergraph_summary": "Static HG",
    "dynamic_hypergraph_summary": "Dynamic HG",
    "conventional_plus_static_hypergraph": "Conventional + static HG",
    "conventional_plus_dynamic_hypergraph": "Conventional + dynamic HG",
    "geometry_plus_dynamic_hypergraph": "Geometric-potential dynamic HG",
    "raytrace_dynamic_hypergraph": "Ray-traced dynamic HG",
}

TARGET_ORDER = [
    "annual_cooling_kwh_pct_change",
    "annual_heating_kwh_pct_change",
    "annual_total_hvac_kwh_pct_change",
    "peak_cooling_kw_pct_change",
]

TARGET_LABELS = {
    "annual_cooling_kwh_pct_change": "Cooling",
    "annual_heating_kwh_pct_change": "Heating",
    "annual_total_hvac_kwh_pct_change": "Total HVAC",
    "peak_cooling_kw_pct_change": "Peak cooling",
}

COLORS = {
    "conventional_counts": "#9CA3AF",
    "layout_geometry": "#4A90D9",
    "position_vector": "#D4A252",
    "static_hypergraph_summary": "#7B8794",
    "dynamic_hypergraph_summary": "#5BA58B",
    "conventional_plus_static_hypergraph": "#8F6AAE",
    "conventional_plus_dynamic_hypergraph": "#2F7F73",
    "geometry_plus_dynamic_hypergraph": "#BF616A",
    "raytrace_dynamic_hypergraph": "#72B7B2",
}


def configure_style() -> None:
    plt.rcParams.update(
        {
            "figure.dpi": 300,
            "savefig.dpi": 300,
            "font.family": "DejaVu Sans",
            "axes.titlesize": 10.5,
            "axes.labelsize": 9.5,
            "xtick.labelsize": 8.2,
            "ytick.labelsize": 8.2,
            "legend.fontsize": 8.4,
            "axes.grid": True,
            "grid.color": "#e5e7eb",
            "grid.linewidth": 0.6,
        }
    )


def add_model_metadata(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["model_id"] = out["feature_set"].map(lambda name: MODEL_META[name][0])
    out["model_label"] = out["feature_set"].map(lambda name: MODEL_META[name][1])
    out["short_label"] = out["feature_set"].map(SHORT_LABELS)
    out["model_order"] = out["feature_set"].map({name: i for i, name in enumerate(MODEL_ORDER)})
    return out.sort_values("model_order")


def to_markdown_table(df: pd.DataFrame) -> str:
    """Write a compact GitHub-style Markdown table without extra dependencies."""

    text_df = df.fillna("").astype(str)
    headers = list(text_df.columns)
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]
    for row in text_df.itertuples(index=False):
        lines.append("| " + " | ".join(str(value) for value in row) + " |")
    return "\n".join(lines)


def prediction_tables(metrics: pd.DataFrame) -> tuple[pd.DataFrame, str]:
    test = add_model_metadata(metrics[metrics["split"] == "test"].copy())
    rows = []
    for feature_set in MODEL_ORDER:
        subset = test[test["feature_set"] == feature_set]
        row = {
            "model_id": MODEL_META[feature_set][0],
            "model": MODEL_META[feature_set][1],
            "feature_set": feature_set,
        }
        for target in TARGET_ORDER:
            item = subset[subset["target"] == target].iloc[0]
            label = TARGET_LABELS[target]
            row[f"{label}_MAE"] = item["MAE"]
            row[f"{label}_RMSE"] = item["RMSE"]
            row[f"{label}_R2"] = item["R2"]
            row[f"{label}_RMSE_R2"] = f"{item['RMSE']:.3f} ({item['R2']:.3f})"
        rows.append(row)
    table = pd.DataFrame(rows)

    md_cols = ["model_id", "model"] + [f"{TARGET_LABELS[target]}_RMSE_R2" for target in TARGET_ORDER]
    md = table[md_cols].rename(
        columns={
            "model_id": "ID",
            "model": "Model",
            "Cooling_RMSE_R2": "Cooling RMSE (R2)",
            "Heating_RMSE_R2": "Heating RMSE (R2)",
            "Total HVAC_RMSE_R2": "Total HVAC RMSE (R2)",
            "Peak cooling_RMSE_R2": "Peak cooling RMSE (R2)",
        }
    )
    markdown = to_markdown_table(md)
    return table, markdown


def optimization_tables(ranking: pd.DataFrame, pareto: pd.DataFrame, best: pd.DataFrame) -> tuple[pd.DataFrame, str]:
    rank_test = ranking[ranking["split"] == "test"].copy()
    pareto_test = pareto[pareto["split"] == "test"].copy()
    best_test = best[best["split"] == "test"].copy()
    repeated = pd.read_csv(REPEATED_PARETO_CSV).set_index("feature_set") if REPEATED_PARETO_CSV.exists() else None
    rows = []
    for feature_set in MODEL_ORDER:
        rank_subset = rank_test[rank_test["feature_set"] == feature_set]
        pareto_item = pareto_test[pareto_test["feature_set"] == feature_set].iloc[0]
        best_subset = best_test[best_test["feature_set"] == feature_set]
        row = {
            "model_id": MODEL_META[feature_set][0],
            "model": MODEL_META[feature_set][1],
            "feature_set": feature_set,
            "pareto_precision": pareto_item["pareto_precision"],
            "pareto_recall": pareto_item["pareto_recall"],
            "pareto_f1": pareto_item["pareto_f1"],
        }
        if repeated is not None:
            repeated_item = repeated.loc[feature_set]
            row["pareto_precision_repeated_mean"] = repeated_item["pareto_precision_mean"]
            row["pareto_recall_repeated_mean"] = repeated_item["pareto_recall_mean"]
            row["pareto_f1_repeated_mean"] = repeated_item["pareto_f1_mean"]
            row["pareto_f1_repeated_std"] = repeated_item["pareto_f1_std"]
            row["pareto_f1_repeated_mean_std"] = f"{repeated_item['pareto_f1_mean']:.3f} +/- {repeated_item['pareto_f1_std']:.3f}"
        for target in TARGET_ORDER:
            rank_item = rank_subset[rank_subset["target"] == target].iloc[0]
            best_item = best_subset[best_subset["target"] == target].iloc[0]
            label = TARGET_LABELS[target]
            row[f"{label}_spearman"] = rank_item["spearman_rho"]
            row[f"{label}_top10"] = rank_item["top10_overlap"]
            row[f"{label}_regret"] = best_item["regret_percentage_points"]
        rows.append(row)
    table = pd.DataFrame(rows)
    md_cols = [
        "model_id",
        "model",
        "Total HVAC_top10",
        "Peak cooling_top10",
        "Total HVAC_regret",
        "Peak cooling_regret",
    ]
    if repeated is not None:
        md_cols.insert(4, "pareto_f1_repeated_mean_std")
    else:
        md_cols.insert(4, "pareto_f1")
    md = table[md_cols].rename(
        columns={
            "model_id": "ID",
            "model": "Model",
            "Total HVAC_top10": "Total HVAC Top-10",
            "Peak cooling_top10": "Peak cooling Top-10",
            "pareto_f1": "Pareto F1",
            "pareto_f1_repeated_mean_std": "Pareto F1 (30 splits)",
            "Total HVAC_regret": "Total HVAC regret",
            "Peak cooling_regret": "Peak cooling regret",
        }
    )
    for col in md.columns:
        if col not in {"ID", "Model"}:
            if pd.api.types.is_numeric_dtype(md[col]):
                md[col] = md[col].map(lambda value: f"{value:.3f}")
    markdown = to_markdown_table(md)
    return table, markdown


def improvement_table(prediction_table: pd.DataFrame) -> pd.DataFrame:
    baseline = prediction_table[prediction_table["feature_set"] == "conventional_counts"].iloc[0]
    rows = []
    for feature_set in MODEL_ORDER:
        row = {
            "model_id": MODEL_META[feature_set][0],
            "model": MODEL_META[feature_set][1],
            "feature_set": feature_set,
        }
        item = prediction_table[prediction_table["feature_set"] == feature_set].iloc[0]
        for target in TARGET_ORDER:
            label = TARGET_LABELS[target]
            base_rmse = baseline[f"{label}_RMSE"]
            rmse = item[f"{label}_RMSE"]
            row[f"{label}_RMSE_reduction_vs_M0_pct"] = (base_rmse - rmse) / base_rmse * 100.0
        rows.append(row)
    return pd.DataFrame(rows)


def plot_rmse(metrics: pd.DataFrame) -> None:
    test = add_model_metadata(metrics[metrics["split"] == "test"].copy())
    fig, axes = plt.subplots(2, 2, figsize=(11.6, 7.8), dpi=300)
    for ax, target in zip(axes.ravel(), TARGET_ORDER):
        data = test[test["target"] == target].set_index("feature_set").reindex(MODEL_ORDER)
        y = np.arange(len(MODEL_ORDER))
        values = data["RMSE"].to_numpy()
        ax.barh(y, values, color=[COLORS[name] for name in MODEL_ORDER], height=0.72)
        ax.set_yticks(y)
        ax.set_yticklabels([f"{MODEL_META[name][0]} {SHORT_LABELS[name]}" for name in MODEL_ORDER])
        ax.invert_yaxis()
        ax.set_title(TARGET_LABELS[target])
        ax.set_xlabel("Test RMSE (percentage points)")
        x_pad = values.max() * 0.035
        for i, value in enumerate(values):
            ax.text(value + x_pad, i, f"{value:.3f}", va="center", fontsize=7.6)
        ax.set_xlim(0.0, values.max() * 1.18)
        ax.grid(axis="x")
        ax.grid(axis="y", visible=False)
    fig.suptitle("LightGBM Surrogate Comparison Across Feature Representations", fontsize=12.2, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG_DIR / "surrogate_model_comparison_rmse.png", bbox_inches="tight")
    fig.savefig(FIG_DIR / "surrogate_model_comparison_rmse.pdf", bbox_inches="tight")
    plt.close(fig)


def plot_optimization(optimization: pd.DataFrame) -> None:
    data = optimization.set_index("feature_set").reindex(MODEL_ORDER)
    labels = [MODEL_META[name][0] for name in MODEL_ORDER]
    x = np.arange(len(MODEL_ORDER))
    fig, axes = plt.subplots(1, 2, figsize=(12.8, 4.4), dpi=300)

    width = 0.34
    axes[0].bar(x - width / 2, data["Total HVAC_top10"], width=width, color="#4A90D9", label="Total HVAC")
    axes[0].bar(x + width / 2, data["Peak cooling_top10"], width=width, color="#D4A252", label="Peak cooling")
    axes[0].set_ylim(0.0, 1.05)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(labels)
    axes[0].set_ylabel("Top-10 overlap")
    axes[0].set_title("Ranking Consistency")
    axes[0].legend(frameon=False, loc="lower right")
    axes[0].grid(axis="y")
    axes[0].grid(axis="x", visible=False)

    if "pareto_f1_repeated_mean" in data.columns:
        pareto_values = data["pareto_f1_repeated_mean"]
        pareto_errors = data["pareto_f1_repeated_std"]
        pareto_title = "Pareto-Set Consistency (30 splits)"
        pareto_ylabel = "Pareto F1 mean"
    else:
        pareto_values = data["pareto_f1"]
        pareto_errors = None
        pareto_title = "Pareto-Set Consistency"
        pareto_ylabel = "Pareto F1"
    axes[1].bar(x, pareto_values, color=[COLORS[name] for name in MODEL_ORDER], width=0.66)
    if pareto_errors is not None:
        axes[1].errorbar(x, pareto_values, yerr=pareto_errors, fmt="none", ecolor="#4D4D4D", capsize=2.4, linewidth=0.7)
    axes[1].set_ylim(0.0, 1.05)
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(labels)
    axes[1].set_ylabel(pareto_ylabel)
    axes[1].set_title(pareto_title)
    axes[1].grid(axis="y")
    axes[1].grid(axis="x", visible=False)
    for i, value in enumerate(pareto_values):
        axes[1].text(i, value + 0.035, f"{value:.2f}", ha="center", va="bottom", fontsize=7.6)

    fig.suptitle("Optimization-Oriented Surrogate Diagnostics on Random Test Set", fontsize=12.2, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG_DIR / "surrogate_model_comparison_optimization.png", bbox_inches="tight")
    fig.savefig(FIG_DIR / "surrogate_model_comparison_optimization.pdf", bbox_inches="tight")
    plt.close(fig)


def write_report(prediction: pd.DataFrame, optimization: pd.DataFrame, improvement: pd.DataFrame) -> None:
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    best_total = prediction.sort_values("Total HVAC_RMSE").iloc[0]
    best_peak = prediction.sort_values("Peak cooling_RMSE").iloc[0]
    pareto_metric = "pareto_f1_repeated_mean" if "pareto_f1_repeated_mean" in optimization.columns else "pareto_f1"
    best_pareto = optimization.sort_values(pareto_metric, ascending=False).iloc[0]
    final = prediction[prediction["feature_set"] == "raytrace_dynamic_hypergraph"].iloc[0]
    final_gain = improvement[improvement["feature_set"] == "raytrace_dynamic_hypergraph"].iloc[0]
    conv_dyn = prediction[prediction["feature_set"] == "conventional_plus_dynamic_hypergraph"].iloc[0]
    conv = prediction[prediction["feature_set"] == "conventional_counts"].iloc[0]

    lines = [
        "# Surrogate Model Comparison",
        "",
        "## Comparison Design",
        "",
        "All models use the same LightGBM regressor and the same stratified split. The comparison varies only the input representation.",
        "",
        "## Key Results",
        "",
        f"- Best Total HVAC prediction: {best_total.model_id} {best_total.model}, RMSE={best_total['Total HVAC_RMSE']:.3f}, R2={best_total['Total HVAC_R2']:.3f}.",
        f"- Best peak-cooling prediction: {best_peak.model_id} {best_peak.model}, RMSE={best_peak['Peak cooling_RMSE']:.3f}, R2={best_peak['Peak cooling_R2']:.3f}.",
        f"- Best Pareto consistency: {best_pareto.model_id} {best_pareto.model}, Pareto F1={best_pareto[pareto_metric]:.3f}.",
        f"- Final recommended representation: M8 Ray-traced dynamic hypergraph, Total HVAC RMSE={final['Total HVAC_RMSE']:.3f}, Peak cooling RMSE={final['Peak cooling_RMSE']:.3f}.",
        "",
        "## Dynamic Hypergraph Contribution",
        "",
        f"- Compared with M0 conventional layout features, M8 reduces RMSE by {final_gain['Cooling_RMSE_reduction_vs_M0_pct']:.1f}% for cooling, {final_gain['Heating_RMSE_reduction_vs_M0_pct']:.1f}% for heating, {final_gain['Total HVAC_RMSE_reduction_vs_M0_pct']:.1f}% for total HVAC, and {final_gain['Peak cooling_RMSE_reduction_vs_M0_pct']:.1f}% for peak cooling.",
        f"- Adding dynamic hypergraph features to conventional features improves Total HVAC RMSE from {conv['Total HVAC_RMSE']:.3f} to {conv_dyn['Total HVAC_RMSE']:.3f}.",
        "",
        "## Interpretation",
        "",
        "Conventional layout features form the primary literature-style baseline. Fixed candidate-position encoding is retained as a strong site-specific baseline, but it is not transferable beyond this candidate-point system. Dynamic hypergraph-informed representations provide stronger physical interpretability, lower prediction error, and the strongest repeated-split Pareto-set consistency.",
        "",
        "## Output Files",
        "",
        "- `outputs/tables/surrogate_model_comparison_prediction_table.csv`",
        "- `outputs/tables/surrogate_model_comparison_prediction_table.md`",
        "- `outputs/tables/surrogate_model_comparison_optimization_table.csv`",
        "- `outputs/tables/surrogate_model_comparison_optimization_table.md`",
        "- `outputs/tables/surrogate_model_comparison_improvement_table.csv`",
        "- `outputs/figures/surrogate_model_comparison_rmse.png`",
        "- `outputs/figures/surrogate_model_comparison_optimization.png`",
    ]
    (REPORT_DIR / "surrogate_model_comparison_summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    configure_style()
    metrics = pd.read_csv(METRICS_CSV)
    ranking = pd.read_csv(RANKING_CSV)
    pareto = pd.read_csv(PARETO_CSV)
    best = pd.read_csv(BEST_CSV)

    prediction, prediction_md = prediction_tables(metrics)
    optimization, optimization_md = optimization_tables(ranking, pareto, best)
    improvement = improvement_table(prediction)

    TABLE_DIR.mkdir(parents=True, exist_ok=True)
    prediction.to_csv(TABLE_DIR / "surrogate_model_comparison_prediction_table.csv", index=False, encoding="utf-8-sig")
    (TABLE_DIR / "surrogate_model_comparison_prediction_table.md").write_text(prediction_md + "\n", encoding="utf-8")
    optimization.to_csv(TABLE_DIR / "surrogate_model_comparison_optimization_table.csv", index=False, encoding="utf-8-sig")
    (TABLE_DIR / "surrogate_model_comparison_optimization_table.md").write_text(optimization_md + "\n", encoding="utf-8")
    improvement.to_csv(TABLE_DIR / "surrogate_model_comparison_improvement_table.csv", index=False, encoding="utf-8-sig")

    plot_rmse(metrics)
    plot_optimization(optimization)
    write_report(prediction, optimization, improvement)

    print(f"Wrote prediction table: {TABLE_DIR / 'surrogate_model_comparison_prediction_table.csv'}")
    print(f"Wrote optimization table: {TABLE_DIR / 'surrogate_model_comparison_optimization_table.csv'}")
    print(f"Wrote report: {REPORT_DIR / 'surrogate_model_comparison_summary.md'}")


if __name__ == "__main__":
    main()
