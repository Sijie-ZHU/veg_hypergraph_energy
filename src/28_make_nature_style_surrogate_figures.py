"""Create Nature-style surrogate-model figures.

The figures are designed as compact quantitative-grid panels with restrained
colors, editable SVG text, small lowercase panel labels, and minimal gridlines.

Outputs:
- outputs/figures/nature_surrogate_model_comparison_rmse.(svg/pdf/png/tiff)
- outputs/figures/nature_surrogate_prediction_scatter.(svg/pdf/png/tiff)
- outputs/figures/nature_surrogate_optimization_diagnostics.(svg/pdf/png/tiff)
- outputs/reports/nature_surrogate_figure_notes.md
"""

from __future__ import annotations

from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
METRICS_CSV = PROJECT_ROOT / "outputs" / "tables" / "surrogate_lgbm_metrics.csv"
PREDICTIONS_CSV = PROJECT_ROOT / "outputs" / "tables" / "surrogate_lgbm_predictions.csv"
OPTIMIZATION_CSV = PROJECT_ROOT / "outputs" / "tables" / "surrogate_model_comparison_optimization_table.csv"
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
]

MODEL_IDS = {
    "conventional_counts": "M0",
    "layout_geometry": "M1",
    "position_vector": "M2",
    "static_hypergraph_summary": "M3",
    "dynamic_hypergraph_summary": "M4",
    "conventional_plus_static_hypergraph": "M5",
    "conventional_plus_dynamic_hypergraph": "M6",
    "geometry_plus_dynamic_hypergraph": "M7",
}

MODEL_NAMES = {
    "conventional_counts": "Conventional layout descriptors",
    "layout_geometry": "Geometry-enhanced layout descriptors",
    "position_vector": "Fixed candidate-position encoding",
    "static_hypergraph_summary": "Static hypergraph descriptors",
    "dynamic_hypergraph_summary": "Dynamic hypergraph descriptors",
    "conventional_plus_static_hypergraph": "Conventional descriptors + static hypergraph",
    "conventional_plus_dynamic_hypergraph": "Conventional descriptors + dynamic hypergraph",
    "geometry_plus_dynamic_hypergraph": "Geometric-potential dynamic hypergraph",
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
    "neutral_light": "#D8D8D8",
    "neutral_mid": "#8F8F8F",
    "neutral_dark": "#4D4D4D",
    "blue": "#5B7FCA",
    "teal": "#42949E",
    "green": "#5BA58B",
    "gold": "#D8A64E",
    "red": "#B64342",
}

MODEL_COLORS = {
    "conventional_counts": COLORS["neutral_mid"],
    "layout_geometry": COLORS["blue"],
    "position_vector": COLORS["gold"],
    "static_hypergraph_summary": "#7F8A93",
    "dynamic_hypergraph_summary": COLORS["green"],
    "conventional_plus_static_hypergraph": "#9A7BB4",
    "conventional_plus_dynamic_hypergraph": "#2F7F73",
    "geometry_plus_dynamic_hypergraph": COLORS["red"],
}


def apply_nature_style() -> None:
    mpl.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "DejaVu Sans", "Liberation Sans"],
            "svg.fonttype": "none",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "font.size": 7.0,
            "axes.spines.right": False,
            "axes.spines.top": False,
            "axes.linewidth": 0.65,
            "axes.labelsize": 7.0,
            "axes.titlesize": 7.4,
            "xtick.labelsize": 6.4,
            "ytick.labelsize": 6.4,
            "xtick.major.width": 0.55,
            "ytick.major.width": 0.55,
            "xtick.major.size": 2.4,
            "ytick.major.size": 2.4,
            "legend.frameon": False,
            "legend.fontsize": 6.2,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "savefig.facecolor": "white",
        }
    )


def add_panel_label(
    ax: plt.Axes,
    label: str,
    x: float = -0.13,
    y: float = 1.06,
    show: bool = True,
) -> None:
    if not show:
        return
    ax.text(
        x,
        y,
        label,
        transform=ax.transAxes,
        ha="left",
        va="bottom",
        fontsize=8.0,
        fontweight="bold",
        color="black",
    )


def save_figure(fig: plt.Figure, stem: str, width_mm: float = 183, height_mm: float = 120) -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    path = FIG_DIR / stem
    fig.set_size_inches(width_mm / 25.4, height_mm / 25.4)
    fig.savefig(path.with_suffix(".svg"), bbox_inches="tight")
    fig.savefig(path.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(path.with_suffix(".png"), dpi=600, bbox_inches="tight")
    fig.savefig(path.with_suffix(".tiff"), dpi=600, bbox_inches="tight")


def ordered_metric_subset(metrics: pd.DataFrame, target: str) -> pd.DataFrame:
    subset = metrics[(metrics["split"] == "test") & (metrics["target"] == target)].copy()
    subset["order"] = subset["feature_set"].map({name: i for i, name in enumerate(MODEL_ORDER)})
    return subset.sort_values("order")


def make_rmse_figure(
    metrics: pd.DataFrame,
    stem: str = "nature_surrogate_model_comparison_rmse",
    show_panel_labels: bool = True,
) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(183 / 25.4, 118 / 25.4), sharey=True)
    panel_labels = ["a", "b", "c", "d"]
    y = np.arange(len(MODEL_ORDER))
    for ax, target, panel in zip(axes.ravel(), TARGET_ORDER, panel_labels):
        data = ordered_metric_subset(metrics, target)
        values = data["RMSE"].to_numpy()
        ax.hlines(y, 0, values, color="#D4D4D4", linewidth=0.75, zorder=1)
        ax.scatter(
            values,
            y,
            s=28,
            color=[MODEL_COLORS[name] for name in data["feature_set"]],
            edgecolor="white",
            linewidth=0.45,
            zorder=2,
        )
        for yi, value in zip(y, values):
            ax.text(value + values.max() * 0.035, yi, f"{value:.3f}", va="center", fontsize=5.9, color=COLORS["neutral_dark"])
        ax.set_yticks(y)
        ax.set_yticklabels([MODEL_IDS[name] for name in MODEL_ORDER])
        ax.invert_yaxis()
        ax.set_xlabel("RMSE (percentage points)")
        ax.set_title(TARGET_LABELS[target], pad=3)
        ax.set_xlim(0, values.max() * 1.22)
        ax.axvline(0, color="black", linewidth=0.65)
        add_panel_label(ax, panel, show=show_panel_labels)
    axes[0, 0].set_ylabel("Model")
    axes[1, 0].set_ylabel("Model")

    legend_handles = [
        plt.Line2D([0], [0], marker="o", linestyle="", markersize=4.2, markerfacecolor=MODEL_COLORS[name], markeredgecolor="white", label=f"{MODEL_IDS[name]} {MODEL_NAMES[name]}")
        for name in MODEL_ORDER
    ]
    fig.legend(
        handles=legend_handles,
        loc="lower center",
        ncol=2,
        bbox_to_anchor=(0.5, -0.03),
        handletextpad=0.55,
        columnspacing=1.0,
    )
    fig.subplots_adjust(left=0.08, right=0.98, top=0.96, bottom=0.23, wspace=0.28, hspace=0.42)
    save_figure(fig, stem, width_mm=183, height_mm=125)
    plt.close(fig)


def make_scatter_figure(
    predictions: pd.DataFrame,
    stem: str = "nature_surrogate_prediction_scatter",
    show_panel_labels: bool = True,
) -> None:
    feature_sets = ["conventional_counts", "dynamic_hypergraph_summary", "geometry_plus_dynamic_hypergraph"]
    labels = ["a", "b", "c"]
    target = "annual_total_hvac_kwh_pct_change"
    subset = predictions[
        (predictions["split"] == "test")
        & (predictions["target"] == target)
        & (predictions["feature_set"].isin(feature_sets))
    ].copy()
    lo = min(subset["y_true"].min(), subset["y_pred"].min()) - 0.12
    hi = max(subset["y_true"].max(), subset["y_pred"].max()) + 0.12

    fig, axes = plt.subplots(1, 3, figsize=(183 / 25.4, 58 / 25.4), sharex=True, sharey=True)
    for ax, feature_set, panel in zip(axes, feature_sets, labels):
        data = subset[subset["feature_set"] == feature_set]
        color = MODEL_COLORS[feature_set]
        ax.scatter(
            data["y_true"],
            data["y_pred"],
            s=14,
            color=color,
            alpha=0.78,
            edgecolor="white",
            linewidth=0.35,
        )
        ax.plot([lo, hi], [lo, hi], color=COLORS["neutral_dark"], linewidth=0.65, linestyle=(0, (3, 2)))
        residual = data["y_pred"] - data["y_true"]
        rmse = float((residual**2).mean() ** 0.5)
        ss_res = float((residual**2).sum())
        ss_tot = float(((data["y_true"] - data["y_true"].mean()) ** 2).sum())
        r2 = 1.0 - ss_res / ss_tot if ss_tot else np.nan
        ax.text(
            0.04,
            0.96,
            f"{MODEL_IDS[feature_set]}  RMSE={rmse:.3f}\nR²={r2:.3f}",
            transform=ax.transAxes,
            ha="left",
            va="top",
            fontsize=6.2,
        )
        ax.set_title(MODEL_NAMES[feature_set], pad=4)
        ax.set_xlim(lo, hi)
        ax.set_ylim(lo, hi)
        ax.set_xlabel("EnergyPlus true (%)")
        add_panel_label(ax, panel, x=-0.12, y=1.04, show=show_panel_labels)
    axes[0].set_ylabel("Predicted (%)")
    fig.subplots_adjust(left=0.07, right=0.99, top=0.86, bottom=0.2, wspace=0.24)
    save_figure(fig, stem, width_mm=183, height_mm=61)
    plt.close(fig)


def make_optimization_figure(
    optimization: pd.DataFrame,
    stem: str = "nature_surrogate_optimization_diagnostics",
    show_panel_labels: bool = True,
) -> None:
    data = optimization.set_index("feature_set").reindex(MODEL_ORDER)
    x = np.arange(len(MODEL_ORDER))
    fig, axes = plt.subplots(1, 2, figsize=(183 / 25.4, 68 / 25.4))

    axes[0].plot(
        x,
        data["Total HVAC_top10"],
        marker="o",
        markersize=4.0,
        linewidth=1.1,
        color=COLORS["blue"],
        label="Total HVAC",
    )
    axes[0].plot(
        x,
        data["Peak cooling_top10"],
        marker="s",
        markersize=3.7,
        linewidth=1.1,
        color=COLORS["gold"],
        label="Peak cooling",
    )
    axes[0].set_ylabel("Top-10 overlap")
    axes[0].set_ylim(0.45, 1.04)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels([MODEL_IDS[name] for name in MODEL_ORDER])
    axes[0].legend(loc="lower left")
    axes[0].set_title("Ranking consistency", pad=4)
    add_panel_label(axes[0], "a", x=-0.1, y=1.04, show=show_panel_labels)

    axes[1].hlines(x, 0, data["pareto_f1"], color="#D4D4D4", linewidth=0.8, zorder=1)
    axes[1].scatter(
        data["pareto_f1"],
        x,
        s=28,
        color=[MODEL_COLORS[name] for name in MODEL_ORDER],
        edgecolor="white",
        linewidth=0.45,
        zorder=2,
    )
    for xi, yi in zip(data["pareto_f1"], x):
        axes[1].text(xi + 0.018, yi, f"{xi:.2f}", va="center", fontsize=5.9, color=COLORS["neutral_dark"])
    axes[1].set_yticks(x)
    axes[1].set_yticklabels([MODEL_IDS[name] for name in MODEL_ORDER])
    axes[1].invert_yaxis()
    axes[1].set_xlim(0.35, 0.92)
    axes[1].set_xlabel("Pareto F1")
    axes[1].set_title("Pareto-set consistency", pad=4)
    add_panel_label(axes[1], "b", x=-0.1, y=1.04, show=show_panel_labels)

    for ax in axes:
        ax.set_xlabel(ax.get_xlabel() if ax.get_xlabel() else "Model")
    axes[0].set_xlabel("Model")
    fig.subplots_adjust(left=0.07, right=0.98, top=0.86, bottom=0.18, wspace=0.34)
    save_figure(fig, "nature_surrogate_optimization_diagnostics", width_mm=183, height_mm=72)
    plt.close(fig)


def write_notes() -> None:
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    lines = [
        "# Nature-Style Surrogate Figure Notes",
        "",
        "## Figure Contract",
        "",
        "- Core conclusion: dynamic hypergraph-informed representations improve prediction accuracy over conventional layout descriptors, while remaining suitable for optimization-oriented screening.",
        "- Archetype: quantitative grid.",
        "- Backend: Python/matplotlib only.",
        "- Exports: SVG with editable text, PDF, 600 dpi PNG, and 600 dpi TIFF.",
        "",
        "## Generated Figures",
        "",
        "- `outputs/figures/nature_surrogate_model_comparison_rmse.svg`",
        "- `outputs/figures/nature_surrogate_prediction_scatter.svg`",
        "- `outputs/figures/nature_surrogate_optimization_diagnostics.svg`",
        "",
        "## Model Labels",
        "",
    ]
    for name in MODEL_ORDER:
        lines.append(f"- {MODEL_IDS[name]}: {MODEL_NAMES[name]}")
    (REPORT_DIR / "nature_surrogate_figure_notes.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    apply_nature_style()
    metrics = pd.read_csv(METRICS_CSV)
    predictions = pd.read_csv(PREDICTIONS_CSV)
    optimization = pd.read_csv(OPTIMIZATION_CSV)
    make_rmse_figure(metrics)
    make_scatter_figure(predictions)
    make_optimization_figure(optimization)
    write_notes()
    print(f"Wrote Nature-style figures to {FIG_DIR}")


if __name__ == "__main__":
    main()
