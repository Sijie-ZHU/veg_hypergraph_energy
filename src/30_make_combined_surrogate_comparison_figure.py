"""Create a compact 2-column x 3-row Nature-style surrogate comparison plate.

This version draws the combined figure directly from source tables rather than
placing existing PNGs. It avoids duplicated inner panel labels and keeps text
large enough for a manuscript figure.

Panels:
a) RMSE comparison across targets and feature representations.
b) Total-HVAC prediction scatter for representative models.
c) Top-10 ranking consistency.
d) Pareto-set consistency.
e) Total-HVAC learning curve.
f) Peak-cooling learning curve.

Outputs:
- outputs/figures/nature_surrogate_combined_comparison.(png/pdf/svg/tiff)
- outputs/reports/nature_surrogate_combined_figure_notes.md
"""

from __future__ import annotations

from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
TABLE_DIR = PROJECT_ROOT / "outputs" / "tables"
FIG_DIR = PROJECT_ROOT / "outputs" / "figures"
REPORT_DIR = PROJECT_ROOT / "outputs" / "reports"

METRICS_CSV = TABLE_DIR / "surrogate_lgbm_metrics.csv"
PREDICTIONS_CSV = TABLE_DIR / "surrogate_lgbm_predictions.csv"
OPTIMIZATION_CSV = TABLE_DIR / "surrogate_model_comparison_optimization_table.csv"
LEARNING_CSV = TABLE_DIR / "surrogate_learning_curve_summary.csv"
REPEATED_PARETO_CSV = TABLE_DIR / "surrogate_pareto_repeated_split_summary.csv"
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

LEARNING_MODEL_ORDER = [
    "conventional_counts",
    "position_vector",
    "dynamic_hypergraph_summary",
    "geometry_plus_dynamic_hypergraph",
    "raytrace_dynamic_hypergraph",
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
    "raytrace_dynamic_hypergraph": "M8",
}

MODEL_NAMES = {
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
    "neutral_light": "#D8D8D8",
    "neutral_mid": "#8F8F8F",
    "neutral_dark": "#4D4D4D",
    "blue": "#5B7FCA",
    "green": "#5BA58B",
    "gold": "#D8A64E",
    "red": "#B64342",
    "teal": "#2F7F73",
    "violet": "#9A7BB4",
}

MODEL_COLORS = {
    "conventional_counts": COLORS["neutral_mid"],
    "layout_geometry": COLORS["blue"],
    "position_vector": COLORS["gold"],
    "static_hypergraph_summary": "#7F8A93",
    "dynamic_hypergraph_summary": COLORS["green"],
    "conventional_plus_static_hypergraph": COLORS["violet"],
    "conventional_plus_dynamic_hypergraph": COLORS["teal"],
    "geometry_plus_dynamic_hypergraph": COLORS["red"],
    "raytrace_dynamic_hypergraph": "#72B7B2",
}


def read_combined_tables() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    metrics = pd.read_csv(METRICS_CSV)
    predictions = pd.read_csv(PREDICTIONS_CSV)
    optimization = pd.read_csv(OPTIMIZATION_CSV)
    learning = pd.read_csv(LEARNING_CSV)
    return metrics, predictions, optimization, learning


def read_repeated_pareto() -> pd.DataFrame | None:
    if REPEATED_PARETO_CSV.exists():
        return pd.read_csv(REPEATED_PARETO_CSV)
    return None


def apply_style() -> None:
    mpl.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "DejaVu Sans", "Liberation Sans"],
            "svg.fonttype": "none",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "font.size": 10.6,
            "axes.spines.right": False,
            "axes.spines.top": False,
            "axes.linewidth": 0.8,
            "axes.labelsize": 10.6,
            "axes.titlesize": 11.2,
            "xtick.labelsize": 9.4,
            "ytick.labelsize": 9.4,
            "xtick.major.width": 0.6,
            "ytick.major.width": 0.6,
            "xtick.major.size": 2.8,
            "ytick.major.size": 2.8,
            "legend.frameon": False,
            "legend.fontsize": 8.8,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "savefig.facecolor": "white",
        }
    )


def add_panel_label(ax: plt.Axes, label: str) -> None:
    ax.text(
        -0.12,
        1.08,
        label,
        transform=ax.transAxes,
        ha="left",
        va="bottom",
        fontsize=15.0,
        fontweight="bold",
        color="black",
    )


def rmse_matrix(metrics: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    test = metrics[metrics["split"] == "test"].copy()
    rmse = test.pivot(index="feature_set", columns="target", values="RMSE").reindex(MODEL_ORDER)[TARGET_ORDER]
    baseline = rmse.loc["conventional_counts"]
    ratio = rmse.divide(baseline, axis=1)
    return rmse, ratio


def draw_panel_a(ax: plt.Axes, metrics: pd.DataFrame) -> None:
    rmse, ratio = rmse_matrix(metrics)
    image = ax.imshow(ratio.to_numpy(), cmap="RdYlBu_r", vmin=0.45, vmax=1.25, aspect="auto")
    ax.set_xticks(np.arange(len(TARGET_ORDER)))
    ax.set_xticklabels([TARGET_LABELS[target] for target in TARGET_ORDER], rotation=28, ha="right")
    ax.set_yticks(np.arange(len(MODEL_ORDER)))
    ax.set_yticklabels([MODEL_IDS[name] for name in MODEL_ORDER])
    ax.set_title("Prediction error", pad=4)
    ax.set_xlabel("Target")
    ax.set_ylabel("Model")
    ax.tick_params(length=0)
    for i, feature_set in enumerate(MODEL_ORDER):
        for j, target in enumerate(TARGET_ORDER):
            value = rmse.loc[feature_set, target]
            relative = ratio.loc[feature_set, target]
            color = "white" if relative > 1.05 or relative < 0.58 else "#272727"
            ax.text(j, i, f"{value:.3f}", ha="center", va="center", fontsize=8.4, color=color)
    for spine in ax.spines.values():
        spine.set_visible(False)
    cbar = plt.colorbar(image, ax=ax, fraction=0.046, pad=0.02)
    cbar.set_label("RMSE / M0", labelpad=4)
    cbar.ax.tick_params(labelsize=8.4, length=2)
    add_panel_label(ax, "a")


def draw_panel_b(ax: plt.Axes, predictions: pd.DataFrame) -> None:
    feature_sets = ["conventional_counts", "geometry_plus_dynamic_hypergraph", "raytrace_dynamic_hypergraph"]
    target = "annual_total_hvac_kwh_pct_change"
    subset = predictions[
        (predictions["split"] == "test")
        & (predictions["target"] == target)
        & (predictions["feature_set"].isin(feature_sets))
    ].copy()
    lo = min(subset["y_true"].min(), subset["y_pred"].min()) - 0.12
    hi = max(subset["y_true"].max(), subset["y_pred"].max()) + 0.12
    ax.plot([lo, hi], [lo, hi], color=COLORS["neutral_dark"], linewidth=0.75, linestyle=(0, (3, 2)))
    markers = {"conventional_counts": "o", "geometry_plus_dynamic_hypergraph": "^", "raytrace_dynamic_hypergraph": "s"}
    for feature_set in feature_sets:
        data = subset[subset["feature_set"] == feature_set]
        residual = data["y_pred"] - data["y_true"]
        rmse = float((residual**2).mean() ** 0.5)
        ss_res = float((residual**2).sum())
        ss_tot = float(((data["y_true"] - data["y_true"].mean()) ** 2).sum())
        r2 = 1.0 - ss_res / ss_tot if ss_tot else np.nan
        label = f"{MODEL_IDS[feature_set]} RMSE={rmse:.3f}, R$^2$={r2:.3f}"
        ax.scatter(
            data["y_true"],
            data["y_pred"],
            s=18,
            marker=markers[feature_set],
            color=MODEL_COLORS[feature_set],
            alpha=0.68,
            edgecolor="white",
            linewidth=0.35,
            label=label,
        )
    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    ax.set_title("Total-HVAC prediction")
    ax.set_xlabel("EnergyPlus true (%)")
    ax.set_ylabel("Predicted (%)")
    ax.legend(loc="upper left", handletextpad=0.35)
    add_panel_label(ax, "b")


def draw_panel_c(ax_rank: plt.Axes, optimization: pd.DataFrame) -> None:
    data = optimization.set_index("feature_set").reindex(MODEL_ORDER)
    x = np.arange(len(MODEL_ORDER))
    ax_rank.plot(x, data["Total HVAC_top10"], marker="o", markersize=3.8, linewidth=1.1, color=COLORS["blue"], label="Total HVAC")
    ax_rank.plot(x, data["Peak cooling_top10"], marker="s", markersize=3.5, linewidth=1.1, color=COLORS["gold"], label="Peak cooling")
    ax_rank.set_ylim(0.45, 1.04)
    ax_rank.set_xticks(x)
    ax_rank.set_xticklabels([MODEL_IDS[name] for name in MODEL_ORDER], rotation=45, ha="right")
    ax_rank.set_ylabel("Top-10 overlap")
    ax_rank.set_xlabel("Model")
    ax_rank.set_title("Top-10 ranking consistency")
    ax_rank.legend(loc="lower left", handlelength=1.2)
    ax_rank.grid(axis="y", color="#E5E5E5", linewidth=0.45)
    add_panel_label(ax_rank, "c")


def draw_panel_d(ax_pareto: plt.Axes, optimization: pd.DataFrame, repeated: pd.DataFrame | None = None) -> None:
    if repeated is not None:
        data = repeated.set_index("feature_set").reindex(MODEL_ORDER)
        values = data["pareto_f1_mean"]
        errors = data["pareto_f1_std"].fillna(0.0)
        value_labels = [f"{mean:.2f}+/-{std:.2f}" for mean, std in zip(values, errors)]
        xlabel = "Pareto F1 (30 splits)"
        x_min = max(0.38, float((values - errors).min()) - 0.03)
        x_max = min(0.98, float((values + errors).max()) + 0.10)
    else:
        data = optimization.set_index("feature_set").reindex(MODEL_ORDER)
        values = data["pareto_f1"]
        errors = pd.Series(np.zeros(len(values)), index=values.index)
        value_labels = [f"{value:.2f}" for value in values]
        xlabel = "Pareto F1"
        x_min, x_max = 0.38, 0.98
    y = np.arange(len(MODEL_ORDER))
    ax_pareto.hlines(y, x_min, values, color="#D4D4D4", linewidth=0.8, zorder=1)
    ax_pareto.errorbar(
        values,
        y,
        xerr=errors,
        fmt="none",
        ecolor=COLORS["neutral_mid"],
        elinewidth=0.75,
        capsize=2.2,
        capthick=0.75,
        zorder=2,
    )
    ax_pareto.scatter(values, y, s=27, color=[MODEL_COLORS[name] for name in MODEL_ORDER], edgecolor="white", linewidth=0.4, zorder=3)
    for value, err, label, yi in zip(values, errors, value_labels, y):
        ax_pareto.text(value + err + 0.014, yi, label, va="center", fontsize=8.1, color=COLORS["neutral_dark"])
    ax_pareto.set_yticks(y)
    ax_pareto.set_yticklabels([MODEL_IDS[name] for name in MODEL_ORDER])
    ax_pareto.invert_yaxis()
    ax_pareto.set_xlim(x_min, x_max)
    ax_pareto.set_xlabel(xlabel)
    ax_pareto.set_title("Pareto-set consistency")
    add_panel_label(ax_pareto, "d")


def draw_learning_panel(ax: plt.Axes, learning: pd.DataFrame, target: str, panel_label: str) -> None:
    feature_sets = LEARNING_MODEL_ORDER
    target_data = learning[learning["target"] == target]
    for feature_set in feature_sets:
        data = target_data[target_data["feature_set"] == feature_set].sort_values("train_size")
        ax.plot(
            data["train_size"],
            data["RMSE_mean"],
            marker="o",
            markersize=2.8,
            linewidth=0.95,
            color=MODEL_COLORS[feature_set],
            label=MODEL_IDS[feature_set],
        )
        ax.fill_between(
            data["train_size"].to_numpy(),
            (data["RMSE_mean"] - data["RMSE_std"]).to_numpy(),
            (data["RMSE_mean"] + data["RMSE_std"]).to_numpy(),
            color=MODEL_COLORS[feature_set],
            alpha=0.11,
            linewidth=0,
        )
    ax.set_title(f"Learning curve: {TARGET_LABELS[target]}")
    ax.set_xlabel("Training layouts")
    ax.set_ylabel("Test RMSE")
    ax.set_xticks([48, 96, 192, 288, 384])
    ax.grid(axis="y", color="#E5E5E5", linewidth=0.45)
    add_panel_label(ax, panel_label)
    if target == "annual_total_hvac_kwh_pct_change":
        ax.legend(loc="upper right", ncol=1, handlelength=1.1)


def save_figure(fig: plt.Figure) -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    path = FIG_DIR / "nature_surrogate_combined_comparison"
    fig.savefig(path.with_suffix(".png"), dpi=600, bbox_inches="tight", pad_inches=0.03)
    fig.savefig(path.with_suffix(".pdf"), bbox_inches="tight", pad_inches=0.03)
    fig.savefig(path.with_suffix(".svg"), bbox_inches="tight", pad_inches=0.03)
    fig.savefig(path.with_suffix(".tiff"), dpi=600, bbox_inches="tight", pad_inches=0.03)


def write_notes() -> None:
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    lines = [
        "# Combined Surrogate Comparison Figure",
        "",
        "## Panels",
        "",
        "- a: Test RMSE across targets and feature representations. Cell color shows RMSE relative to M0; cell text shows absolute RMSE.",
        "- b: Total-HVAC prediction scatter for M0, M7, and M8.",
        "- c: Optimization-oriented Top-10 ranking overlap.",
        "- d: Pareto-set F1 as the mean +/- standard deviation from 30 repeated stratified train/validation/test splits.",
        "- e-f: Learning curves for Total HVAC and peak cooling.",
        "",
        "## Model Labels",
        "",
    ]
    for name in MODEL_ORDER:
        lines.append(f"- {MODEL_IDS[name]}: {MODEL_NAMES[name]}")
    lines.extend(
        [
            "",
            "## Outputs",
            "",
            "- `outputs/figures/nature_surrogate_combined_comparison.png`",
            "- `outputs/figures/nature_surrogate_combined_comparison.pdf`",
            "- `outputs/figures/nature_surrogate_combined_comparison.svg`",
            "- `outputs/figures/nature_surrogate_combined_comparison.tiff`",
        ]
    )
    (REPORT_DIR / "nature_surrogate_combined_figure_notes.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    apply_style()
    metrics, predictions, optimization, learning = read_combined_tables()
    repeated_pareto = read_repeated_pareto()

    fig = plt.figure(figsize=(205 / 25.4, 250 / 25.4), dpi=300)
    grid = fig.add_gridspec(3, 2, left=0.075, right=0.985, top=0.965, bottom=0.12, wspace=0.34, hspace=0.44)
    ax_a = fig.add_subplot(grid[0, 0])
    ax_b = fig.add_subplot(grid[0, 1])
    ax_c = fig.add_subplot(grid[1, 0])
    ax_d = fig.add_subplot(grid[1, 1])
    ax_e = fig.add_subplot(grid[2, 0])
    ax_f = fig.add_subplot(grid[2, 1])

    draw_panel_a(ax_a, metrics)
    draw_panel_b(ax_b, predictions)
    draw_panel_c(ax_c, optimization)
    draw_panel_d(ax_d, optimization, repeated_pareto)
    draw_learning_panel(ax_e, learning, "annual_total_hvac_kwh_pct_change", "e")
    draw_learning_panel(ax_f, learning, "peak_cooling_kw_pct_change", "f")

    legend_handles = [
        plt.Line2D(
            [0],
            [0],
            marker="o",
            linestyle="",
            markersize=6.2,
            markerfacecolor=MODEL_COLORS[name],
            markeredgecolor="white",
            label=f"{MODEL_IDS[name]} {MODEL_NAMES[name]}",
        )
        for name in MODEL_ORDER
    ]
    fig.legend(
        handles=legend_handles,
        loc="lower center",
        ncol=4,
        bbox_to_anchor=(0.53, 0.012),
        handletextpad=0.45,
        columnspacing=0.95,
    )

    save_figure(fig)
    plt.close(fig)
    write_notes()
    print(f"Wrote combined figure: {FIG_DIR / 'nature_surrogate_combined_comparison.png'}")


if __name__ == "__main__":
    main()
