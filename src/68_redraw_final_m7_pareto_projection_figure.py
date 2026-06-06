"""Redraw Fig. 3-4 as a three-objective Pareto projection.

The Pareto sets are computed from three energy objectives:
total-HVAC change, peak-cooling change, and heating-energy increase. The main
scatter panels show the two-dimensional total-HVAC / peak-cooling projection,
while colour encodes the third objective (heating penalty).
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, Normalize
import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
TABLE_DIR = PROJECT_ROOT / "outputs" / "tables"
FIG_DIR = PROJECT_ROOT / "outputs" / "figures"

PRED_CSV = TABLE_DIR / "optimization_candidate_pool_predictions.csv"
FIXED_CSV = TABLE_DIR / "optimization_fixed_n_pareto.csv"
CROSS_CSV = TABLE_DIR / "optimization_cross_n_cost_pareto.csv"
REPS_CSV = TABLE_DIR / "optimization_representative_layouts.csv"

TOTAL = "pred_annual_total_hvac_kwh_pct_change"
PEAK = "pred_peak_cooling_kw_pct_change"
HEAT = "pred_annual_heating_kwh_pct_change"


def configure_style() -> None:
    plt.rcParams.update(
        {
            "figure.dpi": 300,
            "savefig.dpi": 300,
            "font.family": "Arial",
            "axes.titlesize": 10.5,
            "axes.labelsize": 9.5,
            "xtick.labelsize": 8.5,
            "ytick.labelsize": 8.5,
            "legend.fontsize": 7.8,
            "axes.linewidth": 0.8,
            "xtick.major.width": 0.8,
            "ytick.major.width": 0.8,
            "xtick.major.size": 3.0,
            "ytick.major.size": 3.0,
            "axes.grid": True,
            "grid.color": "#e9e9e9",
            "grid.linewidth": 0.55,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "svg.fonttype": "none",
        }
    )


def make_cmap() -> LinearSegmentedColormap:
    return LinearSegmentedColormap.from_list(
        "soft_heating_penalty",
        ["#6A8BB8", "#D8C67A", "#B9828A"],
    )


def add_panel_label(ax, label: str) -> None:
    ax.text(-0.13, 1.06, label, transform=ax.transAxes, fontsize=13, fontweight="bold", va="bottom", ha="left")


def style_axes(ax) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def draw() -> None:
    configure_style()
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    pred = pd.read_csv(PRED_CSV)
    fixed = pd.read_csv(FIXED_CSV)
    cross = pd.read_csv(CROSS_CSV)
    reps = pd.read_csv(REPS_CSV)

    cmap = make_cmap()
    norm = Normalize(vmin=float(pred[HEAT].min()), vmax=float(pred[HEAT].max()))
    tree_markers = {4: "o", 8: "s", 12: "^", 16: "D"}
    tree_labels = {4: "4 trees", 8: "8 trees", 12: "12 trees", 16: "16 trees"}

    fig = plt.figure(figsize=(7.5, 6.25), constrained_layout=True)
    gs = fig.add_gridspec(2, 2, width_ratios=[1.05, 1.0], height_ratios=[1.0, 0.95])
    ax_a = fig.add_subplot(gs[0, 0])
    ax_b = fig.add_subplot(gs[0, 1])
    ax_c = fig.add_subplot(gs[1, 0])
    ax_d = fig.add_subplot(gs[1, 1])

    ax_a.scatter(pred[TOTAL], pred[PEAK], s=7, color="#cfd4d9", alpha=0.22, linewidths=0, label="Candidate")
    sc_a = ax_a.scatter(
        cross[TOTAL],
        cross[PEAK],
        c=cross[HEAT],
        cmap=cmap,
        norm=norm,
        s=24,
        edgecolors="#242424",
        linewidths=0.45,
        alpha=0.96,
        label="Cost-aware Pareto",
    )
    ax_a.set_xlabel("Predicted total-HVAC change (%)")
    ax_a.set_ylabel("Predicted peak-cooling change (%)")
    ax_a.set_title("Three-objective Pareto set: 2D projection")
    ax_a.legend(
        frameon=False,
        loc="lower right",
        ncol=1,
        handletextpad=0.25,
        borderpad=0.1,
        labelspacing=0.3,
    )

    for n_tree in sorted(fixed["N_tree"].unique()):
        group = fixed[fixed["N_tree"].eq(n_tree)]
        ax_b.scatter(
            group[TOTAL],
            group[PEAK],
            c=group[HEAT],
            cmap=cmap,
            norm=norm,
            marker=tree_markers.get(int(n_tree), "o"),
            s=31,
            edgecolors="#242424",
            linewidths=0.25,
            alpha=0.94,
            label=tree_labels.get(int(n_tree), str(n_tree)),
        )
    ax_b.set_xlabel("Predicted total-HVAC change (%)")
    ax_b.set_ylabel("Predicted peak-cooling change (%)")
    ax_b.set_title("Fixed-tree-number Pareto fronts")
    ax_b.legend(
        frameon=False,
        loc="lower right",
        ncol=2,
        handletextpad=0.25,
        columnspacing=0.75,
        borderpad=0.1,
        labelspacing=0.35,
    )

    rng = np.random.default_rng(7)
    jitter = rng.normal(0, 0.055, len(pred))
    ax_c.scatter(
        pred["N_tree"] + jitter,
        pred[TOTAL],
        c=pred[HEAT],
        cmap=cmap,
        norm=norm,
        s=8,
        alpha=0.22,
        linewidths=0,
    )
    group_best = pred.groupby("N_tree")[TOTAL].min()
    group_q25 = pred.groupby("N_tree")[TOTAL].quantile(0.25)
    ax_c.plot(group_best.index, group_best.values, color="#222222", marker="o", markersize=4.0, linewidth=1.05, label="Best total-HVAC")
    ax_c.plot(group_q25.index, group_q25.values, color="#8e8e8e", marker="s", markersize=3.4, linewidth=0.95, label="25th percentile")
    ax_c.set_xticks([4, 8, 12, 16])
    ax_c.set_xlabel("Tree number")
    ax_c.set_ylabel("Predicted total-HVAC change (%)")
    ax_c.set_title("Cost effect and heating penalty")
    ax_c.legend(frameon=False, loc="upper right")

    role_order = [
        ("minimum_tree_count_then_total", "low-tree\nefficient"),
        ("balanced_with_tree_count", "cost\nbalanced"),
        ("minimum_total_hvac", "total\noptimal"),
        ("minimum_peak_cooling", "peak\noptimal"),
    ]
    rows = []
    for criterion, label in role_order:
        match = reps[reps["representative_source"].eq("cost_aware") & reps["representative_criterion"].eq(criterion)]
        if not match.empty:
            row = match.iloc[0].copy()
            row["role_label"] = label
            rows.append(row)
    reps_plot = pd.DataFrame(rows)
    if not reps_plot.empty:
        y = np.arange(len(reps_plot))
        ax_d.axvline(0, color="#9a9a9a", linewidth=0.7)
        ax_d.hlines(y, 0, reps_plot[TOTAL], color="#d6d6d6", linewidth=1.0)
        ax_d.scatter(reps_plot[TOTAL], y, s=28, color="#6A8BB8", label="Total HVAC")
        ax_d.scatter(reps_plot[PEAK], y, s=28, color="#B9828A", label="Peak cooling")
        ax_d.scatter(reps_plot[HEAT], y, s=28, color="#70A88F", label="Heating")
        for yi, row in enumerate(reps_plot.itertuples(index=False)):
            ax_d.text(float(getattr(row, TOTAL)) - 0.12, yi - 0.20, f"N={int(row.N_tree)}", ha="right", va="center", fontsize=7.3, color="#4f4f4f")
        ax_d.set_yticks(y)
        ax_d.set_yticklabels(reps_plot["role_label"])
        ax_d.invert_yaxis()
        ax_d.set_xlabel("Predicted change (%)")
        ax_d.set_title("Representative trade-off solutions")
        ax_d.legend(frameon=False, loc="lower right")

    cbar = fig.colorbar(sc_a, ax=[ax_a, ax_b, ax_c], shrink=0.82, pad=0.015)
    cbar.set_label("Heating-energy increase (%)")
    cbar.outline.set_linewidth(0.6)

    for label, ax in zip(["a", "b", "c", "d"], [ax_a, ax_b, ax_c, ax_d]):
        add_panel_label(ax, label)
        style_axes(ax)

    for ext in ["png", "pdf", "svg", "tiff"]:
        fig.savefig(FIG_DIR / f"nature_optimization_candidate_pareto.{ext}", bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    draw()
