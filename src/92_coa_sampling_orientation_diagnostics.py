"""Diagnose local-orientation balance in the CoA geometry-band samples."""

from __future__ import annotations

from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data" / "complex_geometry" / "coa_full_method"
CANDIDATES_CSV = DATA_DIR / "coa_full_candidate_positions.csv"
LAYOUTS_CSV = DATA_DIR / "coa_full_layout_samples.csv"
SUMMARY_CSV = PROJECT_ROOT / "outputs" / "tables" / "coa_sampling_orientation_diagnostics.csv"
FIG_PATH = PROJECT_ROOT / "outputs" / "figures" / "nature_coa_sampling_orientation_diagnostics.png"

ORIENTATIONS = ["South", "North", "East", "West", "Corner"]
ORIENTATION_COLS = {
    "South": "n_local_south",
    "North": "n_local_north",
    "East": "n_local_east",
    "West": "n_local_west",
    "Corner": "n_local_corner",
}
COLORS = {
    "South": "#6A8BB8",
    "North": "#9B8AB5",
    "East": "#7DAA92",
    "West": "#B9828A",
    "Corner": "#D8C67A",
    "gray": "#9AA3AD",
    "grid": "#E9E9E9",
    "dark": "#222222",
}


def configure_style() -> None:
    mpl.rcParams.update(
        {
            "figure.dpi": 300,
            "savefig.dpi": 300,
            "font.family": "Arial",
            "font.sans-serif": ["Arial", "DejaVu Sans", "sans-serif"],
            "axes.titlesize": 9.2,
            "axes.labelsize": 8.2,
            "xtick.labelsize": 7.2,
            "ytick.labelsize": 7.2,
            "legend.fontsize": 6.8,
            "axes.linewidth": 0.75,
            "axes.spines.right": False,
            "axes.spines.top": False,
            "grid.color": COLORS["grid"],
            "grid.linewidth": 0.5,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "svg.fonttype": "none",
        }
    )


def load_data() -> tuple[pd.DataFrame, pd.DataFrame]:
    candidates = pd.read_csv(CANDIDATES_CSV)
    layouts = pd.read_csv(LAYOUTS_CSV)
    layouts = layouts[layouts["sample_type"].eq("random_stratified")].copy()
    for col in ["N_tree", "local_orientation_entropy", *ORIENTATION_COLS.values()]:
        layouts[col] = pd.to_numeric(layouts[col], errors="coerce").fillna(0.0)
    return candidates, layouts


def build_summary(candidates: pd.DataFrame, layouts: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    total_candidates = len(candidates)
    for orientation in ORIENTATIONS:
        candidate_count = int((candidates["local_wall_orientation"] == orientation).sum())
        col = ORIENTATION_COLS[orientation]
        for n_tree, group in layouts.groupby("N_tree"):
            rows.append(
                {
                    "orientation": orientation,
                    "N_tree": int(n_tree),
                    "candidate_count": candidate_count,
                    "candidate_share": candidate_count / total_candidates,
                    "mean_selected_count": float(group[col].mean()),
                    "mean_selected_share": float((group[col] / group["N_tree"]).mean()),
                    "coverage_probability": float((group[col] > 0).mean()),
                }
            )
    extra = []
    for n_tree, group in layouts.groupby("N_tree"):
        counts = group[[ORIENTATION_COLS[o] for o in ORIENTATIONS]].to_numpy(dtype=float)
        extra.append(
            {
                "orientation": "__layout_balance__",
                "N_tree": int(n_tree),
                "candidate_count": total_candidates,
                "candidate_share": 1.0,
                "mean_selected_count": float(counts.sum(axis=1).mean()),
                "mean_selected_share": 1.0,
                "coverage_probability": float(((counts > 0).sum(axis=1) >= 3).mean()),
                "mean_orientation_entropy": float(group["local_orientation_entropy"].mean()),
                "median_max_orientation_share": float(np.median(counts.max(axis=1) / group["N_tree"].to_numpy(dtype=float))),
            }
        )
    return pd.concat([pd.DataFrame(rows), pd.DataFrame(extra)], ignore_index=True)


def plot_candidate_availability(ax, candidates: pd.DataFrame) -> None:
    order = ORIENTATIONS
    context_order = ["outer_envelope", "recess", "outer_corner"]
    context_colors = {"outer_envelope": "#6A8BB8", "recess": "#7DAA92", "outer_corner": "#D8C67A"}
    bottom = np.zeros(len(order))
    x = np.arange(len(order))
    for context in context_order:
        values = [
            int(((candidates["local_wall_orientation"] == orient) & (candidates["context"] == context)).sum())
            for orient in order
        ]
        ax.bar(x, values, bottom=bottom, color=context_colors[context], edgecolor="white", linewidth=0.55, label=context.replace("_", " "))
        bottom += np.array(values)
    for idx, value in enumerate(bottom):
        ax.text(idx, value + 0.45, f"{int(value)}", ha="center", va="bottom", fontsize=6.8)
    ax.set_xticks(x)
    ax.set_xticklabels(order, rotation=25, ha="right")
    ax.set_ylabel("Candidate sites")
    ax.set_title("Candidate availability by local orientation")
    ax.set_ylim(0, max(bottom) * 1.22)
    ax.grid(axis="y")
    ax.legend(loc="upper right", frameon=False, handlelength=1.0)


def plot_mean_selection_share(ax, layouts: pd.DataFrame) -> None:
    n_values = sorted(layouts["N_tree"].unique())
    x = np.arange(len(n_values))
    bottom = np.zeros(len(n_values))
    for orientation in ORIENTATIONS:
        col = ORIENTATION_COLS[orientation]
        shares = []
        for n_tree in n_values:
            sub = layouts[layouts["N_tree"].eq(n_tree)]
            shares.append(float((sub[col] / sub["N_tree"]).mean()))
        ax.bar(x, shares, bottom=bottom, color=COLORS[orientation], edgecolor="white", linewidth=0.45, label=orientation)
        bottom += np.array(shares)
    ax.set_xticks(x)
    ax.set_xticklabels([f"N={int(n)}" for n in n_values])
    ax.set_ylabel("Mean selected-tree share")
    ax.set_ylim(0, 1.02)
    ax.set_title("Selected-tree composition in random layouts")
    ax.grid(axis="y")
    ax.legend(ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.18), frameon=False, columnspacing=0.9)


def plot_entropy(ax, layouts: pd.DataFrame) -> None:
    n_values = sorted(layouts["N_tree"].unique())
    data = [layouts.loc[layouts["N_tree"].eq(n), "local_orientation_entropy"].to_numpy(dtype=float) for n in n_values]
    bp = ax.boxplot(data, patch_artist=True, widths=0.55, showfliers=False)
    for patch in bp["boxes"]:
        patch.set_facecolor("#DDE9DF")
        patch.set_edgecolor(COLORS["dark"])
        patch.set_linewidth(0.75)
    for part in ["whiskers", "caps", "medians"]:
        for item in bp[part]:
            item.set_color(COLORS["dark"])
            item.set_linewidth(0.75)
    rng = np.random.default_rng(20260531)
    for idx, values in enumerate(data, start=1):
        jitter = rng.normal(0, 0.045, size=len(values))
        ax.scatter(np.full(len(values), idx) + jitter, values, s=8, color="#7DAA92", alpha=0.22, linewidths=0)
    ax.set_xticks(np.arange(1, len(n_values) + 1))
    ax.set_xticklabels([f"N={int(n)}" for n in n_values])
    ax.set_ylabel("Local-orientation entropy")
    ax.set_ylim(0, 1.05)
    ax.set_title("Orientation diversity within each layout")
    ax.grid(axis="y")


def plot_coverage_heatmap(ax, layouts: pd.DataFrame) -> None:
    n_values = sorted(layouts["N_tree"].unique())
    matrix = np.zeros((len(ORIENTATIONS), len(n_values)))
    for i, orientation in enumerate(ORIENTATIONS):
        col = ORIENTATION_COLS[orientation]
        for j, n_tree in enumerate(n_values):
            sub = layouts[layouts["N_tree"].eq(n_tree)]
            matrix[i, j] = float((sub[col] > 0).mean()) * 100.0
    cmap = LinearSegmentedColormap.from_list("coverage_green", ["#F7FBF6", "#BFDCC8", "#6FA783", "#1E6B45"])
    im = ax.imshow(matrix, aspect="auto", cmap=cmap, vmin=0, vmax=100)
    ax.set_xticks(np.arange(len(n_values)))
    ax.set_xticklabels([f"N={int(n)}" for n in n_values])
    ax.set_yticks(np.arange(len(ORIENTATIONS)))
    ax.set_yticklabels(ORIENTATIONS)
    for i in range(matrix.shape[0]):
        for j in range(matrix.shape[1]):
            color = "white" if matrix[i, j] > 62 else COLORS["dark"]
            ax.text(j, i, f"{matrix[i, j]:.0f}", ha="center", va="center", fontsize=6.6, color=color)
    ax.set_title("Layouts containing each local orientation (%)")
    cbar = plt.colorbar(im, ax=ax, fraction=0.055, pad=0.02)
    cbar.set_label("Coverage (%)")


def main() -> None:
    configure_style()
    candidates, layouts = load_data()
    summary = build_summary(candidates, layouts)
    SUMMARY_CSV.parent.mkdir(parents=True, exist_ok=True)
    summary.to_csv(SUMMARY_CSV, index=False, encoding="utf-8-sig")

    fig = plt.figure(figsize=(7.4, 5.8), dpi=300)
    gs = fig.add_gridspec(2, 2, hspace=0.52, wspace=0.38)
    axes = [fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1]), fig.add_subplot(gs[1, 0]), fig.add_subplot(gs[1, 1])]
    plot_candidate_availability(axes[0], candidates)
    plot_mean_selection_share(axes[1], layouts)
    plot_entropy(axes[2], layouts)
    plot_coverage_heatmap(axes[3], layouts)
    for label, ax in zip(["a", "b", "c", "d"], axes):
        ax.text(-0.15, 1.06, label, transform=ax.transAxes, fontsize=11, fontweight="bold")
    FIG_PATH.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG_PATH, dpi=450, bbox_inches="tight")
    fig.savefig(FIG_PATH.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(FIG_PATH.with_suffix(".svg"), bbox_inches="tight")
    plt.close(fig)
    print(FIG_PATH)
    print(SUMMARY_CSV)


if __name__ == "__main__":
    main()
