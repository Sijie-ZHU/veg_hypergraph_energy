"""Draw manuscript-level Nature-style figures from the project source tables.

The figures consolidate earlier setup, sensitivity, EnergyPlus, and dynamic
hypergraph results into large-font multi-panel plates for the Word draft.

Outputs:
- outputs/figures/nature_manuscript_method_setup.(png/pdf/svg/tiff)
- outputs/figures/nature_manuscript_canopy_sensitivity.(png/pdf/svg/tiff)
- outputs/figures/nature_manuscript_energy_hypergraph.(png/pdf/svg/tiff)
"""

from __future__ import annotations

from pathlib import Path
from typing import Iterable

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, Ellipse, FancyArrowPatch, Polygon, Rectangle
import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
TABLE_DIR = PROJECT_ROOT / "outputs" / "tables"
FIG_DIR = PROJECT_ROOT / "outputs" / "figures"
DATA_DIR = PROJECT_ROOT / "data"
REPORT_DIR = PROJECT_ROOT / "outputs" / "reports"


COLORS = {
    "black": "#1F1F1F",
    "gray": "#8C8F93",
    "light_gray": "#E2E5E8",
    "pale_gray": "#F3F5F6",
    "blue": "#4E79A7",
    "light_blue": "#DCEAF5",
    "green": "#59A14F",
    "light_green": "#DCEED8",
    "red": "#E15759",
    "light_red": "#F6D5D5",
    "gold": "#D8A64E",
    "light_gold": "#F3E7C8",
    "orange": "#C47F2E",
    "purple": "#9C7BB7",
    "light_purple": "#E8DFF1",
    "teal": "#4FA7A3",
    "light_teal": "#D9EFED",
    "wall": "#D9E4E8",
    "core": "#E4DCF0",
    "south_zone": "#F4DDE4",
    "east_zone": "#E0ECE7",
    "west_zone": "#F7EDCB",
    "north_zone": "#DDEEF3",
}

N_COLORS = {4: "#7EA6D8", 8: "#67B59A", 12: "#E0B35B", 16: "#C95C5C"}

ORIENTATION_ORDER = [
    "west_dominant",
    "south_dominant",
    "east_dominant",
    "north_dominant",
    "south_west",
    "east_west",
    "balanced",
    "south_limited",
]
ORIENTATION_LABELS = {
    "west_dominant": "West",
    "south_dominant": "South",
    "east_dominant": "East",
    "north_dominant": "North",
    "south_west": "South-west",
    "east_west": "East-west",
    "balanced": "Balanced",
    "south_limited": "South-limited",
}
DISTANCE_ORDER = ["near", "mixed", "far"]
DISTANCE_LABELS = {"near": "Near", "mixed": "Mixed", "far": "Far"}


def apply_style() -> None:
    mpl.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "DejaVu Sans", "Liberation Sans"],
            "svg.fonttype": "none",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "font.size": 11.5,
            "axes.spines.right": False,
            "axes.spines.top": False,
            "axes.linewidth": 0.85,
            "axes.labelsize": 11.5,
            "axes.titlesize": 12.2,
            "xtick.labelsize": 10.0,
            "ytick.labelsize": 10.0,
            "legend.frameon": False,
            "legend.fontsize": 10.2,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "savefig.facecolor": "white",
        }
    )


def save_figure(fig: plt.Figure, stem: str) -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    path = FIG_DIR / stem
    fig.savefig(path.with_suffix(".png"), dpi=600, bbox_inches="tight", pad_inches=0.04)
    fig.savefig(path.with_suffix(".pdf"), bbox_inches="tight", pad_inches=0.04)
    fig.savefig(path.with_suffix(".svg"), bbox_inches="tight", pad_inches=0.04)
    fig.savefig(path.with_suffix(".tiff"), dpi=600, bbox_inches="tight", pad_inches=0.04)


def panel_label(ax: plt.Axes, label: str) -> None:
    ax.text(
        -0.10,
        1.025,
        label,
        transform=ax.transAxes,
        ha="left",
        va="bottom",
        fontsize=16.0,
        fontweight="bold",
        color="black",
    )


def draw_workflow(ax: plt.Axes) -> None:
    ax.set_axis_off()
    panel_label(ax, "a")
    ax.set_title("Research workflow", pad=8)
    labels = [
        "Prototype\nbuilding",
        "Candidate\npositions",
        "Layout\nsampling",
        "EnergyPlus\nsimulation",
        "Dynamic\nhypergraph",
        "Surrogate\nmodels",
        "Pareto\nverification",
    ]
    xs = np.linspace(0.06, 0.94, len(labels))
    y = 0.56
    box_w = 0.115
    box_h = 0.23
    fills = [
        COLORS["light_blue"],
        COLORS["light_green"],
        COLORS["light_gold"],
        COLORS["pale_gray"],
        COLORS["light_purple"],
        COLORS["light_teal"],
        COLORS["light_red"],
    ]
    for i, (x, label, fill) in enumerate(zip(xs, labels, fills)):
        rect = Rectangle((x - box_w / 2, y - box_h / 2), box_w, box_h, facecolor=fill, edgecolor=COLORS["black"], lw=0.8)
        ax.add_patch(rect)
        ax.text(x, y, label, ha="center", va="center", fontsize=10.5, linespacing=1.1)
        if i < len(xs) - 1:
            arrow = FancyArrowPatch(
                (x + box_w / 2 + 0.007, y),
                (xs[i + 1] - box_w / 2 - 0.007, y),
                arrowstyle="-|>",
                mutation_scale=9,
                lw=0.9,
                color=COLORS["gray"],
            )
            ax.add_patch(arrow)
    ax.text(
        0.5,
        0.18,
        "Physical evaluation remains EnergyPlus; the hypergraph is used for representation, interpretation, and fast search.",
        ha="center",
        va="center",
        fontsize=10.4,
        color=COLORS["black"],
    )
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)


def draw_floor_plan_base(ax: plt.Axes, candidate_positions: pd.DataFrame, show_legend: bool = True) -> None:
    ax.set_aspect("equal", adjustable="box")
    ax.set_axis_off()
    outer = np.array([[0, 0], [50, 0], [50, 33], [0, 33]])
    core = np.array([[5.4, 4.6], [45.4, 4.6], [45.4, 28.6], [5.4, 28.6]])
    south = np.array([[0, 0], [50, 0], [45.4, 4.6], [5.4, 4.6]])
    north = np.array([[0, 33], [50, 33], [45.4, 28.6], [5.4, 28.6]])
    east = np.array([[50, 0], [50, 33], [45.4, 28.6], [45.4, 4.6]])
    west = np.array([[0, 0], [5.4, 4.6], [5.4, 28.6], [0, 33]])
    zone_polys = [
        (south, COLORS["south_zone"], "South perimeter"),
        (east, COLORS["east_zone"], "East perimeter"),
        (north, COLORS["north_zone"], "North perimeter"),
        (west, COLORS["west_zone"], "West perimeter"),
        (core, COLORS["core"], "Core"),
    ]
    for poly, color, _ in zone_polys:
        ax.add_patch(Polygon(poly, closed=True, facecolor=color, edgecolor="#777777", lw=0.8))
    ax.add_patch(Polygon(outer, closed=True, fill=False, edgecolor=COLORS["black"], lw=1.0))
    ax.text(25, 16.5, "Core", ha="center", va="center", fontsize=10.5)
    ax.text(25, 2.2, "South perimeter", ha="center", va="center", fontsize=9.8)
    ax.text(25, 30.7, "North perimeter", ha="center", va="center", fontsize=9.8)
    ax.text(48.0, 16.5, "East", ha="center", va="center", rotation=90, fontsize=9.8)
    ax.text(2.0, 16.5, "West", ha="center", va="center", rotation=90, fontsize=9.8)
    facade_styles = {
        "South": ("o", COLORS["blue"]),
        "East": ("s", COLORS["green"]),
        "West": ("^", COLORS["red"]),
        "North": ("D", COLORS["purple"]),
        "Corner": ("P", COLORS["orange"]),
    }
    for facade, (marker, color) in facade_styles.items():
        data = candidate_positions[candidate_positions["facade"] == facade]
        ax.scatter(data["x"], data["y"], s=31, marker=marker, color=color, edgecolor="white", linewidth=0.45, label=facade, zorder=5)
    ax.plot([2, 12], [36.5, 36.5], color=COLORS["black"], lw=1.2)
    ax.plot([2, 2], [36.1, 36.9], color=COLORS["black"], lw=1.2)
    ax.plot([12, 12], [36.1, 36.9], color=COLORS["black"], lw=1.2)
    ax.text(7, 37.6, "10 m", ha="center", va="bottom", fontsize=10.5)
    ax.set_xlim(-13, 63)
    ax.set_ylim(-13, 50)
    if show_legend:
        ax.legend(loc="lower center", bbox_to_anchor=(0.5, -0.11), ncol=5, handletextpad=0.35, columnspacing=1.0)


def draw_candidate_plan(ax: plt.Axes, candidate_positions: pd.DataFrame) -> None:
    panel_label(ax, "b")
    ax.set_title("Candidate plan", pad=7)
    draw_floor_plan_base(ax, candidate_positions, show_legend=True)


def draw_sampling_design(ax: plt.Axes, layouts: pd.DataFrame) -> None:
    panel_label(ax, "c")
    ax.set_title("Layout dataset", pad=7)
    ax.set_axisbelow(True)
    summary = pd.DataFrame(
        {
            "type": ["No tree", "Typical\nmechanism", "Stratified\nrandom"],
            "count": [
                int((layouts["sample_type"] == "baseline").sum()),
                int((layouts["sample_type"] == "typical").sum()),
                int((layouts["sample_type"] == "random_stratified").sum()),
            ],
        }
    )
    colors = [COLORS["light_gray"], COLORS["light_blue"], COLORS["light_green"]]
    bars = ax.bar(summary["type"], summary["count"], color=colors, edgecolor=COLORS["black"], linewidth=0.8)
    for bar, count in zip(bars, summary["count"]):
        ax.text(bar.get_x() + bar.get_width() / 2, count + 10, f"{count}", ha="center", va="bottom", fontsize=11.5)
    ax.set_ylabel("Number of layouts")
    ax.set_ylim(0, max(summary["count"]) * 1.18)
    ax.grid(axis="y", color=COLORS["light_gray"], lw=0.6)
    ax.text(
        0.08,
        0.88,
        "Random strata:\n4 tree counts\n8 orientations\n3 distances\n6 repeats",
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=9.6,
        color=COLORS["black"],
    )


def draw_hypergraph_schematic(ax: plt.Axes) -> None:
    panel_label(ax, "d")
    ax.set_title("Dynamic hyperedge", pad=7)
    ax.set_axis_off()
    nodes = {
        "Tree": (0.15, 0.55, COLORS["light_green"], COLORS["green"]),
        "Window": (0.38, 0.67, COLORS["light_blue"], COLORS["blue"]),
        "Facade": (0.55, 0.50, COLORS["pale_gray"], COLORS["gray"]),
        "Zone": (0.74, 0.65, COLORS["light_purple"], COLORS["purple"]),
        "Time group": (0.82, 0.33, COLORS["light_gold"], COLORS["gold"]),
    }
    poly = np.array([[0.15, 0.55], [0.38, 0.67], [0.55, 0.50], [0.74, 0.65], [0.82, 0.33]])
    ax.add_patch(Polygon(poly, closed=True, facecolor="#DDE8F6", edgecolor=COLORS["blue"], lw=1.1, alpha=0.42, zorder=1))
    for label, (x, y, fill, edge) in nodes.items():
        ax.add_patch(Circle((x, y), 0.065, facecolor=fill, edgecolor=edge, lw=1.0, zorder=3))
        ax.text(x, y, label, ha="center", va="center", fontsize=10.0, zorder=4)
    ax.text(
        0.50,
        0.14,
        "e = {tree, window/facade, zone, time};\nweight aggregates cumulative geometric\nshading potential, transmittance, and SHGC.",
        ha="center",
        va="center",
        fontsize=8.9,
        linespacing=1.15,
    )
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)


def draw_method_setup(candidate_positions: pd.DataFrame, layouts: pd.DataFrame) -> None:
    fig = plt.figure(figsize=(240 / 25.4, 190 / 25.4), dpi=300)
    grid = fig.add_gridspec(
        2,
        3,
        left=0.045,
        right=0.985,
        top=0.94,
        bottom=0.12,
        wspace=0.36,
        hspace=0.20,
        height_ratios=[0.62, 1.24],
    )
    draw_workflow(fig.add_subplot(grid[0, :]))
    draw_candidate_plan(fig.add_subplot(grid[1, 0]), candidate_positions)
    draw_sampling_design(fig.add_subplot(grid[1, 1]), layouts)
    draw_hypergraph_schematic(fig.add_subplot(grid[1, 2]))
    save_figure(fig, "nature_manuscript_method_setup")
    plt.close(fig)


def regular_polygon(cx: float, cy: float, r: float, n: int, rotation: float = 0.0) -> np.ndarray:
    angles = np.linspace(0, 2 * np.pi, n, endpoint=False) + rotation
    return np.column_stack([cx + r * np.cos(angles), cy + r * np.sin(angles)])


def draw_canopy_icon(ax: plt.Axes, mode: str, x: float, y: float, scale: float = 1.0) -> None:
    if mode == "single":
        ax.add_patch(Ellipse((x, y), 1.55 * scale, 1.05 * scale, facecolor=COLORS["light_green"], edgecolor=COLORS["green"], lw=1.0, alpha=0.75))
    elif mode == "cross2":
        ax.add_patch(Ellipse((x, y), 1.55 * scale, 1.05 * scale, angle=0, facecolor=COLORS["light_green"], edgecolor=COLORS["green"], lw=1.0, alpha=0.48))
        ax.add_patch(Ellipse((x, y), 1.55 * scale, 1.05 * scale, angle=90, facecolor=COLORS["light_green"], edgecolor=COLORS["green"], lw=1.0, alpha=0.48))
    elif mode == "face18":
        ax.add_patch(Polygon(regular_polygon(x, y, 0.73 * scale, 18, np.pi / 18), closed=True, facecolor=COLORS["light_green"], edgecolor=COLORS["green"], lw=1.0, alpha=0.68))
        for angle in np.linspace(0, 2 * np.pi, 9, endpoint=False):
            ax.plot([x, x + 0.73 * scale * np.cos(angle)], [y, y + 0.73 * scale * np.sin(angle)], color=COLORS["green"], lw=0.45, alpha=0.55)
    elif mode == "face48":
        ax.add_patch(Polygon(regular_polygon(x, y, 0.73 * scale, 48, np.pi / 48), closed=True, facecolor=COLORS["light_green"], edgecolor=COLORS["green"], lw=1.0, alpha=0.68))
        for angle in np.linspace(0, 2 * np.pi, 16, endpoint=False):
            ax.plot([x, x + 0.73 * scale * np.cos(angle)], [y, y + 0.73 * scale * np.sin(angle)], color=COLORS["green"], lw=0.32, alpha=0.45)
    ax.plot([x, x], [y - 0.95 * scale, y - 0.45 * scale], color="#8A5B36", lw=1.5)


def draw_canopy_sensitivity(same_tau: pd.DataFrame) -> None:
    fig = plt.figure(figsize=(220 / 25.4, 120 / 25.4), dpi=300)
    grid = fig.add_gridspec(1, 3, left=0.065, right=0.985, top=0.86, bottom=0.20, wspace=0.34, width_ratios=[1.2, 1.15, 1.0])
    ax_a = fig.add_subplot(grid[0, 0])
    ax_b = fig.add_subplot(grid[0, 1])
    ax_c = fig.add_subplot(grid[0, 2])

    panel_label(ax_a, "a")
    ax_a.set_title("Tree-canopy simplifications", pad=8)
    ax_a.set_axis_off()
    modes = ["single", "cross2", "face18", "face48"]
    labels = ["Single\nellipse", "Crossed\nellipses", "18-face\nellipsoid", "48-face\nellipsoid"]
    for i, (mode, label) in enumerate(zip(modes, labels)):
        x = 0.9 + i * 1.55
        draw_canopy_icon(ax_a, mode, x, 1.1, 0.72)
        ax_a.text(x, 0.05, label, ha="center", va="bottom", fontsize=10.1, linespacing=1.05)
    ax_a.set_xlim(0.1, 6.15)
    ax_a.set_ylim(-0.05, 2.1)

    panel_label(ax_b, "b")
    ax_b.set_title("Peak-day cooling response", pad=8)
    plot_data = same_tau[same_tau["mode"] != "baseline"].copy()
    mode_order = ["single", "cross2", "face18", "face48"]
    label_map = {"single": "Single", "cross2": "Crossed", "face18": "18-face", "face48": "48-face"}
    plot_data["mode"] = pd.Categorical(plot_data["mode"], mode_order, ordered=True)
    plot_data = plot_data.sort_values("mode")
    x = np.arange(len(plot_data))
    width = 0.36
    ax_b.bar(x - width / 2, -plot_data["day_cooling_kwh_pct_change"], width, color=COLORS["blue"], label="Daily cooling")
    ax_b.bar(x + width / 2, -plot_data["peak_cooling_kw_equiv_pct_change"], width, color=COLORS["gold"], label="Peak cooling")
    ax_b.set_xticks(x)
    ax_b.set_xticklabels([label_map[m] for m in plot_data["mode"].astype(str)], rotation=24, ha="right")
    ax_b.set_ylabel("Reduction relative to no trees (%)")
    ax_b.grid(axis="y", color=COLORS["light_gray"], lw=0.6)
    ax_b.legend(loc="upper left", handlelength=1.1)

    panel_label(ax_c, "c")
    ax_c.set_title("Runtime cost", pad=8)
    ax_c.bar(x, plot_data["runtime_sec"], color=[COLORS["light_blue"], COLORS["light_green"], COLORS["light_gold"], COLORS["light_red"]], edgecolor=COLORS["black"], lw=0.7)
    ax_c.set_yscale("log")
    ax_c.set_xticks(x)
    ax_c.set_xticklabels([label_map[m] for m in plot_data["mode"].astype(str)], rotation=24, ha="right")
    ax_c.set_ylabel("Runtime for one-day test (s, log)")
    ax_c.grid(axis="y", color=COLORS["light_gray"], lw=0.6, which="both")
    for xi, value in zip(x, plot_data["runtime_sec"]):
        ax_c.text(xi, value * 1.18, f"{value:.1f}", ha="center", va="bottom", fontsize=9.0)

    save_figure(fig, "nature_manuscript_canopy_sensitivity")
    plt.close(fig)

    source = plot_data[
        [
            "mode",
            "label",
            "day_total_window_solar_kwh_pct_change",
            "day_cooling_kwh_pct_change",
            "peak_cooling_kw_equiv_pct_change",
            "runtime_sec",
        ]
    ].copy()
    source.to_csv(TABLE_DIR / "manuscript_canopy_sensitivity_source.csv", index=False, encoding="utf-8-sig")


def regression_line(ax: plt.Axes, x: np.ndarray, y: np.ndarray, color: str) -> float:
    mask = np.isfinite(x) & np.isfinite(y)
    x = x[mask]
    y = y[mask]
    r = float(np.corrcoef(x, y)[0, 1]) if len(x) > 1 else np.nan
    coef = np.polyfit(x, y, 1)
    xp = np.linspace(x.min(), x.max(), 80)
    ax.plot(xp, coef[0] * xp + coef[1], color=color, lw=1.4)
    return r


def draw_energy_hypergraph(all_results: pd.DataFrame, layouts: pd.DataFrame, hyper: pd.DataFrame) -> None:
    merged = all_results.merge(
        layouts[
            [
                "layout_id",
                "orientation_pattern",
                "distance_pattern",
                "n_corner",
                "facade_entropy",
                "distance_entropy",
            ]
        ],
        on="layout_id",
        how="left",
    )
    veg = merged[merged["sample_type"] != "baseline"].copy()
    veg["total_reduction"] = -veg["annual_total_hvac_kwh_pct_change"]
    veg["cooling_reduction"] = -veg["annual_cooling_kwh_pct_change"]
    veg["peak_reduction"] = -veg["peak_cooling_kw_pct_change"]
    veg["heating_penalty"] = veg["annual_heating_kwh_pct_change"]

    fig = plt.figure(figsize=(230 / 25.4, 220 / 25.4), dpi=300)
    grid = fig.add_gridspec(2, 3, left=0.065, right=0.985, top=0.94, bottom=0.09, wspace=0.34, hspace=0.45)
    ax_a = fig.add_subplot(grid[0, 0])
    ax_b = fig.add_subplot(grid[0, 1])
    ax_c = fig.add_subplot(grid[0, 2])
    ax_d = fig.add_subplot(grid[1, 0])
    ax_e = fig.add_subplot(grid[1, 1])
    ax_f = fig.add_subplot(grid[1, 2])

    rng = np.random.default_rng(42)
    panel_label(ax_a, "a")
    ax_a.set_title("Tree-count response", pad=8)
    positions = np.arange(4)
    n_order = [4, 8, 12, 16]
    data_by_n = [veg.loc[veg["N_tree"] == n, "total_reduction"].to_numpy() for n in n_order]
    bp = ax_a.boxplot(data_by_n, positions=positions, widths=0.52, patch_artist=True, showfliers=False)
    for patch, n in zip(bp["boxes"], n_order):
        patch.set(facecolor=N_COLORS[n], alpha=0.28, edgecolor=N_COLORS[n], lw=1.0)
    for part in ["whiskers", "caps", "medians"]:
        for item in bp[part]:
            item.set(color=COLORS["black"], lw=0.8)
    for i, n in enumerate(n_order):
        vals = veg.loc[veg["N_tree"] == n, "total_reduction"].to_numpy()
        ax_a.scatter(i + rng.normal(0, 0.055, len(vals)), vals, s=10, color=N_COLORS[n], alpha=0.38, edgecolor="none")
    ax_a.set_xticks(positions)
    ax_a.set_xticklabels([str(n) for n in n_order])
    ax_a.set_xlabel("Number of trees")
    ax_a.set_ylabel("Total-HVAC reduction (%)")
    ax_a.grid(axis="y", color=COLORS["light_gray"], lw=0.6)

    panel_label(ax_b, "b")
    ax_b.set_title("Cooling-heating trade-off", pad=8)
    for n in n_order:
        d = veg[veg["N_tree"] == n]
        ax_b.scatter(d["cooling_reduction"], d["heating_penalty"], s=20, color=N_COLORS[n], alpha=0.52, edgecolor="white", linewidth=0.25, label=f"N={n}")
    ax_b.set_xlabel("Annual cooling reduction (%)")
    ax_b.set_ylabel("Heating-energy increase (%)")
    ax_b.grid(color=COLORS["light_gray"], lw=0.55)
    ax_b.legend(loc="upper left", ncol=2, handletextpad=0.2, columnspacing=0.8)

    panel_label(ax_c, "c")
    ax_c.set_title("Stratum median reduction", pad=8)
    random_only = veg[veg["sample_type"] == "random_stratified"].copy()
    heat = (
        random_only.pivot_table(
            index="orientation_pattern",
            columns="distance_pattern",
            values="total_reduction",
            aggfunc="median",
        )
        .reindex(ORIENTATION_ORDER)[DISTANCE_ORDER]
    )
    im = ax_c.imshow(heat.to_numpy(), cmap="YlGnBu", vmin=0.7, vmax=4.3, aspect="auto")
    ax_c.set_xticks(np.arange(len(DISTANCE_ORDER)))
    ax_c.set_xticklabels([DISTANCE_LABELS[d] for d in DISTANCE_ORDER])
    ax_c.set_yticks(np.arange(len(ORIENTATION_ORDER)))
    ax_c.set_yticklabels([ORIENTATION_LABELS[o] for o in ORIENTATION_ORDER])
    for i, o in enumerate(ORIENTATION_ORDER):
        for j, d in enumerate(DISTANCE_ORDER):
            val = heat.loc[o, d]
            ax_c.text(j, i, f"{val:.2f}", ha="center", va="center", fontsize=8.8, color="black")
    ax_c.tick_params(length=0)
    for spine in ax_c.spines.values():
        spine.set_visible(False)
    cbar = fig.colorbar(im, ax=ax_c, fraction=0.046, pad=0.02)
    cbar.set_label("%", labelpad=2)
    cbar.ax.tick_params(labelsize=8.4)

    hyper_veg = hyper[hyper["N_tree"] > 0].copy()
    scatter_specs = [
        (ax_d, "d", "total_weight", -hyper_veg["annual_total_hvac_kwh_pct_change"], "Total hypergraph weight", "Total-HVAC reduction (%)", COLORS["teal"]),
        (ax_e, "e", "weight_time_cooling_daytime", -hyper_veg["annual_cooling_kwh_pct_change"], "Cooling-time weight", "Cooling-energy reduction (%)", COLORS["blue"]),
        (ax_f, "f", "weight_time_winter_sunny_hours", hyper_veg["annual_heating_kwh_pct_change"], "Winter-sunny weight", "Heating-energy increase (%)", COLORS["red"]),
    ]
    for ax, label, xcol, yvals, xlabel, ylabel, line_color in scatter_specs:
        panel_label(ax, label)
        title = {
            "d": "Overall shading-weight link",
            "e": "Cooling-season link",
            "f": "Winter penalty link",
        }[label]
        ax.set_title(title, pad=8)
        for n in n_order:
            d = hyper_veg[hyper_veg["N_tree"] == n]
            y = {
                "d": -d["annual_total_hvac_kwh_pct_change"],
                "e": -d["annual_cooling_kwh_pct_change"],
                "f": d["annual_heating_kwh_pct_change"],
            }[label]
            ax.scatter(d[xcol], y, s=18, color=N_COLORS[n], alpha=0.45, edgecolor="white", linewidth=0.25)
        xvals = hyper_veg[xcol].to_numpy(dtype=float)
        r = regression_line(ax, xvals, np.asarray(yvals, dtype=float), line_color)
        ax.text(0.05, 0.93, f"Pearson r = {r:.2f}", transform=ax.transAxes, ha="left", va="top", fontsize=10.2)
        ax.set_xlabel(xlabel)
        ax.set_ylabel(ylabel)
        ax.grid(color=COLORS["light_gray"], lw=0.55)

    save_figure(fig, "nature_manuscript_energy_hypergraph")
    plt.close(fig)

    TABLE_DIR.mkdir(parents=True, exist_ok=True)
    veg[
        [
            "layout_id",
            "sample_type",
            "N_tree",
            "orientation_pattern",
            "distance_pattern",
            "total_reduction",
            "cooling_reduction",
            "peak_reduction",
            "heating_penalty",
        ]
    ].to_csv(TABLE_DIR / "manuscript_energy_response_source.csv", index=False, encoding="utf-8-sig")


def write_notes() -> None:
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    lines = [
        "# Manuscript Nature-style figure package",
        "",
        "Generated figures:",
        "",
        "- nature_manuscript_method_setup: workflow, candidate positions, sampling design, and hypergraph schematic.",
        "- nature_manuscript_canopy_sensitivity: canopy simplification icons and one-day same-transmittance sensitivity.",
        "- nature_manuscript_energy_hypergraph: EnergyPlus sample trends and hypergraph-weight sanity links.",
        "",
        "All panels are rendered from project source tables, with large fonts for Word insertion.",
    ]
    (REPORT_DIR / "manuscript_nature_figure_package_notes.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    apply_style()
    candidate_positions = pd.read_csv(DATA_DIR / "processed" / "candidate_positions.csv")
    layouts = pd.read_csv(DATA_DIR / "processed" / "layout_samples.csv")
    all_results = pd.read_csv(TABLE_DIR / "eplus_results_all_samples.csv")
    same_tau = pd.read_csv(TABLE_DIR / "same_tau_peak_day_summary_L0016.csv")
    hyper = pd.read_csv(DATA_DIR / "hypergraph" / "layout_hyperedge_summary.csv")

    draw_method_setup(candidate_positions, layouts)
    draw_canopy_sensitivity(same_tau)
    draw_energy_hypergraph(all_results, layouts, hyper)
    write_notes()
    print("Wrote manuscript Nature-style figures to", FIG_DIR)


if __name__ == "__main__":
    main()
