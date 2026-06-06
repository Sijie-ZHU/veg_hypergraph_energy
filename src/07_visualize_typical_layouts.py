"""Create a multi-panel overview of all typical vegetation layouts.

Outputs:
- outputs/figures/typical_layouts_overview.png
- outputs/figures/typical_layouts_overview.pdf
"""

from __future__ import annotations

import csv
import math
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Circle, Rectangle


PROJECT_ROOT = Path(__file__).resolve().parents[1]
CANDIDATES_CSV = PROJECT_ROOT / "data" / "processed" / "candidate_positions.csv"
LAYOUTS_CSV = PROJECT_ROOT / "data" / "processed" / "layout_samples.csv"
FIG_DIR = PROJECT_ROOT / "outputs" / "figures"

BUILDING_X_MIN = 0.0
BUILDING_X_MAX = 49.911
BUILDING_Y_MIN = 0.0
BUILDING_Y_MAX = 33.274
CROWN_RADIUS_M = 3.0

SHORT_LAYOUT_NAMES = {
    "south_near_row_4": "South near row",
    "south_far_row_4": "South far row",
    "west_near_row_4": "West near row",
    "west_far_row_4": "West far row",
    "east_near_row_4": "East near row",
    "east_far_row_4": "East far row",
    "south_near_row_8": "South near row",
    "south_far_row_8": "South far row",
    "north_near_row_4": "North near row",
    "north_near_row_8": "North near row",
    "north_far_row_8": "North far row",
    "west_near_row_5": "West near row",
    "east_near_row_5": "East near row",
    "south_west_near_8": "South-west near",
    "south_east_near_8": "South-east near",
    "east_west_near_8": "East-west near",
    "balanced_near_12": "Balanced near",
    "balanced_far_12": "Balanced far",
    "balanced_mixed_12": "Balanced mixed",
    "near_ring_12": "Near ring",
    "far_ring_12": "Far ring",
    "south_corners_4": "South corners",
    "all_corners_8": "All corners",
    "clustered_southwest_8": "South-west cluster",
    "clustered_southeast_8": "South-east cluster",
    "intermittent_south_4": "Intermittent south",
    "intermittent_west_4": "Intermittent west",
    "south_limited_8": "South-limited",
    "winter_preserving_8": "Winter-preserving",
    "cooling_aggressive_16": "Cooling aggressive",
    "west_dominant_12": "West dominant",
    "south_moderate_west_12": "South + west",
    "south_corner_near_4": "South corners near",
    "south_corner_far_4": "South corners far",
    "north_corner_near_4": "North corners near",
    "north_corner_far_4": "North corners far",
    "corner_augmented_near_8": "Corner augmented near",
    "corner_augmented_far_8": "Corner augmented far",
    "corner_east_west_8": "Corner east-west",
    "corner_southwest_8": "South-west corners",
    "corner_southeast_8": "South-east corners",
}


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def selected_position_ids(layout: dict[str, str], position_ids: list[str]) -> list[str]:
    return [pid for pid in position_ids if layout.get(f"z_{pid}", "0") == "1"]


def draw_building(ax) -> None:
    ax.add_patch(
        Rectangle(
            (BUILDING_X_MIN, BUILDING_Y_MIN),
            BUILDING_X_MAX - BUILDING_X_MIN,
            BUILDING_Y_MAX - BUILDING_Y_MIN,
            facecolor="#f3f5f6",
            edgecolor="#111111",
            linewidth=0.85,
            zorder=1,
        )
    )
    ax.plot([BUILDING_X_MIN, BUILDING_X_MAX], [BUILDING_Y_MIN, BUILDING_Y_MIN], color="#111111", linewidth=0.95)
    ax.plot([BUILDING_X_MIN, BUILDING_X_MAX], [BUILDING_Y_MAX, BUILDING_Y_MAX], color="#111111", linewidth=0.95)
    ax.plot([BUILDING_X_MIN, BUILDING_X_MIN], [BUILDING_Y_MIN, BUILDING_Y_MAX], color="#111111", linewidth=0.95)
    ax.plot([BUILDING_X_MAX, BUILDING_X_MAX], [BUILDING_Y_MIN, BUILDING_Y_MAX], color="#111111", linewidth=0.95)


def draw_layout(
    ax,
    layout: dict[str, str],
    candidates: list[dict[str, str]],
    candidates_by_id: dict[str, dict[str, str]],
    facade_colors: dict[str, str],
) -> None:
    position_ids = [candidate["position_id"] for candidate in candidates]
    selected_ids = selected_position_ids(layout, position_ids)
    selected_set = set(selected_ids)

    draw_building(ax)

    ax.scatter(
        [float(candidate["x"]) for candidate in candidates],
        [float(candidate["y"]) for candidate in candidates],
        s=18.0,
        color="#b9c0c7",
        alpha=0.55,
        linewidth=0,
        zorder=2,
    )

    for pid in selected_ids:
        candidate = candidates_by_id[pid]
        x = float(candidate["x"])
        y = float(candidate["y"])
        facade = candidate["facade"]
        color = facade_colors[facade]
        ax.add_patch(
            Circle(
                (x, y),
                radius=CROWN_RADIUS_M,
                facecolor=color,
                edgecolor=color,
                linewidth=0.6,
                alpha=0.16,
                zorder=3,
            )
        )
        ax.scatter(
            [x],
            [y],
            s=75,
            color=color,
            edgecolor="white",
            linewidth=0.85,
            zorder=4,
        )

    name = SHORT_LAYOUT_NAMES.get(layout["layout_name"], layout["layout_name"].replace("_", " ").title())
    title = f"{layout['layout_id']}   N={layout['N_tree']}\n{name}"
    ax.set_title(title, fontsize=44.0, pad=18.0, linespacing=0.92)
    ax.set_xlim(BUILDING_X_MIN - 13.0, BUILDING_X_MAX + 13.0)
    ax.set_ylim(BUILDING_Y_MIN - 13.0, BUILDING_Y_MAX + 13.0)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_linewidth(1.0)
        spine.set_color("#d0d0d0")


def plot_typical_layouts() -> tuple[Path, Path]:
    candidates = read_csv(CANDIDATES_CSV)
    layouts = [row for row in read_csv(LAYOUTS_CSV) if row["sample_type"] == "typical"]
    if not layouts:
        raise ValueError("No typical layouts found")

    candidates_by_id = {candidate["position_id"]: candidate for candidate in candidates}
    facade_colors = {
        "South": "#0072B2",
        "East": "#009E73",
        "West": "#D55E00",
        "North": "#8064A2",
        "Corner": "#C47F2E",
    }

    n_cols = 6
    n_rows = math.ceil(len(layouts) / n_cols)
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(48.0, 7.5 * n_rows), dpi=200)
    flat_axes = list(axes.ravel())
    for ax, layout in zip(flat_axes, layouts):
        draw_layout(ax, layout, candidates, candidates_by_id, facade_colors)
    for ax in flat_axes[len(layouts) :]:
        ax.axis("off")

    legend_handles = [
        Line2D([0], [0], marker="o", color="none", markerfacecolor="#b9c0c7", markeredgewidth=0, markersize=14, label="Candidate position"),
        Line2D([0], [0], marker="o", color="none", markerfacecolor=facade_colors["South"], markeredgecolor="white", markersize=18, label="Selected south tree"),
        Line2D([0], [0], marker="o", color="none", markerfacecolor=facade_colors["East"], markeredgecolor="white", markersize=18, label="Selected east tree"),
        Line2D([0], [0], marker="o", color="none", markerfacecolor=facade_colors["West"], markeredgecolor="white", markersize=18, label="Selected west tree"),
        Line2D([0], [0], marker="o", color="none", markerfacecolor=facade_colors["North"], markeredgecolor="white", markersize=18, label="Selected north tree"),
        Line2D([0], [0], marker="o", color="none", markerfacecolor=facade_colors["Corner"], markeredgecolor="white", markersize=18, label="Selected corner tree"),
    ]
    fig.legend(
        handles=legend_handles,
        loc="lower center",
        ncol=6,
        frameon=False,
        fontsize=48.0,
        bbox_to_anchor=(0.5, 0.012),
        handletextpad=0.55,
        columnspacing=0.8,
    )
    fig.supxlabel("Plan-view layout; translucent disks indicate 6 m crown diameter", fontsize=52.0, y=0.044)
    fig.tight_layout(rect=(0.018, 0.06, 0.982, 0.988), h_pad=4.0, w_pad=2.2)

    FIG_DIR.mkdir(parents=True, exist_ok=True)
    output_png = FIG_DIR / "typical_layouts_overview.png"
    output_pdf = FIG_DIR / "typical_layouts_overview.pdf"
    fig.savefig(output_png, bbox_inches="tight")
    fig.savefig(output_pdf, bbox_inches="tight")
    plt.close(fig)
    return output_png, output_pdf


def main() -> None:
    output_png, output_pdf = plot_typical_layouts()
    print(f"Wrote typical-layout overview PNG to: {output_png}")
    print(f"Wrote typical-layout overview PDF to: {output_pdf}")


if __name__ == "__main__":
    main()
