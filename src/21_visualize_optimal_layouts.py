"""Visualize optimal vegetation layouts from the full EnergyPlus sample set.

Outputs:
- outputs/figures/optimal_layouts_plan_comparison.png
- outputs/figures/optimal_layouts_plan_comparison.pdf
"""

from __future__ import annotations

import csv
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Circle, Rectangle


PROJECT_ROOT = Path(__file__).resolve().parents[1]
CANDIDATES_CSV = PROJECT_ROOT / "data" / "processed" / "candidate_positions.csv"
LAYOUTS_CSV = PROJECT_ROOT / "data" / "processed" / "layout_samples.csv"
RESULTS_CSV = PROJECT_ROOT / "outputs" / "tables" / "eplus_results_all_samples.csv"
FIG_DIR = PROJECT_ROOT / "outputs" / "figures"

BUILDING_X_MIN = 0.0
BUILDING_X_MAX = 49.911
BUILDING_Y_MIN = 0.0
BUILDING_Y_MAX = 33.274
CROWN_RADIUS_M = 3.0

FACADE_COLORS = {
    "South": "#0072B2",
    "East": "#009E73",
    "West": "#D55E5A",
    "North": "#8064A2",
    "Corner": "#C47F2E",
}


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def selected_position_ids(layout: dict[str, str], position_ids: list[str]) -> list[str]:
    return [pid for pid in position_ids if layout.get(f"z_{pid}", "0") == "1"]


def metric_value(row: dict[str, str], field: str) -> float:
    return float(row[field])


def find_optimal_results(results: list[dict[str, str]]) -> list[tuple[str, str, dict[str, str]]]:
    nonbaseline = [row for row in results if row["layout_id"] != "L0000"]
    total_best = min(nonbaseline, key=lambda row: metric_value(row, "annual_total_hvac_kwh_pct_change"))
    peak_best = min(nonbaseline, key=lambda row: metric_value(row, "peak_cooling_kw_pct_change"))
    return [
        ("Annual total HVAC optimum", "annual_total_hvac_kwh_pct_change", total_best),
        ("Peak cooling load optimum", "peak_cooling_kw_pct_change", peak_best),
    ]


def draw_building(ax) -> None:
    ax.add_patch(
        Rectangle(
            (BUILDING_X_MIN, BUILDING_Y_MIN),
            BUILDING_X_MAX - BUILDING_X_MIN,
            BUILDING_Y_MAX - BUILDING_Y_MIN,
            facecolor="#f3f5f6",
            edgecolor="#111111",
            linewidth=1.2,
            zorder=1,
        )
    )
    # Perimeter-zone guides, matching the simplified floor-zone geometry.
    inset = 4.55
    ax.add_patch(
        Rectangle(
            (BUILDING_X_MIN + inset, BUILDING_Y_MIN + inset),
            BUILDING_X_MAX - BUILDING_X_MIN - 2.0 * inset,
            BUILDING_Y_MAX - BUILDING_Y_MIN - 2.0 * inset,
            facecolor="none",
            edgecolor="#6b7280",
            linewidth=0.8,
            zorder=2,
        )
    )


def draw_scale_bar(ax) -> None:
    x0 = BUILDING_X_MIN + 2.0
    y0 = BUILDING_Y_MAX + 2.05
    length = 10.0
    ax.plot([x0, x0 + length], [y0, y0], color="#111111", linewidth=1.2, zorder=10)
    ax.plot([x0, x0], [y0 - 0.25, y0 + 0.25], color="#111111", linewidth=1.2, zorder=10)
    ax.plot([x0 + length, x0 + length], [y0 - 0.25, y0 + 0.25], color="#111111", linewidth=1.2, zorder=10)
    ax.text(x0 + length / 2.0, y0 + 0.55, "10 m", ha="center", va="bottom", fontsize=11.5, color="#111111")


def format_layout_name(name: str) -> str:
    return name.replace("_", " ")


def draw_layout(
    ax,
    title: str,
    metric_field: str,
    result: dict[str, str],
    layout: dict[str, str],
    candidates: list[dict[str, str]],
    candidates_by_id: dict[str, dict[str, str]],
) -> None:
    position_ids = [candidate["position_id"] for candidate in candidates]
    selected_ids = selected_position_ids(layout, position_ids)

    draw_building(ax)

    ax.scatter(
        [float(candidate["x"]) for candidate in candidates],
        [float(candidate["y"]) for candidate in candidates],
        s=22,
        color="#c3c8cf",
        alpha=0.58,
        linewidth=0,
        zorder=3,
    )

    for pid in selected_ids:
        candidate = candidates_by_id[pid]
        x = float(candidate["x"])
        y = float(candidate["y"])
        facade = candidate["facade"]
        color = FACADE_COLORS[facade]
        ax.add_patch(
            Circle(
                (x, y),
                radius=CROWN_RADIUS_M,
                facecolor=color,
                edgecolor=color,
                linewidth=0.75,
                alpha=0.18,
                zorder=4,
            )
        )
        ax.scatter([x], [y], s=92, color=color, edgecolor="white", linewidth=1.0, zorder=5)
        ax.text(
            x + 0.45,
            y + 0.55,
            pid,
            ha="left",
            va="bottom",
            fontsize=9.0,
            color="#111827",
            bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.78, "pad": 0.45},
            zorder=6,
        )

    draw_scale_bar(ax)

    cooling = metric_value(result, "annual_cooling_kwh_pct_change")
    heating = metric_value(result, "annual_heating_kwh_pct_change")
    total = metric_value(result, "annual_total_hvac_kwh_pct_change")
    peak = metric_value(result, "peak_cooling_kw_pct_change")
    highlighted = metric_value(result, metric_field)

    ax.set_title(
        f"{title}\n{result['layout_id']} | {format_layout_name(result['layout_name'])} | N={result['N_tree']}",
        fontsize=15.5,
        fontweight="bold",
        loc="left",
        pad=12.0,
    )
    ax.text(
        0.5,
        -0.075,
        (
            f"Target change: {highlighted:+.2f}%\n"
            f"Cooling {cooling:+.2f}% | Heating {heating:+.2f}%\n"
            f"Total HVAC {total:+.2f}% | Peak cooling {peak:+.2f}%"
        ),
        transform=ax.transAxes,
        ha="center",
        va="top",
        fontsize=11.8,
        color="#111827",
        linespacing=1.25,
        bbox={"facecolor": "white", "edgecolor": "#d1d5db", "alpha": 0.94, "pad": 5.0},
        clip_on=False,
        zorder=20,
    )

    ax.set_xlim(BUILDING_X_MIN - 13.2, BUILDING_X_MAX + 13.2)
    ax.set_ylim(BUILDING_Y_MIN - 13.2, BUILDING_Y_MAX + 17.0)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_linewidth(0.9)
        spine.set_color("#d1d5db")


def plot_optimal_layouts() -> tuple[Path, Path]:
    candidates = read_csv(CANDIDATES_CSV)
    candidates_by_id = {candidate["position_id"]: candidate for candidate in candidates}
    layouts_by_id = {layout["layout_id"]: layout for layout in read_csv(LAYOUTS_CSV)}
    results = read_csv(RESULTS_CSV)
    optimal = find_optimal_results(results)

    fig, axes = plt.subplots(1, 2, figsize=(14.5, 7.1), dpi=300)
    for ax, (title, metric_field, result) in zip(axes, optimal):
        draw_layout(
            ax=ax,
            title=title,
            metric_field=metric_field,
            result=result,
            layout=layouts_by_id[result["layout_id"]],
            candidates=candidates,
            candidates_by_id=candidates_by_id,
        )

    legend_handles = [
        Line2D([0], [0], marker="o", color="none", markerfacecolor="#c3c8cf", markeredgewidth=0, markersize=7, label="Candidate position"),
        Line2D([0], [0], marker="o", color="none", markerfacecolor=FACADE_COLORS["South"], markeredgecolor="white", markersize=9, label="Selected south tree"),
        Line2D([0], [0], marker="o", color="none", markerfacecolor=FACADE_COLORS["East"], markeredgecolor="white", markersize=9, label="Selected east tree"),
        Line2D([0], [0], marker="o", color="none", markerfacecolor=FACADE_COLORS["West"], markeredgecolor="white", markersize=9, label="Selected west tree"),
        Line2D([0], [0], marker="o", color="none", markerfacecolor=FACADE_COLORS["North"], markeredgecolor="white", markersize=9, label="Selected north tree"),
        Line2D([0], [0], marker="o", color="none", markerfacecolor=FACADE_COLORS["Corner"], markeredgecolor="white", markersize=9, label="Selected corner tree"),
    ]
    fig.legend(
        handles=legend_handles,
        loc="lower center",
        ncol=6,
        frameon=False,
        fontsize=11.6,
        bbox_to_anchor=(0.5, 0.006),
        handletextpad=0.55,
        columnspacing=1.15,
    )
    fig.tight_layout(rect=(0.01, 0.118, 0.99, 1.0), w_pad=2.1)

    FIG_DIR.mkdir(parents=True, exist_ok=True)
    png = FIG_DIR / "optimal_layouts_plan_comparison.png"
    pdf = FIG_DIR / "optimal_layouts_plan_comparison.pdf"
    fig.savefig(png, bbox_inches="tight")
    fig.savefig(pdf, bbox_inches="tight")
    plt.close(fig)
    return png, pdf


def main() -> None:
    png, pdf = plot_optimal_layouts()
    print(f"Wrote optimal layout plan PNG to: {png}")
    print(f"Wrote optimal layout plan PDF to: {pdf}")


if __name__ == "__main__":
    main()
