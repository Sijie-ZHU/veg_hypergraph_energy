"""Create publication-style figures for optimization EnergyPlus verification.

Outputs:
- outputs/figures/nature_optimization_verification.png/pdf/svg/tiff
- outputs/figures/nature_optimization_verified_layouts.png/pdf/svg/tiff
- outputs/tables/optimization_verification_scatter_source.csv
- outputs/tables/optimization_key_verified_layouts.csv
"""

from __future__ import annotations

import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Circle, Polygon, Rectangle


PROJECT_ROOT = Path(__file__).resolve().parents[1]
CANDIDATES_CSV = PROJECT_ROOT / "data" / "processed" / "candidate_positions.csv"
RESULTS_CSV = PROJECT_ROOT / "outputs" / "tables" / "eplus_results_optimization_representatives.csv"
ZONE_RESULTS_CSV = PROJECT_ROOT / "outputs" / "tables" / "eplus_zone_results_optimization_representatives.csv"
COMPARISON_CSV = PROJECT_ROOT / "outputs" / "tables" / "optimization_representative_prediction_vs_eplus.csv"
TABLE_DIR = PROJECT_ROOT / "outputs" / "tables"
FIG_DIR = PROJECT_ROOT / "outputs" / "figures"

BUILDING_X_MIN = 0.0
BUILDING_X_MAX = 49.911
BUILDING_Y_MIN = 0.0
BUILDING_Y_MAX = 33.274
CROWN_RADIUS_M = 3.0

KEY_ROLE_ORDER = [
    "Total optimum",
    "Peak optimum",
    "Cost-balanced",
    "Heating-preserving",
    "Low-tree efficient",
    "Peak/tree efficient",
]

TARGET_INFO = [
    ("annual_cooling_kwh_pct_change", "pred_annual_cooling_kwh_pct_change", "Cooling", "#6A8BB8"),
    ("annual_heating_kwh_pct_change", "pred_annual_heating_kwh_pct_change", "Heating", "#D8C67A"),
    ("annual_total_hvac_kwh_pct_change", "pred_annual_total_hvac_kwh_pct_change", "Total HVAC", "#70A88F"),
    ("peak_cooling_kw_pct_change", "pred_peak_cooling_kw_pct_change", "Peak cooling", "#B9828A"),
]

TREE_COLORS = {
    "South": "#6A8BB8",
    "East": "#70A88F",
    "West": "#B9828A",
    "North": "#9B8AB5",
    "Corner": "#C99A59",
}

N_COLORS = {
    4: "#6A8BB8",
    8: "#70A88F",
    12: "#D8C67A",
    16: "#B9828A",
}


def soft_response_cmap() -> LinearSegmentedColormap:
    return LinearSegmentedColormap.from_list(
        "soft_response_green",
        ["#F8FBF6", "#E1F0DD", "#B9DDB5", "#76B67A", "#3B8D59", "#155F3F"],
    )


def configure_style() -> None:
    plt.rcParams.update(
        {
            "figure.dpi": 300,
            "savefig.dpi": 300,
            "font.family": "Arial",
            "font.sans-serif": ["Arial", "DejaVu Sans", "sans-serif"],
            "svg.fonttype": "none",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "font.size": 7.2,
            "axes.titlesize": 8.4,
            "axes.labelsize": 7.7,
            "xtick.labelsize": 6.7,
            "ytick.labelsize": 6.7,
            "legend.fontsize": 6.7,
            "axes.spines.right": False,
            "axes.spines.top": False,
            "axes.linewidth": 0.7,
            "xtick.major.width": 0.7,
            "ytick.major.width": 0.7,
            "xtick.major.size": 3,
            "ytick.major.size": 3,
            "axes.grid": True,
            "grid.color": "#e6e6e6",
            "grid.linewidth": 0.45,
        }
    )


def configure_layout_style() -> None:
    plt.rcParams.update(
        {
            "figure.dpi": 300,
            "savefig.dpi": 300,
            "font.family": "Arial",
            "font.sans-serif": ["Arial", "DejaVu Sans", "sans-serif"],
            "svg.fonttype": "none",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "font.size": 10.5,
            "axes.titlesize": 12.5,
            "axes.labelsize": 10.5,
            "xtick.labelsize": 9.5,
            "ytick.labelsize": 9.5,
            "legend.fontsize": 10.2,
            "axes.spines.right": False,
            "axes.spines.top": False,
            "axes.linewidth": 0.9,
        }
    )


def read_csv_dicts(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def selected_positions(row: pd.Series) -> list[str]:
    value = str(row.get("selected_positions", ""))
    return [pid for pid in value.split(";") if pid]


def make_scatter_source(comparison: pd.DataFrame) -> pd.DataFrame:
    unique = comparison.drop_duplicates(subset=["layout_id"]).copy()
    rows = []
    for actual_col, pred_col, label, color in TARGET_INFO:
        for _, row in unique.iterrows():
            rows.append(
                {
                    "layout_id": row["layout_id"],
                    "layout_name": row["layout_name"],
                    "N_tree": int(row["N_tree"]),
                    "target": label,
                    "predicted_pct_change": float(row[pred_col]),
                    "eplus_pct_change": float(row[actual_col]),
                    "error_pct_point": float(row[actual_col] - row[pred_col]),
                    "abs_error_pct_point": abs(float(row[actual_col] - row[pred_col])),
                }
            )
    scatter = pd.DataFrame(rows)
    scatter.to_csv(TABLE_DIR / "optimization_verification_scatter_source.csv", index=False, encoding="utf-8-sig")
    return scatter


def choose_unique(candidate_ids: list[str], used: set[str]) -> str | None:
    for layout_id in candidate_ids:
        if layout_id not in used:
            used.add(layout_id)
            return layout_id
    return None


def key_layout_table(results: pd.DataFrame, comparison: pd.DataFrame) -> pd.DataFrame:
    unique_comp = comparison.drop_duplicates(subset=["layout_id"]).copy()
    result_ids = set(results["layout_id"])
    used: set[str] = set()
    role_to_id: list[dict[str, str]] = []

    total_candidates = results.sort_values("annual_total_hvac_kwh_pct_change")["layout_id"].tolist()
    peak_candidates = results.sort_values("peak_cooling_kw_pct_change")["layout_id"].tolist()
    heating_candidates = results.sort_values("annual_heating_kwh_pct_change")["layout_id"].tolist()
    low_tree = results[results["N_tree"] == results["N_tree"].min()].copy()
    low_tree["total_per_tree"] = low_tree["annual_total_hvac_kwh_pct_change"] / low_tree["N_tree"]
    low_tree["peak_per_tree"] = low_tree["peak_cooling_kw_pct_change"] / low_tree["N_tree"]

    cost_balanced = unique_comp[
        (unique_comp["representative_source"] == "cost_aware")
        & (unique_comp["representative_criterion"] == "balanced_with_tree_count")
        & (unique_comp["layout_id"].isin(result_ids))
    ]["layout_id"].tolist()

    selectors = [
        ("Total HVAC optimum", "Total optimum", total_candidates),
        ("Peak cooling optimum", "Peak optimum", peak_candidates),
        ("Cost-balanced solution", "Cost-balanced", cost_balanced + total_candidates),
        ("Heating-preserving solution", "Heating-preserving", heating_candidates),
        ("Low-tree efficient solution", "Low-tree efficient", low_tree.sort_values("total_per_tree")["layout_id"].tolist()),
        ("Peak-per-tree efficient solution", "Peak/tree efficient", low_tree.sort_values("peak_per_tree")["layout_id"].tolist()),
    ]
    for role, short_role, candidates_for_role in selectors:
        layout_id = choose_unique(candidates_for_role, used)
        if layout_id is not None:
            role_to_id.append({"role": role, "short_role": short_role, "layout_id": layout_id})

    key_rows = []
    for item in role_to_id:
        layout_id = item["layout_id"]
        result = results.loc[results["layout_id"] == layout_id].iloc[0].to_dict()
        comp = unique_comp.loc[unique_comp["layout_id"] == layout_id].iloc[0].to_dict()
        key_rows.append(
            {
                **item,
                "layout_name": result["layout_name"],
                "N_tree": int(result["N_tree"]),
                "annual_cooling_kwh_pct_change": result["annual_cooling_kwh_pct_change"],
                "annual_heating_kwh_pct_change": result["annual_heating_kwh_pct_change"],
                "annual_total_hvac_kwh_pct_change": result["annual_total_hvac_kwh_pct_change"],
                "peak_cooling_kw_pct_change": result["peak_cooling_kw_pct_change"],
                "pred_annual_total_hvac_kwh_pct_change": comp["pred_annual_total_hvac_kwh_pct_change"],
                "pred_peak_cooling_kw_pct_change": comp["pred_peak_cooling_kw_pct_change"],
                "selected_positions": comp["selected_positions"],
            }
        )
    table = pd.DataFrame(key_rows)
    table["role_order"] = table["short_role"].map({role: i for i, role in enumerate(KEY_ROLE_ORDER)})
    table = table.sort_values("role_order").drop(columns=["role_order"]).reset_index(drop=True)
    table.to_csv(TABLE_DIR / "optimization_key_verified_layouts.csv", index=False, encoding="utf-8-sig")
    return table


def label_key_layouts(ax, key_table: pd.DataFrame) -> None:
    offsets = {
        "Total optimum": (0.12, -0.28),
        "Peak optimum": (0.22, 0.28),
        "Cost-balanced": (-0.58, 0.52),
        "Heating-preserving": (-1.05, 0.12),
        "Low-tree efficient": (-0.92, -0.22),
        "Peak/tree efficient": (-0.82, 0.08),
    }
    for _, row in key_table.iterrows():
        x = float(row["annual_total_hvac_kwh_pct_change"])
        y = float(row["peak_cooling_kw_pct_change"])
        dx, dy = offsets.get(str(row["short_role"]), (0.08, 0.08))
        ax.annotate(
            row["short_role"],
            xy=(x, y),
            xytext=(x + dx, y + dy),
            fontsize=6.4,
            arrowprops={"arrowstyle": "-", "linewidth": 0.45, "color": "#555555"},
            bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.82, "pad": 0.5},
        )


def plot_verification_figure(results: pd.DataFrame, zones: pd.DataFrame, comparison: pd.DataFrame, key_table: pd.DataFrame) -> None:
    scatter = make_scatter_source(comparison)
    configure_style()
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(2, 2, figsize=(7.2, 6.15), constrained_layout=True)
    ax_a, ax_b, ax_c, ax_d = axes.ravel()

    # a. Prediction-vs-simulation scatter.
    for _, _, label, color in TARGET_INFO:
        sub = scatter[scatter["target"] == label]
        ax_a.scatter(
            sub["predicted_pct_change"],
            sub["eplus_pct_change"],
            s=22,
            color=color,
            alpha=0.88,
            edgecolors="white",
            linewidths=0.35,
            label=label,
        )
    lim_min = min(scatter["predicted_pct_change"].min(), scatter["eplus_pct_change"].min()) - 0.35
    lim_max = max(scatter["predicted_pct_change"].max(), scatter["eplus_pct_change"].max()) + 0.35
    ax_a.plot([lim_min, lim_max], [lim_min, lim_max], color="#222222", linewidth=0.8, linestyle="--")
    ax_a.set_xlim(lim_min, lim_max)
    ax_a.set_ylim(lim_min, lim_max)
    ax_a.set_xlabel("Surrogate prediction (%)")
    ax_a.set_ylabel("EnergyPlus verification (%)")
    ax_a.set_title("Prediction accuracy")
    ax_a.legend(frameon=False, loc="upper left", ncol=1, handletextpad=0.3)

    # b. Target-wise absolute error.
    error_rows = []
    for _, _, label, color in TARGET_INFO:
        sub = scatter[scatter["target"] == label]
        error_rows.append(
            {
                "target": label,
                "mae": sub["abs_error_pct_point"].mean(),
                "rmse": np.sqrt(np.mean(sub["error_pct_point"] ** 2)),
                "color": color,
            }
        )
    errors = pd.DataFrame(error_rows)
    x = np.arange(len(errors))
    ax_b.bar(x, errors["mae"], color=errors["color"], width=0.62, alpha=0.86, label="MAE")
    ax_b.scatter(x, errors["rmse"], color="#111111", s=16, zorder=4, label="RMSE")
    for xi, value in zip(x, errors["mae"]):
        ax_b.text(xi, value + 0.012, f"{value:.2f}", ha="center", va="bottom", fontsize=6.3)
    ax_b.set_xticks(x)
    ax_b.set_xticklabels(errors["target"], rotation=25, ha="right")
    ax_b.set_ylabel("Error (percentage points)")
    ax_b.set_title("Verification error")
    ax_b.legend(frameon=False, loc="upper left")

    # c. Verified objective space.
    for n_tree, group in results.groupby("N_tree"):
        ax_c.scatter(
            group["annual_total_hvac_kwh_pct_change"],
            group["peak_cooling_kw_pct_change"],
            s=32,
            color=N_COLORS.get(int(n_tree), "#888888"),
            edgecolors="white",
            linewidths=0.4,
            label=f"N={int(n_tree)}",
        )
    label_key_layouts(ax_c, key_table)
    ax_c.axhline(0, color="#999999", linewidth=0.5)
    ax_c.axvline(0, color="#999999", linewidth=0.5)
    ax_c.set_xlim(results["annual_total_hvac_kwh_pct_change"].min() - 0.8, 0.2)
    ax_c.set_ylim(results["peak_cooling_kw_pct_change"].min() - 0.6, 0.25)
    ax_c.set_xlabel("Verified total HVAC change (%)")
    ax_c.set_ylabel("Verified peak cooling change (%)")
    ax_c.set_title("Verified trade-off")
    ax_c.legend(frameon=False, loc="upper right", ncol=2, handletextpad=0.2, columnspacing=0.7)

    # d. Zone-level cooling response for key layouts.
    zone_order = [
        "PERIMETER_BOT_ZN_4",
        "PERIMETER_MID_ZN_4",
        "PERIMETER_TOP_ZN_4",
        "PERIMETER_BOT_ZN_2",
        "PERIMETER_MID_ZN_2",
        "PERIMETER_TOP_ZN_2",
        "PERIMETER_BOT_ZN_1",
        "PERIMETER_MID_ZN_1",
        "PERIMETER_TOP_ZN_1",
        "PERIMETER_BOT_ZN_3",
        "PERIMETER_MID_ZN_3",
        "PERIMETER_TOP_ZN_3",
    ]
    key_ids = key_table["layout_id"].tolist()
    heat = zones[zones["layout_id"].isin(key_ids)].copy()
    pivot = heat.pivot_table(index="zone", columns="layout_id", values="zone_cooling_kwh_pct_change", aggfunc="mean")
    pivot = pivot.reindex(zone_order)
    pivot = pivot[[layout_id for layout_id in key_ids if layout_id in pivot.columns]]
    im = ax_d.imshow(-pivot.to_numpy(dtype=float), cmap=soft_response_cmap(), vmin=0, vmax=20, aspect="auto")
    ax_d.set_xticks(np.arange(len(pivot.columns)))
    ax_d.set_xticklabels([key_table.set_index("layout_id").loc[col, "short_role"] for col in pivot.columns], rotation=25, ha="right")
    ax_d.set_yticks(np.arange(len(pivot.index)))
    ax_d.set_yticklabels([zone.replace("PERIMETER_", "").replace("_ZN_", " Z") for zone in pivot.index])
    ax_d.set_title("Zone cooling reduction")
    ax_d.grid(False)
    cbar = fig.colorbar(im, ax=ax_d, fraction=0.046, pad=0.02)
    cbar.set_label("Cooling reduction (%)", fontsize=6.6)
    cbar.ax.tick_params(labelsize=6.2)

    for label, ax in zip(["a", "b", "c", "d"], [ax_a, ax_b, ax_c, ax_d]):
        ax.text(-0.13, 1.06, label, transform=ax.transAxes, fontsize=10, fontweight="bold", va="bottom", ha="left")

    for ext in ["png", "pdf", "svg", "tiff"]:
        fig.savefig(FIG_DIR / f"nature_optimization_verification.{ext}", bbox_inches="tight")
    plt.close(fig)


def draw_building(ax) -> None:
    ax.add_patch(
        Rectangle(
            (BUILDING_X_MIN, BUILDING_Y_MIN),
            BUILDING_X_MAX - BUILDING_X_MIN,
            BUILDING_Y_MAX - BUILDING_Y_MIN,
            facecolor="#f4f6f7",
            edgecolor="#111111",
            linewidth=0.8,
            zorder=1,
        )
    )
    inset = 4.55
    core = Rectangle(
        (BUILDING_X_MIN + inset, BUILDING_Y_MIN + inset),
        BUILDING_X_MAX - BUILDING_X_MIN - 2.0 * inset,
        BUILDING_Y_MAX - BUILDING_Y_MIN - 2.0 * inset,
        facecolor="#efeaf8",
        edgecolor="#777777",
        linewidth=0.45,
        zorder=2,
        alpha=0.72,
    )
    ax.add_patch(core)

    # Simple perimeter-zone tinting to keep the plan interpretable.
    south = Polygon(
        [(0, 0), (49.911, 0), (45.361, 4.55), (4.55, 4.55)],
        closed=True,
        facecolor="#f8dde5",
        edgecolor="#777777",
        linewidth=0.35,
        alpha=0.55,
        zorder=2,
    )
    east = Polygon(
        [(49.911, 0), (49.911, 33.274), (45.361, 28.724), (45.361, 4.55)],
        closed=True,
        facecolor="#e0eee7",
        edgecolor="#777777",
        linewidth=0.35,
        alpha=0.55,
        zorder=2,
    )
    west = Polygon(
        [(0, 0), (4.55, 4.55), (4.55, 28.724), (0, 33.274)],
        closed=True,
        facecolor="#fff2c7",
        edgecolor="#777777",
        linewidth=0.35,
        alpha=0.55,
        zorder=2,
    )
    north = Polygon(
        [(0, 33.274), (4.55, 28.724), (45.361, 28.724), (49.911, 33.274)],
        closed=True,
        facecolor="#d9eef6",
        edgecolor="#777777",
        linewidth=0.35,
        alpha=0.55,
        zorder=2,
    )
    for patch in [south, east, west, north]:
        ax.add_patch(patch)


def draw_scale_bar(ax) -> None:
    x0 = BUILDING_X_MIN + 6.0
    y0 = BUILDING_Y_MAX - 2.35
    length = 10.0
    ax.plot([x0, x0 + length], [y0, y0], color="#111111", linewidth=1.05, zorder=10)
    ax.plot([x0, x0], [y0 - 0.22, y0 + 0.22], color="#111111", linewidth=1.05, zorder=10)
    ax.plot([x0 + length, x0 + length], [y0 - 0.22, y0 + 0.22], color="#111111", linewidth=1.05, zorder=10)
    ax.text(
        x0 + length / 2.0,
        y0 + 0.48,
        "10 m",
        ha="center",
        va="bottom",
        fontsize=10.4,
        color="#111111",
        bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.75, "pad": 0.3},
    )


def plot_layout_panel(ax, row: pd.Series, candidates: pd.DataFrame) -> None:
    draw_building(ax)
    ax.scatter(candidates["x"], candidates["y"], s=15, color="#c3c7cc", alpha=0.45, linewidth=0, zorder=3)
    selected = selected_positions(row)
    by_id = candidates.set_index("position_id")
    for pid in selected:
        candidate = by_id.loc[pid]
        x, y = float(candidate["x"]), float(candidate["y"])
        facade = str(candidate["facade"])
        color = TREE_COLORS.get(facade, "#666666")
        ax.add_patch(Circle((x, y), CROWN_RADIUS_M, facecolor=color, edgecolor=color, linewidth=0.6, alpha=0.16, zorder=4))
        ax.scatter([x], [y], s=42, color=color, edgecolor="white", linewidth=0.65, zorder=5)
    draw_scale_bar(ax)
    ax.set_title(
        (
            f"{row['short_role']} | {row['layout_id']} | N={int(row['N_tree'])}\n"
            f"Total {row['annual_total_hvac_kwh_pct_change']:+.2f}% | "
            f"Peak {row['peak_cooling_kw_pct_change']:+.2f}% | "
            f"Heat {row['annual_heating_kwh_pct_change']:+.2f}%"
        ),
        loc="left",
        fontsize=11.6,
        pad=7.0,
    )
    x_margin = CROWN_RADIUS_M + 2.0
    y_margin = CROWN_RADIUS_M + 2.0
    x_min = min(BUILDING_X_MIN, float(candidates["x"].min())) - x_margin
    x_max = max(BUILDING_X_MAX, float(candidates["x"].max())) + x_margin
    y_min = min(BUILDING_Y_MIN, float(candidates["y"].min())) - y_margin
    y_max = max(BUILDING_Y_MAX + 4.0, float(candidates["y"].max())) + y_margin
    ax.set_xlim(x_min, x_max)
    ax.set_ylim(y_min, y_max)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(False)


def plot_verified_layouts(key_table: pd.DataFrame) -> None:
    configure_layout_style()
    candidates = pd.read_csv(CANDIDATES_CSV)
    fig, axes = plt.subplots(2, 3, figsize=(12.0, 6.65), constrained_layout=True)
    fig.set_constrained_layout_pads(w_pad=0.08, h_pad=0.04, wspace=0.05, hspace=0.02)
    for ax, (_, row) in zip(axes.ravel(), key_table.iterrows()):
        plot_layout_panel(ax, row, candidates)

    handles = [
        Line2D([0], [0], marker="o", color="none", markerfacecolor="#c3c7cc", markeredgewidth=0, markersize=6.5, label="Candidate"),
        Line2D([0], [0], marker="o", color="none", markerfacecolor=TREE_COLORS["South"], markeredgecolor="white", markersize=7.2, label="South"),
        Line2D([0], [0], marker="o", color="none", markerfacecolor=TREE_COLORS["East"], markeredgecolor="white", markersize=7.2, label="East"),
        Line2D([0], [0], marker="o", color="none", markerfacecolor=TREE_COLORS["West"], markeredgecolor="white", markersize=7.2, label="West"),
        Line2D([0], [0], marker="o", color="none", markerfacecolor=TREE_COLORS["North"], markeredgecolor="white", markersize=7.2, label="North"),
        Line2D([0], [0], marker="o", color="none", markerfacecolor=TREE_COLORS["Corner"], markeredgecolor="white", markersize=7.2, label="Corner"),
    ]
    fig.legend(handles=handles, loc="lower center", ncol=6, frameon=False, bbox_to_anchor=(0.5, -0.01))
    for label, ax in zip(["a", "b", "c", "d", "e", "f"], axes.ravel()):
        ax.text(-0.07, 1.07, label, transform=ax.transAxes, fontsize=15, fontweight="bold", va="bottom", ha="left")

    for ext in ["png", "pdf", "svg", "tiff"]:
        fig.savefig(FIG_DIR / f"nature_optimization_verified_layouts.{ext}", bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    TABLE_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    results = pd.read_csv(RESULTS_CSV)
    zones = pd.read_csv(ZONE_RESULTS_CSV)
    comparison = pd.read_csv(COMPARISON_CSV)
    key_table = key_layout_table(results, comparison)
    plot_verification_figure(results, zones, comparison, key_table)
    plot_verified_layouts(key_table)
    print(f"Wrote verification figure to: {FIG_DIR / 'nature_optimization_verification.png'}")
    print(f"Wrote layout figure to: {FIG_DIR / 'nature_optimization_verified_layouts.png'}")
    print(f"Wrote key layout table to: {TABLE_DIR / 'optimization_key_verified_layouts.csv'}")


if __name__ == "__main__":
    main()
