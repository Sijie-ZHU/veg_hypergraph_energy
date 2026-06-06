"""Create CoA complex-form adaptability figures for the manuscript."""

from __future__ import annotations

import importlib.util
import re
import sys
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.collections import LineCollection
from matplotlib.colors import LinearSegmentedColormap
from mpl_toolkits.axes_grid1.inset_locator import inset_axes


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_81 = PROJECT_ROOT / "src" / "81_coa_complex_applicability_demo.py"

DATA_DIR = PROJECT_ROOT / "data" / "complex_geometry" / "coa_full_method"
CANDIDATES_CSV = DATA_DIR / "coa_full_candidate_positions.csv"
LAYOUTS_CSV = DATA_DIR / "coa_full_layout_samples.csv"
METRICS_CSV = PROJECT_ROOT / "outputs" / "tables" / "coa_full_surrogate_metrics.csv"
PREDICTIONS_CSV = PROJECT_ROOT / "outputs" / "tables" / "coa_full_optimization_candidate_predictions.csv"
REPS_CSV = PROJECT_ROOT / "outputs" / "tables" / "coa_full_optimization_representatives.csv"
ZONE_RESULTS_CSV = PROJECT_ROOT / "outputs" / "tables" / "coa_full_zone_eplus_results.csv"
SUMMARY_CSV = PROJECT_ROOT / "outputs" / "tables" / "coa_complex_adaptability_summary.csv"
FIG_PATH = PROJECT_ROOT / "outputs" / "figures" / "nature_coa_complex_adaptability.png"


PALETTE = {
    "blue": "#6A8BB8",
    "green": "#7DAA92",
    "gold": "#D8C67A",
    "rose": "#B9828A",
    "purple": "#9B8AB5",
    "gray": "#9AA3AD",
    "dark": "#222222",
    "grid": "#E9E9E9",
    "wall": "#333333",
    "window": "#1490B8",
}


def load_module(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot load {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


coa = load_module(SRC_81, "coa_adaptability_base")


def configure_style() -> None:
    mpl.rcParams.update(
        {
            "figure.dpi": 300,
            "savefig.dpi": 300,
            "font.family": "Arial",
            "font.sans-serif": ["Arial", "DejaVu Sans", "sans-serif"],
            "axes.titlesize": 9.5,
            "axes.labelsize": 8.2,
            "xtick.labelsize": 7.2,
            "ytick.labelsize": 6.6,
            "legend.fontsize": 6.8,
            "axes.linewidth": 0.75,
            "axes.spines.right": False,
            "axes.spines.top": False,
            "grid.color": PALETTE["grid"],
            "grid.linewidth": 0.5,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "svg.fonttype": "none",
        }
    )


def first_floor_wall_lines() -> tuple[list[np.ndarray], int, int, int]:
    objects = coa.parse_idf(coa.SOURCE_IDF)
    surfaces, windows = coa.read_geometry(objects)
    lines: list[np.ndarray] = []
    for surface in surfaces:
        if surface["surface_type"].lower() != "wall" or surface["outside"].lower() != "outdoors":
            continue
        z_values = [vertex[2] for vertex in surface["vertices"]]
        if min(z_values) > 0.2 or max(z_values) > 4.8:
            continue
        segment = coa.wall_bottom_segment(surface)
        if segment is None:
            continue
        p0, p1 = segment
        lines.append(np.array([[p0[0], p0[1]], [p1[0], p1[1]]], dtype=float))
    zones = {surface["zone"] for surface in surfaces if surface.get("zone")}
    return lines, len(zones), len(windows), len(surfaces)


def coa_footprint_polygon() -> np.ndarray:
    """Return the filled first-floor CoA footprint used only for plotting.

    The north facade contains two exterior recesses. Filling the footprint makes
    clear that the recess-band tree positions are in exterior voids rather than
    inside the building mass.
    """

    return np.array(
        [
            [24.424137, 9.075434],
            [103.724137, 9.075434],
            [103.724137, 30.675434],
            [86.574137, 30.675434],
            [86.574137, 25.675434],
            [71.724137, 25.675434],
            [71.724137, 30.675434],
            [55.624137, 30.675434],
            [55.624137, 25.675434],
            [40.774137, 25.675434],
            [40.774137, 30.675434],
            [23.624137, 30.675434],
            [23.624137, 19.725434],
            [24.424137, 19.725434],
        ],
        dtype=float,
    )


def zone_label(zone: str) -> tuple[int, int, str]:
    match = re.search(r"ZONE_\d+_(\d+)_N_(\d+)", zone)
    if match:
        floor = int(match.group(1))
        zone_id = int(match.group(2))
        return floor, zone_id, f"F{floor}-Z{zone_id}"
    return 9, 999, str(zone).replace("_IDEAL_LOADS", "")


def make_zone_heatmap(layouts: pd.DataFrame) -> pd.DataFrame:
    zones = pd.read_csv(ZONE_RESULTS_CSV)
    zones = zones.merge(layouts[["layout_id", "N_tree", "sample_type"]], on="layout_id", how="left")
    zones = zones[zones["sample_type"].eq("random_stratified")].copy()
    zones["cooling_reduction_pct"] = -pd.to_numeric(zones["zone_cooling_kwh_pct_change"], errors="coerce").fillna(0.0)
    labels = zones["zone"].apply(zone_label)
    zones["floor"] = [item[0] for item in labels]
    zones["zone_idx"] = [item[1] for item in labels]
    zones["zone_label"] = [item[2] for item in labels]
    pivot = (
        zones.groupby(["floor", "zone_idx", "zone_label", "N_tree"], as_index=False)["cooling_reduction_pct"]
        .median()
        .pivot(index=["floor", "zone_idx", "zone_label"], columns="N_tree", values="cooling_reduction_pct")
        .fillna(0.0)
        .sort_index()
    )
    return pivot[[4, 8, 12, 16]]


def plot_candidate_panel(ax, candidates: pd.DataFrame, lines: list[np.ndarray], n_zones: int, n_windows: int) -> None:
    footprint = coa_footprint_polygon()
    ax.fill(
        footprint[:, 0],
        footprint[:, 1],
        color="#F2F5F2",
        edgecolor="none",
        alpha=1.0,
        zorder=0,
        label="Building footprint",
    )
    ax.add_collection(LineCollection(lines, colors=PALETTE["wall"], linewidths=1.0, zorder=1))
    colors = {
        "outer_envelope": PALETTE["blue"],
        "recess": PALETTE["green"],
        "outer_corner": PALETTE["gold"],
    }
    labels = {
        "outer_envelope": "Envelope band",
        "recess": "Exterior recess band",
        "outer_corner": "Outer-corner band",
    }
    for context, group in candidates.groupby("context"):
        ax.scatter(
            group["x"],
            group["y"],
            s=28,
            color=colors.get(context, PALETTE["gray"]),
            edgecolor="white",
            linewidth=0.45,
            label=f"{labels.get(context, context)} ({len(group)})",
            zorder=3,
        )
    all_points = np.vstack([line for line in lines])
    pad = 12.0
    ax.set_xlim(all_points[:, 0].min() - pad, all_points[:, 0].max() + pad)
    ax.set_ylim(all_points[:, 1].min() - pad, all_points[:, 1].max() + pad)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel("x coordinate (m)")
    ax.set_ylabel("y coordinate (m)")
    ax.set_title("Complex footprint and geometry-band candidates")
    ax.legend(loc="upper right", frameon=False, ncol=1, handletextpad=0.3, borderpad=0.2)
    ax.text(
        0.02,
        0.03,
        f"{len(candidates)} candidate sites | 0 inside footprint | {n_zones} zones | {n_windows} windows",
        transform=ax.transAxes,
        fontsize=7.2,
        color=PALETTE["dark"],
        bbox={"boxstyle": "round,pad=0.18", "fc": "white", "ec": "none", "alpha": 0.85},
    )
    ax.grid(True, zorder=0)


def plot_accuracy_panel(ax, metrics: pd.DataFrame) -> None:
    test = metrics[metrics["split"].eq("test")].copy()
    order = ["Cooling", "Heating", "Total HVAC", "Peak cooling"]
    test["target_label"] = pd.Categorical(test["target_label"], categories=order, ordered=True)
    test = test.sort_values("target_label")
    colors = [PALETTE["blue"], PALETTE["gold"], PALETTE["green"], PALETTE["rose"]]
    x = np.arange(len(test))
    ax.bar(x, test["RMSE"], color=colors, edgecolor="white", linewidth=0.6)
    for idx, row in enumerate(test.itertuples()):
        ax.text(idx, float(row.RMSE) + 0.008, f"R²={float(row.R2):.2f}", ha="center", va="bottom", fontsize=6.4)
    ax.set_xticks(x)
    ax.set_xticklabels(test["target_label"], rotation=25, ha="right")
    ax.set_ylabel("Test RMSE (percentage points)")
    ax.set_title("Target-building surrogate accuracy")
    ax.set_ylim(0, max(test["RMSE"]) * 1.34)
    ax.grid(axis="y")


def plot_pareto_panel(ax, pred: pd.DataFrame, reps: pd.DataFrame) -> None:
    cmap = LinearSegmentedColormap.from_list("soft_heat", [PALETTE["blue"], PALETTE["gold"], PALETTE["rose"]])
    scatter = ax.scatter(
        pred["pred_annual_total_hvac_kwh_pct_change"],
        pred["pred_peak_cooling_kw_pct_change"],
        c=pred["pred_annual_heating_kwh_pct_change"],
        s=8 + pred["N_tree"].astype(float) * 1.7,
        cmap=cmap,
        alpha=0.58,
        edgecolors="white",
        linewidths=0.18,
        label="Candidate",
    )
    pareto = pred[pred["is_pareto"]]
    ax.scatter(
        pareto["pred_annual_total_hvac_kwh_pct_change"],
        pareto["pred_peak_cooling_kw_pct_change"],
        s=28,
        facecolors="none",
        edgecolors=PALETTE["dark"],
        linewidths=0.55,
        label="Predicted Pareto",
    )
    ax.scatter(
        reps["pred_annual_total_hvac_kwh_pct_change"],
        reps["pred_peak_cooling_kw_pct_change"],
        s=48,
        marker="*",
        color=PALETTE["dark"],
        edgecolor="white",
        linewidth=0.45,
        label="Selected representatives",
        zorder=5,
    )
    ax.set_xlabel("Predicted total-HVAC change (%)")
    ax.set_ylabel("Predicted peak-cooling change (%)")
    ax.set_title("Optimization on the complex-form candidate pool")
    ax.grid(True)
    ax.legend(loc="upper left", frameon=False)
    cax = inset_axes(ax, width="3.0%", height="54%", loc="lower right", borderpad=0.8)
    cbar = plt.colorbar(scatter, cax=cax)
    cbar.set_label("Heating change (%)")


def plot_zone_heatmap(ax, pivot: pd.DataFrame) -> None:
    values = pivot.to_numpy(dtype=float)
    cmap = LinearSegmentedColormap.from_list("zone_green", ["#F7FBF6", "#BFDCC8", "#6FA783", "#1E6B45"])
    im = ax.imshow(values, aspect="auto", cmap=cmap, vmin=0, vmax=max(0.1, np.nanpercentile(values, 96)))
    labels = [idx[2] for idx in pivot.index]
    ax.set_xticks(np.arange(values.shape[1]))
    ax.set_xticklabels([f"N={int(col)}" for col in pivot.columns])
    tick_step = 3
    ticks = np.arange(0, len(labels), tick_step)
    ax.set_yticks(ticks)
    ax.set_yticklabels([labels[i] for i in ticks])
    ax.set_title("Zone-level cooling response across 36 zones")
    ax.set_ylabel("")
    floors = [idx[0] for idx in pivot.index]
    for i in range(1, len(floors)):
        if floors[i] != floors[i - 1]:
            ax.axhline(i - 0.5, color="white", linewidth=1.0)
    cbar = plt.colorbar(im, ax=ax, fraction=0.055, pad=0.02)
    cbar.set_label("Median cooling reduction (%)")


def main() -> None:
    configure_style()
    candidates = pd.read_csv(CANDIDATES_CSV)
    layouts = pd.read_csv(LAYOUTS_CSV)
    metrics = pd.read_csv(METRICS_CSV)
    pred = pd.read_csv(PREDICTIONS_CSV)
    reps = pd.read_csv(REPS_CSV)
    lines, n_zones, n_windows, n_surfaces = first_floor_wall_lines()
    zone_pivot = make_zone_heatmap(layouts)

    summary = pd.DataFrame(
        [
            {"item": "CoA thermal zones", "value": int(n_zones)},
            {"item": "CoA windows", "value": int(n_windows)},
            {"item": "CoA surfaces", "value": int(n_surfaces)},
            {"item": "Geometry-band candidate tree positions", "value": int(len(candidates))},
            {"item": "EnergyPlus training layouts", "value": int(len(layouts))},
            {"item": "Random stratified EnergyPlus layouts", "value": int((layouts["sample_type"] == "random_stratified").sum())},
            {"item": "Optimization candidate pool", "value": int(len(pred))},
            {"item": "Predicted Pareto candidates", "value": int(pred["is_pareto"].sum())},
            {"item": "Selected representative layouts", "value": int(len(reps))},
        ]
    )
    SUMMARY_CSV.parent.mkdir(parents=True, exist_ok=True)
    summary.to_csv(SUMMARY_CSV, index=False, encoding="utf-8-sig")

    fig = plt.figure(figsize=(8.2, 6.95), dpi=300)
    gs = fig.add_gridspec(2, 2, height_ratios=[1.0, 1.08], width_ratios=[1.05, 1.0], hspace=0.45, wspace=0.48)
    axes = [
        fig.add_subplot(gs[0, 0]),
        fig.add_subplot(gs[0, 1]),
        fig.add_subplot(gs[1, 0]),
        fig.add_subplot(gs[1, 1]),
    ]

    plot_candidate_panel(axes[0], candidates, lines, n_zones, n_windows)
    plot_accuracy_panel(axes[1], metrics)
    plot_pareto_panel(axes[2], pred, reps)
    plot_zone_heatmap(axes[3], zone_pivot)

    for label, ax in zip(["a", "b", "c", "d"], axes):
        ax.text(-0.14, 1.06, label, transform=ax.transAxes, fontsize=11, fontweight="bold", va="bottom")

    FIG_PATH.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG_PATH, dpi=450, bbox_inches="tight")
    fig.savefig(FIG_PATH.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(FIG_PATH.with_suffix(".svg"), bbox_inches="tight")
    fig.savefig(FIG_PATH.with_suffix(".tiff"), dpi=600, bbox_inches="tight")
    plt.close(fig)
    print(FIG_PATH)
    print(SUMMARY_CSV)


if __name__ == "__main__":
    main()
