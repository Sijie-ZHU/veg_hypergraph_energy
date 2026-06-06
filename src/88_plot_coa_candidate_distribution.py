"""Plot CoA candidate tree-position distribution for review."""

from __future__ import annotations

import importlib.util
import sys
from collections import Counter
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Polygon


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_81 = PROJECT_ROOT / "src" / "81_coa_complex_applicability_demo.py"
OUT_FIG = PROJECT_ROOT / "outputs" / "figures" / "coa_candidate_tree_position_distribution.png"
OUT_PDF = OUT_FIG.with_suffix(".pdf")
OUT_CSV = PROJECT_ROOT / "outputs" / "tables" / "coa_candidate_tree_position_distribution_summary.csv"

FACADE_COLORS = {
    "South": "#4C78A8",
    "East": "#59A14F",
    "West": "#E15759",
    "North": "#8E79B8",
    "Corner": "#6F6F6F",
}
ZONE_FILL = "#D7E8D2"
WINDOW_BLUE = "#1689BF"
GRAY = "#D8DCE0"
DARK = "#222222"


def load_coa_module():
    spec = importlib.util.spec_from_file_location("coa_candidate_distribution_base", SRC_81)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot load {SRC_81}")
    module = importlib.util.module_from_spec(spec)
    sys.modules["coa_candidate_distribution_base"] = module
    spec.loader.exec_module(module)
    return module


coa = load_coa_module()


def configure_style() -> None:
    mpl.rcParams.update(
        {
            "figure.dpi": 300,
            "savefig.dpi": 300,
            "font.family": "Arial",
            "axes.titlesize": 11.5,
            "axes.labelsize": 10,
            "xtick.labelsize": 8.8,
            "ytick.labelsize": 8.8,
            "legend.fontsize": 8.4,
            "axes.linewidth": 0.9,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def ground_footprint_polygons(surfaces: list[dict]) -> list[np.ndarray]:
    floors = []
    for surface in surfaces:
        if surface["surface_type"].lower() not in {"floor", "roof", "ceiling"}:
            continue
        verts = np.array(surface["vertices"], dtype=float)
        if np.nanmin(verts[:, 2]) > 0.2:
            continue
        xy = verts[:, :2]
        if len(xy) >= 3:
            floors.append(xy)
    return floors


def wall_plan_segments(surfaces: list[dict]) -> list[tuple[np.ndarray, np.ndarray, str]]:
    segments = []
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
        segments.append((p0[:2], p1[:2], surface["orientation"]))
    return segments


def window_plan_segments(windows: list[dict]) -> list[tuple[np.ndarray, np.ndarray, str]]:
    segments = []
    for window in windows:
        parent = window.get("parent_surface")
        if parent is None or parent.get("outside", "").lower() != "outdoors":
            continue
        verts = np.array(window["vertices"], dtype=float)
        z_values = verts[:, 2]
        if z_values.min() > 4.8:
            continue
        facade = window["orientation"]
        xy = verts[:, :2]
        # Show the footprint projection of lower-level windows only.
        if facade in {"South", "North"}:
            p0 = np.array([xy[:, 0].min(), xy[:, 1].mean()])
            p1 = np.array([xy[:, 0].max(), xy[:, 1].mean()])
        else:
            p0 = np.array([xy[:, 0].mean(), xy[:, 1].min()])
            p1 = np.array([xy[:, 0].mean(), xy[:, 1].max()])
        segments.append((p0, p1, facade))
    return segments


def candidate_dataframe(candidates: list[object]) -> pd.DataFrame:
    return pd.DataFrame([candidate.__dict__ for candidate in candidates])


def write_summary(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for facade in ["South", "East", "West", "North", "Corner"]:
        sub = df[df["facade"].eq(facade)]
        rows.append(
            {
                "facade": facade,
                "total": len(sub),
                "near_4m": int(sub["distance_layer"].eq("Near").sum()),
                "far_8m": int(sub["distance_layer"].eq("Far").sum()),
                "edge": int(sub.get("point_type", pd.Series(dtype=str)).eq("edge").sum()) if len(sub) else 0,
                "corner": int(sub.get("point_type", pd.Series(dtype=str)).eq("corner").sum()) if len(sub) else 0,
                "x_min": round(float(sub["x"].min()), 3) if len(sub) else "",
                "x_max": round(float(sub["x"].max()), 3) if len(sub) else "",
                "y_min": round(float(sub["y"].min()), 3) if len(sub) else "",
                "y_max": round(float(sub["y"].max()), 3) if len(sub) else "",
            }
        )
    summary = pd.DataFrame(rows)
    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    summary.to_csv(OUT_CSV, index=False, encoding="utf-8-sig")
    return summary


def plot_distribution(surfaces: list[dict], windows: list[dict], candidates: list[object], df: pd.DataFrame, summary: pd.DataFrame) -> None:
    configure_style()
    fig = plt.figure(figsize=(9.2, 5.2), dpi=300)
    gs = fig.add_gridspec(2, 2, width_ratios=[2.85, 1.1], height_ratios=[1.0, 1.0], hspace=0.42, wspace=0.3)
    ax = fig.add_subplot(gs[:, 0])
    ax_bar = fig.add_subplot(gs[0, 1])
    ax_txt = fig.add_subplot(gs[1, 1])

    for p0, p1, orientation in wall_plan_segments(surfaces):
        ax.plot([p0[0], p1[0]], [p0[1], p1[1]], color=DARK, linewidth=1.2, solid_capstyle="round")
    for p0, p1, facade in window_plan_segments(windows):
        ax.plot([p0[0], p1[0]], [p0[1], p1[1]], color=WINDOW_BLUE, linewidth=2.2, solid_capstyle="round", alpha=0.9)

    for _, row in df.iterrows():
        color = FACADE_COLORS[row["facade"]]
        if row.get("point_type", "edge") == "corner":
            marker = "D"
            size = 70 if row["distance_layer"] == "Near" else 58
            edge = DARK
        else:
            marker = "o" if row["distance_layer"] == "Near" else "s"
            size = 58 if row["distance_layer"] == "Near" else 46
            edge = "white"
        ax.scatter(row["x"], row["y"], s=size, marker=marker, color=color, edgecolors=edge, linewidths=0.8, zorder=5)

    points = np.array([vertex for surface in surfaces for vertex in surface["vertices"]])
    candidate_xy = df[["x", "y"]].to_numpy(dtype=float)
    all_xy = np.vstack([points[:, :2], candidate_xy])
    pad = 8
    ax.set_xlim(all_xy[:, 0].min() - pad * 0.35, all_xy[:, 0].max() + pad * 0.35)
    ax.set_ylim(all_xy[:, 1].min() - pad * 0.35, all_xy[:, 1].max() + pad * 0.35)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel("x coordinate (m)")
    ax.set_ylabel("y coordinate (m)")
    ax.set_title("(a) Candidate tree positions on the CoA prototype", pad=32)
    ax.grid(color="#eeeeee", linewidth=0.5)

    handles = []
    for facade, color in FACADE_COLORS.items():
        marker = "D" if facade == "Corner" else "o"
        edge = DARK if facade == "Corner" else "white"
        handles.append(plt.Line2D([0], [0], marker=marker, color="none", markerfacecolor=color, markeredgecolor=edge, markersize=7, label=facade))
    handles.extend(
        [
            plt.Line2D([0], [0], marker="o", color="none", markerfacecolor="#777777", markeredgecolor="white", markersize=7, label="Near: 4 m"),
            plt.Line2D([0], [0], marker="s", color="none", markerfacecolor="#777777", markeredgecolor="white", markersize=7, label="Far: 10 m"),
        ]
    )
    ax.legend(
        handles=handles,
        loc="lower center",
        bbox_to_anchor=(0.5, 1.02),
        ncol=4,
        frameon=False,
        columnspacing=1.3,
        handletextpad=0.45,
    )

    facades = ["South", "East", "West", "North", "Corner"]
    x = np.arange(len(facades))
    edge = summary.set_index("facade").loc[facades, "edge"].to_numpy(dtype=float)
    corner = summary.set_index("facade").loc[facades, "corner"].to_numpy(dtype=float)
    ax_bar.bar(x, edge, color="#8CB8A5", label="Edge")
    ax_bar.bar(x, corner, bottom=edge, color="#C9A66B", label="Corner")
    ax_bar.set_xticks(x)
    ax_bar.set_xticklabels(facades, rotation=32, ha="right")
    ax_bar.set_ylabel("Candidate count")
    ax_bar.set_title("(b) Count by facade")
    ax_bar.legend(frameon=False, loc="upper right")
    ax_bar.grid(axis="y", color="#eeeeee", linewidth=0.5)

    ax_txt.axis("off")
    counts = Counter(df["distance_layer"])
    type_counts = Counter(df.get("point_type", pd.Series(["edge"] * len(df))))
    lines = [
        "(c) Summary",
        f"Total candidates: {len(df)}",
        f"Near band (4 m): {counts['Near']}",
        f"Far band (10 m): {counts['Far']}",
        f"Edge points: {type_counts['edge']}",
        f"Corner points: {type_counts['corner']}",
        "",
        "Facade totals:",
    ]
    for row in summary.itertuples(index=False):
        lines.append(f"{row.facade}: {row.total} ({row.edge} edge, {row.corner} corner)")
    ax_txt.text(0.0, 1.0, "\n".join(lines), va="top", ha="left", fontsize=8.8, linespacing=1.28)

    OUT_FIG.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_FIG, dpi=450, bbox_inches="tight")
    fig.savefig(OUT_PDF, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    objects = coa.parse_idf(coa.SOURCE_IDF)
    surfaces, windows = coa.read_geometry(objects)
    candidates = coa.generate_candidates(surfaces)
    df = candidate_dataframe(candidates)
    summary = write_summary(df)
    plot_distribution(surfaces, windows, candidates, df, summary)
    print(OUT_FIG)
    print(OUT_CSV)
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
