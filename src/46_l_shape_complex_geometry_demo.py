"""L-shaped complex-geometry demonstration case.

This script does not retrain the surrogate model. It builds a lightweight
geometry/workflow demonstration for an irregular L-shaped office form:

- three-storey L-shaped footprint with explicit perimeter/core zones;
- discrete floor-to-ceiling window strips on outer and re-entrant facades;
- candidate tree positions along the solar-relevant south/east/west exterior
  and east-facing concave boundary, consistent with the main prototype setup;
- six representative vegetation layouts for later EnergyPlus or hypergraph
  demonstration runs.

Outputs are written under data/complex_geometry/l_shape and outputs/figures.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Circle, Polygon as MplPolygon
from mpl_toolkits.mplot3d.art3d import Poly3DCollection


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data" / "complex_geometry" / "l_shape"
FIG_DIR = PROJECT_ROOT / "outputs" / "figures"

FLOOR_HEIGHT = 3.96
N_FLOORS = 3
TOTAL_HEIGHT = FLOOR_HEIGHT * N_FLOORS
WWR = 0.40
WINDOW_STAGGER_RANDOM_SEED = 20260521
WINDOW_GAP_LOGNORMAL_SIGMA = 1.05
WINDOW_MIN_SPACING_M = 0.45
WINDOW_SILL = 0.25
WINDOW_HEAD_MARGIN = 0.35
TREE_NEAR = 4.0
TREE_FAR = 10.0
TREE_CROWN_DIAMETER = 6.0

# Counter-clockwise L-shaped footprint. Area = 1584 m2/floor, 4752 m2 total.
FOOTPRINT = [(0.0, 0.0), (50.0, 0.0), (50.0, 22.0), (22.0, 22.0), (22.0, 44.0), (0.0, 44.0)]


@dataclass(frozen=True)
class Segment:
    edge_id: str
    label: str
    start: tuple[float, float]
    end: tuple[float, float]
    normal: tuple[float, float]
    facade: str
    edge_type: str

    @property
    def length(self) -> float:
        return math.dist(self.start, self.end)

    @property
    def tangent(self) -> tuple[float, float]:
        length = self.length
        return ((self.end[0] - self.start[0]) / length, (self.end[1] - self.start[1]) / length)


@dataclass(frozen=True)
class Zone:
    zone_id: str
    label: str
    category: str
    polygon: list[tuple[float, float]]


SEGMENTS = [
    Segment("S_main", "South outer", (0.0, 0.0), (50.0, 0.0), (0.0, -1.0), "South", "outer"),
    Segment("E_lower", "East outer", (50.0, 0.0), (50.0, 22.0), (1.0, 0.0), "East", "outer"),
    Segment("N_notch", "North concave", (50.0, 22.0), (22.0, 22.0), (0.0, 1.0), "North", "concave"),
    Segment("E_notch", "East concave", (22.0, 22.0), (22.0, 44.0), (1.0, 0.0), "East", "concave"),
    Segment("N_upper", "North outer", (22.0, 44.0), (0.0, 44.0), (0.0, 1.0), "North", "outer"),
    Segment("W_full", "West outer", (0.0, 44.0), (0.0, 0.0), (-1.0, 0.0), "West", "outer"),
]

TREE_CANDIDATE_EDGE_IDS = {"S_main", "E_lower", "E_notch", "W_full"}

ZONES = [
    Zone("L_bot_south", "South", "south", [(0, 0), (50, 0), (50, 4), (0, 4)]),
    Zone("L_bot_east", "East", "east", [(46, 4), (50, 4), (50, 18), (46, 18)]),
    Zone("L_bot_concave_n", "Concave N", "north", [(22, 18), (46, 18), (46, 22), (22, 22)]),
    Zone("L_bot_west", "West low", "west", [(0, 4), (4, 4), (4, 22), (0, 22)]),
    Zone("L_bot_core", "Core low", "core", [(4, 4), (46, 4), (46, 18), (4, 18)]),
    Zone("L_joint_core", "Joint", "core", [(4, 18), (22, 18), (22, 22), (4, 22)]),
    Zone("L_upper_west", "West up", "west", [(0, 22), (4, 22), (4, 40), (0, 40)]),
    Zone("L_upper_north", "North", "north", [(4, 40), (22, 40), (22, 44), (4, 44)]),
    Zone("L_upper_concave_e", "Concave E", "east", [(18, 22), (22, 22), (22, 40), (18, 40)]),
    Zone("L_upper_core", "Core up", "core", [(4, 22), (18, 22), (18, 40), (4, 40)]),
]


def polygon_area(poly: list[tuple[float, float]]) -> float:
    area = 0.0
    for (x0, y0), (x1, y1) in zip(poly, poly[1:] + poly[:1]):
        area += x0 * y1 - x1 * y0
    return 0.5 * area


def centroid(poly: list[tuple[float, float]]) -> tuple[float, float]:
    signed_area = polygon_area(poly)
    if abs(signed_area) < 1e-9:
        xs, ys = zip(*poly)
        return float(np.mean(xs)), float(np.mean(ys))
    cx = 0.0
    cy = 0.0
    for (x0, y0), (x1, y1) in zip(poly, poly[1:] + poly[:1]):
        cross = x0 * y1 - x1 * y0
        cx += (x0 + x1) * cross
        cy += (y0 + y1) * cross
    scale = 1.0 / (6.0 * signed_area)
    return cx * scale, cy * scale


def point_in_polygon(point: tuple[float, float], poly: list[tuple[float, float]]) -> bool:
    x, y = point
    inside = False
    j = len(poly) - 1
    for i in range(len(poly)):
        xi, yi = poly[i]
        xj, yj = poly[j]
        if ((yi > y) != (yj > y)) and x < (xj - xi) * (y - yi) / (yj - yi + 1e-12) + xi:
            inside = not inside
        j = i
    return inside


def segment_point(segment: Segment, distance_along: float, offset: float) -> tuple[float, float]:
    tx, ty = segment.tangent
    nx, ny = segment.normal
    return (
        segment.start[0] + tx * distance_along + nx * offset,
        segment.start[1] + ty * distance_along + ny * offset,
    )


def irregular_gaps(total_gap_width: float, n_gaps: int, rng: random.Random) -> list[float]:
    minimum_total = WINDOW_MIN_SPACING_M * n_gaps
    if total_gap_width <= minimum_total:
        minimum_total = max(total_gap_width * 0.25, 1e-9)
    extra_width = max(total_gap_width - minimum_total, 0.0)
    min_gap = minimum_total / n_gaps
    weights = [rng.lognormvariate(0.0, WINDOW_GAP_LOGNORMAL_SIGMA) for _ in range(n_gaps)]
    total_weight = sum(weights)
    return [min_gap + extra_width * weight / total_weight for weight in weights]


def window_positions_from_gaps(segment_width: float, gaps: list[float]) -> list[tuple[float, float]]:
    positions = []
    u = gaps[0]
    for i in range(len(gaps) - 1):
        positions.append((u, u + segment_width))
        u += segment_width + gaps[i + 1]
    return positions


def generate_windows() -> pd.DataFrame:
    rows = []
    rng = random.Random(WINDOW_STAGGER_RANDOM_SEED)
    for segment in SEGMENTS:
        n_strips = max(3, int(round(segment.length / 6.0)))
        window_height = FLOOR_HEIGHT - WINDOW_SILL - WINDOW_HEAD_MARGIN
        total_width = WWR * segment.length * FLOOR_HEIGHT / window_height
        strip_width = total_width / n_strips
        remaining_width = segment.length - total_width
        if remaining_width <= 0:
            raise ValueError(f"Segment {segment.edge_id} is too short for WWR={WWR}.")
        gaps = irregular_gaps(remaining_width, n_strips + 1, rng)
        positions = window_positions_from_gaps(strip_width, gaps)
        for floor in range(N_FLOORS):
            z0 = floor * FLOOR_HEIGHT + WINDOW_SILL
            z1 = (floor + 1) * FLOOR_HEIGHT - WINDOW_HEAD_MARGIN
            for idx, (u0, u1) in enumerate(positions, start=1):
                p0 = segment_point(segment, u0, 0.0)
                p1 = segment_point(segment, u1, 0.0)
                rows.append(
                    {
                        "window_id": f"W_{segment.edge_id}_F{floor + 1}_{idx:02d}",
                        "edge_id": segment.edge_id,
                        "facade": segment.facade,
                        "edge_type": segment.edge_type,
                        "floor": floor + 1,
                        "u_min": u0,
                        "u_max": u1,
                        "z_min": z0,
                        "z_max": z1,
                        "x0": p0[0],
                        "y0": p0[1],
                        "x1": p1[0],
                        "y1": p1[1],
                        "area_m2": (u1 - u0) * (z1 - z0),
                    }
                )
    return pd.DataFrame(rows)


def generate_candidates() -> pd.DataFrame:
    rows = []
    idx = 1
    for segment in SEGMENTS:
        if segment.edge_id not in TREE_CANDIDATE_EDGE_IDS:
            continue
        if segment.edge_id == "E_notch":
            # The re-entrant east edge shares a corner grid with the notch.
            # Move regular edge candidates away from the concave-corner grid
            # so the local spacing matches the main rectangular prototype.
            distances = np.array([14.0, 18.0])
        else:
            n_points = max(2, int(round(segment.length / 6.5)))
            distances = np.linspace(segment.length / (n_points + 1), segment.length * n_points / (n_points + 1), n_points)
        for layer, offset in [("near", TREE_NEAR), ("far", TREE_FAR)]:
            for d in distances:
                x, y = segment_point(segment, float(d), offset)
                if point_in_polygon((x, y), FOOTPRINT):
                    continue
                rows.append(
                    {
                        "position_id": f"LP{idx:03d}",
                        "x": x,
                        "y": y,
                        "distance_m": offset,
                        "distance_layer": layer,
                        "facade": segment.facade,
                        "edge_id": segment.edge_id,
                        "edge_type": segment.edge_type,
                        "candidate_type": "edge",
                    }
                )
                idx += 1
    # Main-prototype-style corner candidates: each retained corner is a 2 x 2
    # grid formed by the two adjacent planting distances, rather than one
    # diagonal point on the angle bisector.
    def add_corner_grid(
        corner_label: str,
        vertex: tuple[float, float],
        facade: str,
        primary_normal: tuple[float, float],
        secondary_normal: tuple[float, float],
        edge_type: str,
    ) -> None:
        nonlocal idx
        for primary_layer, primary_offset in [("near", TREE_NEAR), ("far", TREE_FAR)]:
            for secondary_layer, secondary_offset in [("near", TREE_NEAR), ("far", TREE_FAR)]:
                x = vertex[0] + primary_normal[0] * primary_offset + secondary_normal[0] * secondary_offset
                y = vertex[1] + primary_normal[1] * primary_offset + secondary_normal[1] * secondary_offset
                if point_in_polygon((x, y), FOOTPRINT):
                    continue
                rows.append(
                    {
                        "position_id": f"LP{idx:03d}",
                        "x": x,
                        "y": y,
                        "distance_m": primary_offset,
                        "distance_layer": primary_layer,
                        "secondary_distance_layer": secondary_layer,
                        "facade": facade,
                        "edge_id": f"corner_{corner_label}",
                        "edge_type": edge_type,
                        "candidate_type": "corner",
                        "corner_label": corner_label,
                    }
                )
                idx += 1

    add_corner_grid("SW", (0.0, 0.0), "West", (-1.0, 0.0), (0.0, -1.0), "outer_corner")
    add_corner_grid("SE", (50.0, 0.0), "East", (1.0, 0.0), (0.0, -1.0), "outer_corner")
    add_corner_grid("IC", (22.0, 22.0), "East", (1.0, 0.0), (0.0, 1.0), "concave_corner")
    return pd.DataFrame(rows)


def layout_records(candidates: pd.DataFrame) -> pd.DataFrame:
    def select_edge(edge_id: str, layer: str, n: int) -> list[str]:
        subset = candidates[(candidates["edge_id"] == edge_id) & (candidates["distance_layer"] == layer)]
        return subset.sort_values(["x", "y"])["position_id"].head(n).tolist()

    def select_corner(edge_type: str, layer: str, n: int) -> list[str]:
        subset = candidates[(candidates["edge_type"] == edge_type) & (candidates["distance_layer"] == layer)]
        return subset.sort_values(["x", "y"])["position_id"].head(n).tolist()

    layouts = [
        ("LG000", "no_tree", []),
        ("LG001", "south_outer_near_4", select_edge("S_main", "near", 4)),
        ("LG002", "west_outer_near_4", select_edge("W_full", "near", 4)),
        ("LG003", "east_concave_near_3", select_edge("E_notch", "near", 3)),
        ("LG004", "east_outer_and_concave_6", select_edge("E_lower", "near", 3) + select_edge("E_notch", "near", 3)),
        (
            "LG005",
            "balanced_perimeter_8",
            select_edge("S_main", "near", 2)
            + select_edge("E_lower", "near", 2)
            + select_edge("E_notch", "near", 2)
            + select_edge("W_full", "near", 2),
        ),
        (
            "LG006",
            "corner_mixed_8",
            select_corner("outer_corner", "near", 4)
            + select_corner("outer_corner", "far", 2)
            + select_corner("concave_corner", "near", 1)
            + select_corner("concave_corner", "far", 1),
        ),
    ]
    rows = []
    all_ids = candidates["position_id"].tolist()
    for layout_id, name, selected in layouts:
        selected = list(dict.fromkeys(selected))
        row = {
            "layout_id": layout_id,
            "layout_name": name,
            "N_tree": len(selected),
            "selected_positions": ";".join(selected),
        }
        for pid in all_ids:
            row[f"z_{pid}"] = int(pid in selected)
        rows.append(row)
    return pd.DataFrame(rows)


def save_tables(candidates: pd.DataFrame, windows: pd.DataFrame, layouts: pd.DataFrame) -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(
        [
            {"x": x, "y": y, "order": i + 1}
            for i, (x, y) in enumerate(FOOTPRINT)
        ]
    ).to_csv(DATA_DIR / "l_shape_footprint.csv", index=False, encoding="utf-8-sig")
    candidates.to_csv(DATA_DIR / "l_shape_candidate_positions.csv", index=False, encoding="utf-8-sig")
    windows.to_csv(DATA_DIR / "l_shape_windows.csv", index=False, encoding="utf-8-sig")
    layouts.to_csv(DATA_DIR / "l_shape_representative_layouts.csv", index=False, encoding="utf-8-sig")
    zone_rows = [
        {
            "zone_id": zone.zone_id,
            "label": zone.label,
            "category": zone.category,
            "area_m2": abs(polygon_area(zone.polygon)),
            "polygon": ";".join(f"{x:.3f},{y:.3f}" for x, y in zone.polygon),
        }
        for zone in ZONES
    ]
    pd.DataFrame(zone_rows).to_csv(DATA_DIR / "l_shape_ground_floor_zones.csv", index=False, encoding="utf-8-sig")


def style_axes(ax):
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel("x (m)")
    ax.set_ylabel("y (m)")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(True, color="#eeeeee", linewidth=0.7)


def zone_colors() -> dict[str, str]:
    return {
        "core": "#D8CDEB",
        "south": "#EAD2DA",
        "east": "#D7E6DF",
        "west": "#F1E6C6",
        "north": "#D7EAF0",
    }


def plot_zones(ax):
    colors = zone_colors()
    for zone in ZONES:
        patch = MplPolygon(zone.polygon, closed=True, facecolor=colors[zone.category], edgecolor="#666666", linewidth=0.7, alpha=0.9)
        ax.add_patch(patch)
        cx, cy = centroid(zone.polygon)
        ax.text(
            cx,
            cy,
            zone.label,
            ha="center",
            va="center",
            fontsize=8.8,
            bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.68, "pad": 1.4},
        )
    ax.add_patch(MplPolygon(FOOTPRINT, closed=True, facecolor="none", edgecolor="#111111", linewidth=1.1))


def plot_windows_plan(ax, windows: pd.DataFrame):
    ground = windows[windows["floor"] == 1]
    for _, row in ground.iterrows():
        ax.plot([row["x0"], row["x1"]], [row["y0"], row["y1"]], color="#0B83BD", linewidth=2.3, solid_capstyle="butt")


def candidate_colors() -> dict[str, str]:
    return {"South": "#4E79A7", "East": "#59A14F", "West": "#E15759"}


def plot_candidates(ax, candidates: pd.DataFrame, label_all: bool = True, selected: set[str] | None = None):
    selected = selected or set()
    colors = candidate_colors()
    markers = {"South": "o", "East": "s", "West": "^"}
    for _, row in candidates.iterrows():
        facade_key = str(row["facade"]).split("-")[-1] if "-" in str(row["facade"]) else row["facade"]
        color = colors.get(facade_key, "#777777")
        marker = markers.get(facade_key, "o")
        if row["position_id"] in selected:
            radius = TREE_CROWN_DIAMETER / 2
            ax.add_patch(Circle((row["x"], row["y"]), radius, facecolor=color, edgecolor=color, alpha=0.16, linewidth=0.8))
            ax.scatter(row["x"], row["y"], s=36, color=color, marker=marker, edgecolor="white", linewidth=0.7, zorder=5)
        else:
            if label_all:
                ax.scatter(row["x"], row["y"], s=20, color=color, marker=marker, edgecolor="none", zorder=3)
            else:
                ax.scatter(row["x"], row["y"], s=15, color="#BFC5CC", marker=marker, edgecolor="none", zorder=3)
        if label_all:
            ax.text(row["x"] + 0.38, row["y"] + 0.38, row["position_id"], fontsize=6.2, color="#333333")


def plot_overview(candidates: pd.DataFrame, windows: pd.DataFrame) -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "figure.dpi": 220,
            "savefig.dpi": 320,
            "axes.titlesize": 15,
            "axes.labelsize": 12,
            "xtick.labelsize": 11,
            "ytick.labelsize": 11,
            "legend.fontsize": 10,
        }
    )

    def draw_3d(ax3d):
        colors = zone_colors()
        wall_faces = []
        for segment in SEGMENTS:
            x0, y0 = segment.start
            x1, y1 = segment.end
            wall_faces.append([(x0, y0, 0), (x1, y1, 0), (x1, y1, TOTAL_HEIGHT), (x0, y0, TOTAL_HEIGHT)])
        wall_collection = Poly3DCollection(
            wall_faces,
            facecolors="#DDE6EA",
            edgecolors="#333333",
            linewidths=0.5,
            alpha=1.0,
            zsort="min",
        )
        wall_collection.set_zorder(1)
        ax3d.add_collection3d(wall_collection)
        top_zone_faces = []
        top_zone_facecolors = []
        for zone in ZONES:
            zpoly = [(x, y, TOTAL_HEIGHT + 0.04) for x, y in zone.polygon]
            top_zone_faces.append(zpoly)
            top_zone_facecolors.append(colors[zone.category])
        roof_zone_collection = Poly3DCollection(
            top_zone_faces,
            facecolors=top_zone_facecolors,
            edgecolors="#333333",
            linewidths=0.55,
            alpha=0.96,
            zsort="max",
        )
        roof_zone_collection.set_zorder(6)
        ax3d.add_collection3d(roof_zone_collection)
        for level in range(1, N_FLOORS):
            z = level * FLOOR_HEIGHT
            for segment in SEGMENTS:
                ax3d.plot(
                    [segment.start[0], segment.end[0]],
                    [segment.start[1], segment.end[1]],
                    [z, z],
                    color="#5D6770",
                    linewidth=0.55,
                    alpha=0.78,
                    zorder=7,
                )
        for zone in ZONES:
            cx, cy = centroid(zone.polygon)
            ax3d.text(
                cx,
                cy,
                TOTAL_HEIGHT + 0.45,
                zone.label,
                ha="center",
                va="center",
                fontsize=8.5,
                color="#222222",
                zorder=20,
                bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.88, "pad": 1.3},
            )
        window_faces = []
        for _, row in windows.iterrows():
            segment = next(seg for seg in SEGMENTS if seg.edge_id == row["edge_id"])
            if segment.edge_id not in {"S_main", "E_lower"}:
                continue
            nx, ny = segment.normal
            eps = 0.32
            window_faces.append([
                (row["x0"] + nx * eps, row["y0"] + ny * eps, row["z_min"]),
                (row["x1"] + nx * eps, row["y1"] + ny * eps, row["z_min"]),
                (row["x1"] + nx * eps, row["y1"] + ny * eps, row["z_max"]),
                (row["x0"] + nx * eps, row["y0"] + ny * eps, row["z_max"]),
            ])
        window_collection = Poly3DCollection(
            window_faces,
            facecolors="#0284C7",
            edgecolors="#075985",
            linewidths=0.35,
            alpha=1.0,
            zsort="min",
        )
        window_collection.set_zorder(8)
        ax3d.add_collection3d(window_collection)
        ax3d.set_xlim(-5.0, 58.5)
        ax3d.set_ylim(-6.0, 50.0)
        ax3d.set_zlim(0, TOTAL_HEIGHT + 1.6)
        ax3d.view_init(elev=25, azim=-55)
        ax3d.set_box_aspect((63.5, 56.0, TOTAL_HEIGHT + 1.6))
        ax3d.set_axis_off()

    def draw_floorplan(ax):
        plot_zones(ax)
        plot_windows_plan(ax, windows)
        plot_candidates(ax, candidates, label_all=True)
        style_axes(ax)
        ax.set_xlim(-14, 62)
        ax.set_ylim(-14, 56)
        handles = [
            plt.Line2D([0], [0], marker="o", color="w", markerfacecolor="#4E79A7", markersize=7, label="South candidates"),
            plt.Line2D([0], [0], marker="s", color="w", markerfacecolor="#59A14F", markersize=7, label="East candidates"),
            plt.Line2D([0], [0], marker="^", color="w", markerfacecolor="#E15759", markersize=7, label="West candidates"),
        ]
        ax.legend(handles=handles, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.12), frameon=False)

    FIG_DIR.mkdir(parents=True, exist_ok=True)

    fig3d = plt.figure(figsize=(7.4, 5.2))
    fig3d.text(0.025, 0.94, "a", fontsize=18, fontweight="bold", ha="left", va="top")
    fig3d.text(0.105, 0.94, "3D building and thermal zones", fontsize=15, ha="left", va="top")
    ax3d_single = fig3d.add_subplot(111, projection="3d", computed_zorder=False)
    ax3d_single.set_position([0.02, 0.02, 0.96, 0.86])
    draw_3d(ax3d_single)
    fig3d.savefig(FIG_DIR / "l_shape_3d_building_and_zones.png", bbox_inches="tight")
    fig3d.savefig(FIG_DIR / "l_shape_3d_building_and_zones.pdf", bbox_inches="tight")
    plt.close(fig3d)

    figplan, axplan = plt.subplots(figsize=(9.2, 7.1))
    axplan.set_title("b  Ground-floor zones and tree candidates", loc="left", fontweight="bold", pad=12)
    draw_floorplan(axplan)
    figplan.subplots_adjust(bottom=0.16)
    figplan.savefig(FIG_DIR / "l_shape_floorplan_with_tree_candidates.png", bbox_inches="tight")
    figplan.savefig(FIG_DIR / "l_shape_floorplan_with_tree_candidates.pdf", bbox_inches="tight")
    plt.close(figplan)

    fig = plt.figure(figsize=(14.0, 5.8))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.0, 1.34], wspace=0.14)
    ax3d = fig.add_subplot(gs[0, 0], projection="3d", computed_zorder=False)
    ax_candidates = fig.add_subplot(gs[0, 1])
    fig.text(0.02, 0.96, "a", fontsize=18, fontweight="bold", ha="left", va="top")
    fig.text(0.06, 0.96, "3D building and thermal zones", fontsize=15, ha="left", va="top")
    ax_candidates.set_title("b  Ground-floor zones and tree candidates", loc="left", fontweight="bold", pad=12)
    draw_3d(ax3d)
    draw_floorplan(ax_candidates)
    fig.subplots_adjust(bottom=0.18)
    fig.savefig(FIG_DIR / "l_shape_complex_geometry_overview.png", bbox_inches="tight")
    fig.savefig(FIG_DIR / "l_shape_complex_geometry_overview.pdf", bbox_inches="tight")
    plt.close(fig)

    return

    # Legacy four-panel code is intentionally bypassed; the L-shaped extension
    # now uses only the two core panels requested for the manuscript.
    wall_faces = []
    for segment in SEGMENTS:
        x0, y0 = segment.start
        x1, y1 = segment.end
        wall_faces.append([(x0, y0, 0), (x1, y1, 0), (x1, y1, TOTAL_HEIGHT), (x0, y0, TOTAL_HEIGHT)])
    roof = [(x, y, TOTAL_HEIGHT) for x, y in FOOTPRINT]
    wall_collection = Poly3DCollection(wall_faces, facecolors="#DDE6EA", edgecolors="#333333", linewidths=0.45, alpha=0.94)
    ax3d.add_collection3d(wall_collection)
    roof_collection = Poly3DCollection([roof], facecolors="#C7D2DA", edgecolors="#333333", linewidths=0.5, alpha=1.0)
    ax3d.add_collection3d(roof_collection)
    for _, row in windows.iterrows():
        segment = next(seg for seg in SEGMENTS if seg.edge_id == row["edge_id"])
        nx, ny = segment.normal
        eps = 0.04
        face = [
            (row["x0"] + nx * eps, row["y0"] + ny * eps, row["z_min"]),
            (row["x1"] + nx * eps, row["y1"] + ny * eps, row["z_min"]),
            (row["x1"] + nx * eps, row["y1"] + ny * eps, row["z_max"]),
            (row["x0"] + nx * eps, row["y0"] + ny * eps, row["z_max"]),
        ]
        ax3d.add_collection3d(Poly3DCollection([face], facecolors="#0B83BD", edgecolors="#0A5D86", linewidths=0.15, alpha=0.95))
        xs = [face[0][0], face[1][0], face[2][0], face[3][0], face[0][0]]
        ys = [face[0][1], face[1][1], face[2][1], face[3][1], face[0][1]]
        zs = [face[0][2], face[1][2], face[2][2], face[3][2], face[0][2]]
        ax3d.plot(xs, ys, zs, color="#006FA6", linewidth=0.7, alpha=1.0)
    ax3d.set_xlim(-12, 58)
    ax3d.set_ylim(-14, 54)
    ax3d.set_zlim(0, 18)
    ax3d.view_init(elev=24, azim=-127)
    ax3d.set_axis_off()
    ax3d.set_title("(a) L-shaped massing and windows", pad=2)

    plot_zones(ax_zone)
    style_axes(ax_zone)
    ax_zone.set_xlim(-3, 53)
    ax_zone.set_ylim(-4, 48)
    ax_zone.set_title("(b) Ground-floor thermal-zone schema")

    plot_zones(ax_candidates)
    plot_windows_plan(ax_candidates, windows)
    plot_candidates(ax_candidates, candidates, label_all=True)
    style_axes(ax_candidates)
    ax_candidates.set_xlim(-14, 62)
    ax_candidates.set_ylim(-14, 56)
    ax_candidates.set_title("(c) Candidate tree positions")

    plot_zones(ax_windows)
    plot_windows_plan(ax_windows, windows)
    for segment in SEGMENTS:
        mid = segment_point(segment, segment.length * 0.5, 2.2)
        ax_windows.text(mid[0], mid[1], segment.label, ha="center", va="center", fontsize=7.5, color="#333333")
    style_axes(ax_windows)
    ax_windows.set_xlim(-6, 56)
    ax_windows.set_ylim(-8, 50)
    ax_windows.set_title("(d) Discrete window strips and facade labels")

    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG_DIR / "l_shape_complex_geometry_overview.png", bbox_inches="tight")
    fig.savefig(FIG_DIR / "l_shape_complex_geometry_overview.pdf", bbox_inches="tight")
    plt.close(fig)


def plot_representative_layouts(candidates: pd.DataFrame, layouts: pd.DataFrame, windows: pd.DataFrame) -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "figure.dpi": 220,
            "savefig.dpi": 320,
            "axes.titlesize": 12,
            "axes.labelsize": 9,
            "xtick.labelsize": 8,
            "ytick.labelsize": 8,
            "legend.fontsize": 9,
        }
    )
    rows = layouts[layouts["layout_id"] != "LG000"].reset_index(drop=True)
    fig, axes = plt.subplots(2, 3, figsize=(12.0, 7.5))
    for ax, (_, layout) in zip(axes.ravel(), rows.iterrows()):
        selected = set(str(layout["selected_positions"]).split(";")) if layout["selected_positions"] else set()
        plot_zones(ax)
        plot_windows_plan(ax, windows)
        plot_candidates(ax, candidates, label_all=False, selected=selected)
        style_axes(ax)
        ax.set_xlim(-14, 62)
        ax.set_ylim(-14, 56)
        ax.set_title(f"{layout['layout_id']} | {layout['layout_name']} | N={int(layout['N_tree'])}", pad=7)
    handles = [
        plt.Line2D([0], [0], marker="o", color="w", markerfacecolor="#4E79A7", markersize=8, label="South-facing influence"),
        plt.Line2D([0], [0], marker="o", color="w", markerfacecolor="#59A14F", markersize=8, label="East-facing influence"),
        plt.Line2D([0], [0], marker="o", color="w", markerfacecolor="#E15759", markersize=8, label="West-facing influence"),
        plt.Line2D([0], [0], marker="o", color="w", markerfacecolor="#BFC5CC", markersize=6, label="Candidate"),
    ]
    fig.legend(handles=handles, ncol=4, loc="lower center", frameon=False, bbox_to_anchor=(0.5, 0.01))
    fig.subplots_adjust(bottom=0.11, hspace=0.24, wspace=0.16)
    fig.savefig(FIG_DIR / "l_shape_representative_layouts.png", bbox_inches="tight")
    fig.savefig(FIG_DIR / "l_shape_representative_layouts.pdf", bbox_inches="tight")
    plt.close(fig)


def write_summary(candidates: pd.DataFrame, windows: pd.DataFrame, layouts: pd.DataFrame) -> None:
    lines = [
        "# L-shaped complex-geometry demonstration",
        "",
        f"- Footprint area: {abs(polygon_area(FOOTPRINT)):.1f} m2 per floor.",
        f"- Total floor area: {abs(polygon_area(FOOTPRINT)) * N_FLOORS:.1f} m2.",
        f"- Floors: {N_FLOORS}; total height: {TOTAL_HEIGHT:.2f} m.",
        f"- Candidate tree positions: {len(candidates)}.",
        "- North-facing facade windows and envelope surfaces are retained, but north-facing edge candidates are excluded to match the main prototype.",
        f"- Window strips: {len(windows)}.",
        "- Window-strip positions are randomized along each facade with a fixed seed and repeated across floors, so vertical alignment is preserved.",
        f"- Representative layouts including no-tree: {len(layouts)}.",
        "",
        "## Candidate counts",
        "",
    ]
    counts = candidates.groupby(["edge_type", "distance_layer"]).size().reset_index(name="count")
    for _, row in counts.iterrows():
        lines.append(f"- {row['edge_type']} / {row['distance_layer']}: {int(row['count'])}.")
    lines.extend(["", "## Representative layouts", ""])
    for _, row in layouts.iterrows():
        lines.append(f"- {row['layout_id']} {row['layout_name']}: N={int(row['N_tree'])}, positions={row['selected_positions']}.")
    (DATA_DIR / "l_shape_demo_summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    candidates = generate_candidates()
    windows = generate_windows()
    layouts = layout_records(candidates)
    save_tables(candidates, windows, layouts)
    plot_overview(candidates, windows)
    write_summary(candidates, windows, layouts)
    print(f"Candidate positions: {len(candidates)}")
    print(f"Window strips: {len(windows)}")
    print(f"Representative layouts: {len(layouts)}")
    print(FIG_DIR / "l_shape_3d_building_and_zones.png")
    print(FIG_DIR / "l_shape_floorplan_with_tree_candidates.png")
    print(FIG_DIR / "l_shape_complex_geometry_overview.png")
    print(DATA_DIR / "l_shape_demo_summary.md")


if __name__ == "__main__":
    main()
