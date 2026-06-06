"""Create CoA complex-building geometry and optimized-layout manuscript figures.

The figure language follows the Medium Office geometry plate: opaque envelope,
blue windows, lightly filled thermal zones, candidate tree positions, and large
panel labels. Tree canopy 3D models are intentionally omitted for the CoA
application figure; this section focuses on geometry transfer and optimization
layout interpretation.
"""

from __future__ import annotations

import importlib.util
import math
import re
import sys
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.collections import LineCollection, PatchCollection, PolyCollection
from matplotlib.lines import Line2D
from matplotlib.patches import Circle, Patch, Polygon as MplPolygon, Rectangle
from mpl_toolkits.mplot3d.art3d import Line3DCollection, Poly3DCollection


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_81 = PROJECT_ROOT / "src" / "81_coa_complex_applicability_demo.py"
FIG_DIR = PROJECT_ROOT / "outputs" / "figures"
TABLE_DIR = PROJECT_ROOT / "outputs" / "tables"
DATA_DIR = PROJECT_ROOT / "data" / "complex_geometry" / "coa_full_method"

CANDIDATES_CSV = DATA_DIR / "coa_full_candidate_positions.csv"
REPS_CSV = TABLE_DIR / "coa_full_optimization_representatives.csv"
VERIFY_CSV = TABLE_DIR / "coa_full_optimization_verification_results.csv"

GEOMETRY_STEM = FIG_DIR / "nature_coa_geometry_overview"
LAYOUT_STEM = FIG_DIR / "nature_coa_optimized_layouts"


COLORS = {
    "black": "#1F1F1F",
    "gray": "#9AA3AD",
    "pale_gray": "#EEF1F2",
    "wall": "#DCE7EC",
    "wall_edge": "#424A4D",
    "window": "#1689BD",
    "south": "#5F8DBB",
    "east": "#62A36F",
    "west": "#D65C5C",
    "north": "#8C77B8",
    "corner": "#D8B75F",
    "grid": "#EAEAEA",
    "zone1": "#F3CCD5",
    "zone2": "#CFE3EA",
    "zone3": "#D7CBEA",
    "zone4": "#F4E7B8",
    "zone5": "#CAE3D7",
}

FACADE_COLORS = {
    "South": COLORS["south"],
    "East": COLORS["east"],
    "West": COLORS["west"],
    "North": COLORS["north"],
    "Corner": COLORS["corner"],
}

ZONE_COLORS = [
    COLORS["zone1"],
    COLORS["zone2"],
    COLORS["zone3"],
    COLORS["zone4"],
    COLORS["zone5"],
    "#E5D8C7",
    "#C9D7EE",
    "#D4E7C9",
    "#E8D5E4",
    "#DDE3BF",
    "#D5E4F2",
    "#F0D7C8",
]


def load_module(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot load module from {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


coa = load_module(SRC_81, "coa_geometry_layout_base")


def apply_style() -> None:
    mpl.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "DejaVu Sans", "Liberation Sans"],
            "svg.fonttype": "none",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "font.size": 14.0,
            "axes.titlesize": 16.2,
            "axes.labelsize": 13.4,
            "xtick.labelsize": 12.0,
            "ytick.labelsize": 12.0,
            "legend.fontsize": 13.0,
            "axes.linewidth": 0.85,
            "axes.spines.right": False,
            "axes.spines.top": False,
            "figure.facecolor": "white",
            "savefig.facecolor": "white",
        }
    )


def panel_label(ax, label: str, x: float = -0.055, y: float = 1.025) -> None:
    text_kwargs = {
        "transform": ax.transAxes,
        "ha": "left",
        "va": "bottom",
        "fontsize": 26,
        "fontweight": "bold",
        "color": "black",
    }
    if hasattr(ax, "text2D"):
        ax.text2D(x, y, label, **text_kwargs)
    else:
        ax.text(x, y, label, **text_kwargs)


def save_pub(fig: plt.Figure, stem: Path) -> None:
    stem.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(stem.with_suffix(".png"), dpi=600, bbox_inches="tight", pad_inches=0.04)
    fig.savefig(stem.with_suffix(".pdf"), bbox_inches="tight", pad_inches=0.04)
    fig.savefig(stem.with_suffix(".svg"), bbox_inches="tight", pad_inches=0.04)
    fig.savefig(stem.with_suffix(".tiff"), dpi=600, bbox_inches="tight", pad_inches=0.04)


def zone_parts(zone_name: str) -> tuple[int, int, str]:
    match = re.search(r"zone_\d+_(\d+)_N_(\d+)", str(zone_name), flags=re.IGNORECASE)
    if match:
        floor = int(match.group(1))
        zone_id = int(match.group(2))
        return floor, zone_id, f"F{floor}-Z{zone_id:02d}"
    return 0, 999, str(zone_name).replace("_IDEAL_LOADS", "")


def polygon_area_xy(points: np.ndarray) -> float:
    if len(points) < 3:
        return 0.0
    x = points[:, 0]
    y = points[:, 1]
    return float(abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))) / 2.0)


def polygon_centroid_xy(points: np.ndarray) -> np.ndarray:
    area2 = 0.0
    cx = 0.0
    cy = 0.0
    for i in range(len(points)):
        x0, y0 = points[i, 0], points[i, 1]
        x1, y1 = points[(i + 1) % len(points), 0], points[(i + 1) % len(points), 1]
        cross = x0 * y1 - x1 * y0
        area2 += cross
        cx += (x0 + x1) * cross
        cy += (y0 + y1) * cross
    if abs(area2) < 1e-9:
        return points[:, :2].mean(axis=0)
    return np.array([cx / (3.0 * area2), cy / (3.0 * area2)])


def floor_zone_polygons(surfaces: list[dict]) -> dict[int, dict[str, list[np.ndarray]]]:
    floors: dict[int, dict[str, list[np.ndarray]]] = {}
    for surface in surfaces:
        if str(surface["surface_type"]).lower() != "floor":
            continue
        floor, _zone_id, _label = zone_parts(surface["zone"])
        if floor <= 0:
            continue
        poly = np.array([[v[0], v[1]] for v in surface["vertices"]], dtype=float)
        if polygon_area_xy(poly) <= 1e-6:
            continue
        floors.setdefault(floor, {}).setdefault(str(surface["zone"]), []).append(poly)
    return floors


def exterior_wall_lines(surfaces: list[dict], floor: int | None = None) -> list[np.ndarray]:
    lines: list[np.ndarray] = []
    z_floor = {1: 0.1, 2: 4.6, 3: 9.1}
    for surface in surfaces:
        if str(surface["surface_type"]).lower() != "wall" or str(surface["outside"]).lower() != "outdoors":
            continue
        z_values = [float(vertex[2]) for vertex in surface["vertices"]]
        if floor is not None:
            if not (min(z_values) <= z_floor[floor] + 0.6 and max(z_values) >= z_floor[floor] + 2.0):
                continue
        segment = coa.wall_bottom_segment(surface)
        if segment is None:
            continue
        p0, p1 = segment
        lines.append(np.array([[p0[0], p0[1]], [p1[0], p1[1]]], dtype=float))
    return lines


def window_plan_lines(windows: list[dict], floor: int | None = None) -> list[np.ndarray]:
    lines: list[np.ndarray] = []
    floor_ranges = {1: (0.1, 4.6), 2: (4.6, 9.1), 3: (9.1, 13.6)}
    for window in windows:
        vertices = np.array(window["vertices"], dtype=float)
        if floor is not None:
            z0, z1 = floor_ranges[floor]
            if vertices[:, 2].max() <= z0 + 0.1 or vertices[:, 2].min() >= z1 - 0.1:
                continue
        xy = vertices[:, :2]
        # Use the longest edge in plan view as the window mark.
        best = None
        best_dist = -1.0
        for i, p0 in enumerate(xy):
            for p1 in xy[i + 1 :]:
                dist = float(np.linalg.norm(p1 - p0))
                if dist > best_dist:
                    best = np.array([p0, p1], dtype=float)
                    best_dist = dist
        if best is not None and best_dist > 0.2:
            lines.append(best)
    return lines


def data_bounds(surfaces: list[dict], candidates: pd.DataFrame | None = None) -> tuple[float, float, float, float]:
    points = np.array([v for s in surfaces for v in s["vertices"]], dtype=float)
    xs = list(points[:, 0])
    ys = list(points[:, 1])
    if candidates is not None:
        xs.extend(candidates["x"].astype(float).tolist())
        ys.extend(candidates["y"].astype(float).tolist())
    return min(xs), max(xs), min(ys), max(ys)


def floor_bounds(floors: dict[int, dict[str, list[np.ndarray]]], floor: int) -> tuple[float, float, float, float]:
    polys = [poly for zone_polys in floors[floor].values() for poly in zone_polys]
    pts = np.vstack(polys)
    return float(pts[:, 0].min()), float(pts[:, 0].max()), float(pts[:, 1].min()), float(pts[:, 1].max())


def zone_centroids(zone_polys: dict[str, list[np.ndarray]]) -> dict[str, np.ndarray]:
    centers: dict[str, np.ndarray] = {}
    for zone, polys in zone_polys.items():
        weighted = np.zeros(2)
        total = 0.0
        for poly in polys:
            area = polygon_area_xy(poly)
            weighted += polygon_centroid_xy(poly) * area
            total += area
        if total > 0:
            centers[zone] = weighted / total
    return centers


def boundary_segments(polys: list[np.ndarray], decimals: int = 3) -> list[np.ndarray]:
    """Return zone boundary segments while hiding IDF floor triangulation."""

    edge_counts: dict[tuple[tuple[float, float], tuple[float, float]], int] = {}
    edge_points: dict[tuple[tuple[float, float], tuple[float, float]], tuple[np.ndarray, np.ndarray]] = {}
    for poly in polys:
        for idx in range(len(poly)):
            p0 = np.array(poly[idx], dtype=float)
            p1 = np.array(poly[(idx + 1) % len(poly)], dtype=float)
            key0 = tuple(np.round(p0, decimals=decimals))
            key1 = tuple(np.round(p1, decimals=decimals))
            key = tuple(sorted([key0, key1]))
            edge_counts[key] = edge_counts.get(key, 0) + 1
            edge_points[key] = (p0, p1)
    return [np.array(edge_points[key], dtype=float) for key, count in edge_counts.items() if count == 1]


def all_zone_boundary_segments(zone_polys: dict[str, list[np.ndarray]]) -> list[np.ndarray]:
    lines: list[np.ndarray] = []
    for polys in zone_polys.values():
        lines.extend(boundary_segments(polys))
    return lines


def footprint_boundary_segments(zone_polys: dict[str, list[np.ndarray]]) -> list[np.ndarray]:
    polys = [poly for zone_items in zone_polys.values() for poly in zone_items]
    return boundary_segments(polys)


def draw_scale_bar(ax: plt.Axes, x: float, y: float, length: float = 5.0) -> None:
    ax.plot([x, x + length], [y, y], color="#222222", lw=1.25, solid_capstyle="butt")
    ax.plot([x, x], [y - 0.35, y + 0.35], color="#222222", lw=1.25)
    ax.plot([x + length, x + length], [y - 0.35, y + 0.35], color="#222222", lw=1.25)
    ax.text(
        x + length / 2,
        y + 0.62,
        f"{int(length)} m",
        ha="center",
        va="bottom",
        fontsize=12.8,
        color="#111111",
    )


def draw_scale_bar_bottom_left(ax: plt.Axes, length: float = 5.0) -> None:
    x0, x1 = ax.get_xlim()
    y0, y1 = ax.get_ylim()
    draw_scale_bar(ax, x0 + 5.0, y0 + 0.35, length=length)


def draw_candidate_points(
    ax: plt.Axes,
    candidates: pd.DataFrame,
    annotate: bool = False,
    label_fontsize: float = 9.8,
) -> None:
    for facade, group in candidates.groupby("facade", sort=False):
        ax.scatter(
            group["x"],
            group["y"],
            s=30,
            color=FACADE_COLORS.get(facade, COLORS["gray"]),
            marker="^" if facade == "West" else ("s" if facade in {"East", "North"} else "o"),
            edgecolors="white",
            linewidths=0.45,
            zorder=8,
            label=f"{facade} candidates",
        )
        if annotate:
            for row in group.itertuples():
                ax.text(
                    float(row.x) + 0.6,
                    float(row.y) + 0.55,
                    str(row.position_id).replace("GB", "P"),
                    fontsize=label_fontsize,
                    color="#222222",
                    ha="left",
                    va="bottom",
                    zorder=10,
                )


def draw_floor_plan(
    ax: plt.Axes,
    floor: int,
    floors: dict[int, dict[str, list[np.ndarray]]],
    surfaces: list[dict],
    windows: list[dict],
    bounds: tuple[float, float, float, float],
    candidates: pd.DataFrame | None = None,
    title: str | None = None,
    show_legend: bool = False,
    zone_label_fontsize: float = 9.2,
    label_offsets: dict[str, tuple[float, float]] | None = None,
    candidate_label_fontsize: float = 9.8,
    title_pad: float = 8.0,
    top_pad_extra: float = 0.0,
    axis_anchor: str = "C",
    title_inside: bool = False,
) -> None:
    zone_polys = floors[floor]
    patches = []
    facecolors = []
    for idx, zone in enumerate(sorted(zone_polys, key=lambda z: zone_parts(z)[1])):
        for poly in zone_polys[zone]:
            patches.append(MplPolygon(poly, closed=True))
            facecolors.append(ZONE_COLORS[idx % len(ZONE_COLORS)])
    pc = PatchCollection(
        patches,
        facecolor=facecolors,
        edgecolor="none",
        linewidth=0.0,
        alpha=0.78,
        zorder=1,
    )
    ax.add_collection(pc)
    boundary = all_zone_boundary_segments(zone_polys)
    if boundary:
        ax.add_collection(LineCollection(boundary, colors="#5A5A5A", linewidths=0.85, zorder=2))

    wall_lines = exterior_wall_lines(surfaces, floor=floor)
    if wall_lines:
        ax.add_collection(LineCollection(wall_lines, colors="#111111", linewidths=1.0, zorder=3))
    win_lines = window_plan_lines(windows, floor=floor)
    if win_lines:
        ax.add_collection(LineCollection(win_lines, colors=COLORS["window"], linewidths=2.0, zorder=4, capstyle="round"))

    centers = zone_centroids(zone_polys)
    for zone, center in centers.items():
        _floor, _zone_id, label = zone_parts(zone)
        offset = np.array((label_offsets or {}).get(label, (0.0, 0.0)), dtype=float)
        ax.text(
            center[0] + offset[0],
            center[1] + offset[1],
            label,
            ha="center",
            va="center",
            fontsize=zone_label_fontsize,
            color="#202020",
            zorder=6,
        )

    if candidates is not None:
        ax.scatter(candidates["x"], candidates["y"], s=17, color="#C8CDD2", edgecolors="none", alpha=0.55, zorder=5)
        draw_candidate_points(ax, candidates, annotate=True, label_fontsize=candidate_label_fontsize)

    x_min, x_max, y_min, y_max = bounds
    pad = 4.5 if candidates is None else 7.5
    ax.set_xlim(x_min - pad, x_max + pad)
    ax.set_ylim(y_min - pad, y_max + pad + top_pad_extra)
    ax.set_aspect("equal", adjustable="box")
    ax.set_anchor(axis_anchor)
    title_text = title or f"Floor {floor} thermal zones"
    if title_inside:
        ax.text(
            0.5,
            0.965,
            title_text,
            transform=ax.transAxes,
            ha="center",
            va="top",
            fontsize=mpl.rcParams["axes.titlesize"],
            color="#111111",
            zorder=20,
        )
    else:
        ax.set_title(title_text, pad=title_pad)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_xlabel("")
    ax.set_ylabel("")
    ax.grid(False)
    for spine in ax.spines.values():
        spine.set_visible(False)
    draw_scale_bar_bottom_left(ax, length=5.0)
    if show_legend:
        handles = [
            Line2D([0], [0], color=COLORS["window"], lw=2.2, label="Windows"),
            Line2D([0], [0], marker="o", color="none", markerfacecolor="#C8CDD2", markersize=5, label="Candidate site"),
            Line2D([0], [0], marker="o", color="none", markerfacecolor=COLORS["south"], markersize=5, label="South"),
            Line2D([0], [0], marker="s", color="none", markerfacecolor=COLORS["east"], markersize=5, label="East/North"),
            Line2D([0], [0], marker="^", color="none", markerfacecolor=COLORS["west"], markersize=5, label="West"),
            Line2D([0], [0], marker="o", color="none", markerfacecolor=COLORS["corner"], markersize=5, label="Corner"),
        ]
        ax.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, -0.33), ncol=6, frameon=False)


def draw_dimension_3d(ax, start: np.ndarray, end: np.ndarray, text: str, text_offset: np.ndarray) -> None:
    ax.plot([start[0], end[0]], [start[1], end[1]], [start[2], end[2]], color="#222222", lw=1.0)
    midpoint = (start + end) / 2 + text_offset
    ax.text(midpoint[0], midpoint[1], midpoint[2], text, fontsize=9.2, ha="center", va="center", color="#111111")


def project_xyz(points: np.ndarray) -> np.ndarray:
    """Simple paper-style axonometric projection for stable 2D rendering."""

    pts = np.array(points, dtype=float)
    u = pts[:, 0] - 0.46 * pts[:, 1]
    v = 1.55 * pts[:, 2] + 0.24 * pts[:, 0] + 0.34 * pts[:, 1]
    return np.column_stack([u, v])


def projection_depth(points: np.ndarray) -> float:
    """Depth coordinate consistent with the axonometric projection.

    Larger values are closer to the viewer for the current projection basis.
    """

    pts = np.array(points, dtype=float)
    depth_vector = np.array([-0.713, -1.55, 0.4504], dtype=float)
    return float(pts.mean(axis=0).dot(depth_vector))


def draw_projected_dimension(ax: plt.Axes, p0: np.ndarray, p1: np.ndarray, text: str, offset: np.ndarray) -> None:
    q0, q1 = project_xyz(np.array([p0, p1], dtype=float))
    ax.plot([q0[0], q1[0]], [q0[1], q1[1]], color="#222222", lw=1.0)
    mid = (q0 + q1) / 2 + offset
    ax.text(
        mid[0],
        mid[1],
        text,
        ha="center",
        va="center",
        fontsize=9.5,
        color="#111111",
        bbox={"facecolor": "white", "edgecolor": "none", "pad": 1.0, "alpha": 0.85},
    )


def draw_axonometric_geometry(
    ax: plt.Axes, surfaces: list[dict], windows: list[dict], floors: dict[int, dict[str, list[np.ndarray]]]
) -> None:
    visible_orientations = {"South", "East"}
    wall_polys = []
    roof_polys = []
    wall_depth = []
    roof_depth = []
    for surface in surfaces:
        vertices = np.array(surface["vertices"], dtype=float)
        stype = str(surface["surface_type"]).lower()
        if stype == "wall" and str(surface["outside"]).lower() == "outdoors":
            wall_polys.append(project_xyz(vertices))
            wall_depth.append(projection_depth(vertices))
        elif stype == "roof":
            roof_polys.append(project_xyz(vertices))
            roof_depth.append(projection_depth(vertices))

    for idx in np.argsort(roof_depth):
        ax.add_patch(
            MplPolygon(
                roof_polys[int(idx)],
                closed=True,
                facecolor="#C9D2D8",
                edgecolor="none",
                linewidth=0.0,
                zorder=1,
            )
        )
    for idx in np.argsort(wall_depth):
        ax.add_patch(
            MplPolygon(
                wall_polys[int(idx)],
                closed=True,
                facecolor=COLORS["wall"],
                edgecolor=COLORS["wall_edge"],
                linewidth=0.42,
                zorder=2,
            )
        )

    window_depths = []
    projected_windows = []
    for window in windows:
        # The axonometric view shows the front/right envelope; back-facing
        # windows are omitted instead of being drawn through opaque walls.
        if window.get("orientation") not in visible_orientations:
            continue
        vertices = np.array(window["vertices"], dtype=float)
        parent = window.get("parent_surface")
        normal = np.array(parent["normal"] if parent is not None else window["normal"], dtype=float)
        vertices = vertices + normal * 0.12
        projected_windows.append(project_xyz(vertices))
        window_depths.append(projection_depth(vertices))
    for idx in np.argsort(window_depths):
        ax.add_patch(
            MplPolygon(
                projected_windows[int(idx)],
                closed=True,
                facecolor=COLORS["window"],
                edgecolor="#075475",
                linewidth=0.35,
                alpha=0.98,
                zorder=4,
            )
        )

    points = np.array([v for s in surfaces for v in s["vertices"]], dtype=float)
    projected = project_xyz(points)
    x_min, x_max = float(points[:, 0].min()), float(points[:, 0].max())
    y_min, y_max = float(points[:, 1].min()), float(points[:, 1].max())
    z_min, z_max = float(points[:, 2].min()), float(points[:, 2].max())
    draw_projected_dimension(
        ax,
        np.array([x_min, y_min - 4.0, z_min]),
        np.array([x_max, y_min - 4.0, z_min]),
        f"{x_max - x_min:.1f} m",
        np.array([0.0, -2.0]),
    )
    draw_projected_dimension(
        ax,
        np.array([x_max + 4.0, y_min, z_min]),
        np.array([x_max + 4.0, y_max, z_min]),
        f"{y_max - y_min:.1f} m",
        np.array([5.0, -1.4]),
    )
    draw_projected_dimension(
        ax,
        np.array([x_max + 5.0, y_max + 2.0, z_min]),
        np.array([x_max + 5.0, y_max + 2.0, z_max]),
        f"{z_max - z_min:.1f} m",
        np.array([4.1, 1.0]),
    )
    ax.set_xlim(projected[:, 0].min() - 7.0, projected[:, 0].max() + 9.0)
    ax.set_ylim(projected[:, 1].min() - 8.0, projected[:, 1].max() + 7.0)
    ax.set_aspect("equal", adjustable="box")
    ax.set_axis_off()
    ax.set_title("3D building geometry and windows", pad=8)


def draw_extruded_footprint_geometry(
    ax: plt.Axes, surfaces: list[dict], windows: list[dict], floors: dict[int, dict[str, list[np.ndarray]]]
) -> None:
    """Clean 2.5D geometry panel based on the footprint envelope.

    The EnergyPlus wall surfaces contain many coplanar fragments, which can make
    a small manuscript panel visually noisy. For this overview panel we extrude
    the floor-1 exterior footprint, then place only the visible facade windows.
    """

    points = np.array([v for s in surfaces for v in s["vertices"]], dtype=float)
    x_min, x_max = float(points[:, 0].min()), float(points[:, 0].max())
    y_min, y_max = float(points[:, 1].min()), float(points[:, 1].max())
    z_min, z_max = float(points[:, 2].min()), float(points[:, 2].max())

    items: list[tuple[float, np.ndarray, str, float, int]] = []
    for line in footprint_boundary_segments(floors[1]):
        p0, p1 = np.array(line[0], dtype=float), np.array(line[1], dtype=float)
        quad3d = np.array(
            [
                [p0[0], p0[1], z_min],
                [p1[0], p1[1], z_min],
                [p1[0], p1[1], z_max],
                [p0[0], p0[1], z_max],
            ],
            dtype=float,
        )
        length = float(np.linalg.norm(p1 - p0))
        if length > 0.4:
            items.append((projection_depth(quad3d), project_xyz(quad3d), COLORS["wall"], 0.55, 2))

    for zone_polys in floors[1].values():
        for poly in zone_polys:
            roof3d = np.column_stack([poly[:, 0], poly[:, 1], np.full(len(poly), z_max + 0.03)])
            items.append((projection_depth(roof3d), project_xyz(roof3d), "#C9D2D8", 0.0, 1))

    for _depth, poly, facecolor, linewidth, zorder in sorted(items, key=lambda item: item[0]):
        ax.add_patch(
            MplPolygon(
                poly,
                closed=True,
                facecolor=facecolor,
                edgecolor=COLORS["wall_edge"] if linewidth > 0 else "none",
                linewidth=linewidth,
                alpha=1.0,
                zorder=zorder,
            )
        )

    visible_orientations = {"South", "East"}
    projected_windows: list[tuple[float, np.ndarray]] = []
    for window in windows:
        if window.get("orientation") not in visible_orientations:
            continue
        vertices = np.array(window["vertices"], dtype=float)
        parent = window.get("parent_surface")
        normal = np.array(parent["normal"] if parent is not None else window["normal"], dtype=float)
        vertices = vertices + normal * 0.22
        projected_windows.append((projection_depth(vertices), project_xyz(vertices)))
    for _depth, poly in sorted(projected_windows, key=lambda item: item[0]):
        ax.add_patch(
            MplPolygon(
                poly,
                closed=True,
                facecolor=COLORS["window"],
                edgecolor="#075475",
                linewidth=0.35,
                alpha=0.98,
                zorder=5,
            )
        )

    draw_projected_dimension(
        ax,
        np.array([x_min, y_min - 4.0, z_min]),
        np.array([x_max, y_min - 4.0, z_min]),
        f"{x_max - x_min:.1f} m",
        np.array([0.0, -1.9]),
    )
    draw_projected_dimension(
        ax,
        np.array([x_max + 4.0, y_min, z_min]),
        np.array([x_max + 4.0, y_max, z_min]),
        f"{y_max - y_min:.1f} m",
        np.array([4.6, -1.2]),
    )
    draw_projected_dimension(
        ax,
        np.array([x_max + 5.0, y_max + 2.0, z_min]),
        np.array([x_max + 5.0, y_max + 2.0, z_max]),
        f"{z_max - z_min:.1f} m",
        np.array([4.0, 1.0]),
    )

    all_projected = project_xyz(points)
    ax.set_xlim(all_projected[:, 0].min() - 9.0, all_projected[:, 0].max() + 14.0)
    ax.set_ylim(all_projected[:, 1].min() - 8.0, all_projected[:, 1].max() + 8.0)
    ax.set_aspect("equal", adjustable="box")
    ax.set_axis_off()
    ax.set_title("3D building geometry and windows", pad=8)


def draw_two_facade_geometry(ax: plt.Axes, surfaces: list[dict], windows: list[dict]) -> None:
    """Draw the north facade using actual wall setbacks and side returns."""

    points = np.array([v for s in surfaces for v in s["vertices"]], dtype=float)
    x_min, x_max = float(points[:, 0].min()), float(points[:, 0].max())
    y_min, y_max = float(points[:, 1].min()), float(points[:, 1].max())
    z_min, z_max = float(points[:, 2].min()), float(points[:, 2].max())
    depth = y_max - y_min
    north_band_threshold = y_min + 0.45 * depth
    roof_band_threshold = y_min + 0.35 * depth
    floors = floor_zone_polygons(surfaces)

    def proj(points3d: np.ndarray) -> np.ndarray:
        pts = np.array(points3d, dtype=float)
        dy = y_max - pts[:, 1]
        u = pts[:, 0] + 0.34 * dy
        v = 1.48 * pts[:, 2] + 0.20 * dy
        return np.column_stack([u, v])

    def dim_line(p0: np.ndarray, p1: np.ndarray, text: str, offset: np.ndarray) -> None:
        q0, q1 = proj(np.array([p0, p1], dtype=float))
        ax.plot([q0[0], q1[0]], [q0[1], q1[1]], color="#222222", lw=1.0, zorder=30)
        direction = q1 - q0
        norm = float(np.linalg.norm(direction))
        if norm > 1e-9:
            cap = np.array([-direction[1], direction[0]], dtype=float) / norm * 1.1
            ax.plot([q0[0] - cap[0], q0[0] + cap[0]], [q0[1] - cap[1], q0[1] + cap[1]], color="#222222", lw=1.0, zorder=30)
            ax.plot([q1[0] - cap[0], q1[0] + cap[0]], [q1[1] - cap[1], q1[1] + cap[1]], color="#222222", lw=1.0, zorder=30)
        mid = (q0 + q1) / 2 + offset
        ax.text(
            mid[0],
            mid[1],
            text,
            ha="center",
            va="center",
            fontsize=14.0,
            color="#111111",
            zorder=31,
        )

    roof_items: list[tuple[float, np.ndarray]] = []
    roof_rects_by_z: dict[float, list[tuple[float, float, float, float]]] = {}
    for surface in surfaces:
        if str(surface["surface_type"]).lower() != "roof":
            continue
        roof3d = np.array(surface["vertices"], dtype=float)
        if float(roof3d[:, 1].max()) < roof_band_threshold:
            continue
        z_key = round(float(roof3d[:, 2].mean()), 2)
        roof_rects_by_z.setdefault(z_key, []).append(
            (
                float(roof3d[:, 0].min()),
                float(roof3d[:, 0].max()),
                float(roof3d[:, 1].min()),
                float(roof3d[:, 1].max()),
            )
        )
        roof3d = roof3d.copy()
        roof3d[:, 2] += 0.02
        roof_items.append((float(y_max - roof3d[:, 1].mean()), roof3d))
    for _depth, roof3d in sorted(roof_items, key=lambda item: item[0], reverse=True):
        ax.add_patch(
            MplPolygon(
                proj(roof3d),
                closed=True,
                facecolor="#C9D2D8",
                edgecolor="none",
                linewidth=0.0,
                zorder=5,
            )
        )
    for z_key, rects in roof_rects_by_z.items():
        segments = rectangle_union_boundary_segments(rects)
        if not segments:
            continue
        projected_segments = []
        for segment in segments:
            segment3d = np.column_stack(
                [
                    segment[:, 0],
                    segment[:, 1],
                    np.full(len(segment), z_key + 0.045),
                ]
            )
            projected_segments.append(proj(segment3d))
        ax.add_collection(LineCollection(projected_segments, colors="#6C767B", linewidths=0.55, zorder=12))

    visible_orientations = {"North", "East", "West"}
    wall_items: list[tuple[float, np.ndarray, str]] = []
    for surface in surfaces:
        if str(surface["surface_type"]).lower() != "wall" or str(surface["outside"]).lower() != "outdoors":
            continue
        orientation = str(surface.get("orientation"))
        if orientation not in visible_orientations:
            continue
        vertices = np.array(surface["vertices"], dtype=float)
        if orientation in {"East", "West"} and float(vertices[:, 1].max()) < north_band_threshold:
            continue
        wall_items.append((float(y_max - vertices[:, 1].mean()), vertices, orientation))
    for _depth, vertices, orientation in sorted(wall_items, key=lambda item: item[0], reverse=True):
        ax.add_patch(
            MplPolygon(
                proj(vertices),
                closed=True,
                facecolor="#D6E3E8" if orientation in {"East", "West"} else COLORS["wall"],
                edgecolor=COLORS["wall_edge"],
                linewidth=0.55,
                zorder=4,
            )
        )

    for window in windows:
        orientation = str(window.get("orientation"))
        vertices = np.array(window["vertices"], dtype=float)
        if orientation == "North":
            draw_vertices = vertices.copy()
            draw_vertices[:, 1] += 0.05
        elif orientation == "East" and float(vertices[:, 1].max()) >= north_band_threshold:
            draw_vertices = vertices.copy()
            draw_vertices[:, 0] += 0.05
        else:
            continue
        ax.add_patch(
            MplPolygon(
                proj(draw_vertices),
                closed=True,
                facecolor=COLORS["window"],
                edgecolor="#075475",
                linewidth=0.35,
                zorder=10,
            )
        )

    dim_line(
        np.array([x_min, y_max + 4.0, z_min]),
        np.array([x_max, y_max + 4.0, z_min]),
        f"{x_max - x_min:.1f} m",
        np.array([0.0, -1.9]),
    )
    dim_line(
        np.array([x_max + 4.0, y_max, z_min]),
        np.array([x_max + 4.0, y_min, z_min]),
        f"{depth:.1f} m",
        np.array([3.8, -1.0]),
    )
    dim_line(
        np.array([x_min - 5.0, y_max + 2.0, z_min]),
        np.array([x_min - 5.0, y_max + 2.0, z_max]),
        f"{z_max - z_min:.1f} m",
        np.array([-3.3, 0.9]),
    )

    projected = proj(
        np.array(
            [
                [x_min, north_band_threshold, z_min],
                [x_max, north_band_threshold, z_min],
                [x_max, y_max, z_min],
                [x_min, y_max, z_min],
                [x_min, north_band_threshold, z_max],
                [x_max, north_band_threshold, z_max],
                [x_max, y_max, z_max],
                [x_min, y_max, z_max],
            ],
            dtype=float,
        )
    )
    ax.set_xlim(projected[:, 0].min() - 13.0, projected[:, 0].max() + 12.0)
    ax.set_ylim(projected[:, 1].min() - 6.0, projected[:, 1].max() + 6.5)
    ax.set_aspect("equal", adjustable="box")
    ax.set_axis_off()
    ax.set_title("3D building geometry and windows", pad=10)


def draw_3d_geometry(ax, surfaces: list[dict], windows: list[dict], floors: dict[int, dict[str, list[np.ndarray]]]) -> None:
    walls = []
    roofs = []
    for surface in surfaces:
        stype = str(surface["surface_type"]).lower()
        if stype == "wall" and str(surface["outside"]).lower() == "outdoors":
            walls.append(np.array(surface["vertices"], dtype=float))
        elif stype == "roof":
            roofs.append(np.array(surface["vertices"], dtype=float))

    ax.add_collection3d(
        Poly3DCollection(
            walls,
            facecolors=COLORS["wall"],
            edgecolors=COLORS["wall_edge"],
            linewidths=0.25,
            alpha=1.0,
            zsort="min",
        )
    )
    ax.add_collection3d(
        Poly3DCollection(
            roofs,
            facecolors="#C9D2D8",
            edgecolors=COLORS["wall_edge"],
            linewidths=0.25,
            alpha=1.0,
            zsort="min",
        )
    )

    window_polys = []
    window_edges = []
    for window in windows:
        orientation = window.get("orientation")
        # Keep only the front/right windows visible from this view; back-facing
        # windows are not drawn through the opaque envelope.
        if orientation not in {"South", "East"}:
            continue
        vertices = np.array(window["vertices"], dtype=float)
        parent = window.get("parent_surface")
        normal = np.array(parent["normal"] if parent is not None else window["normal"], dtype=float)
        vertices = vertices + normal * 0.16
        window_polys.append(vertices)
        for idx in range(len(vertices)):
            window_edges.append(np.array([vertices[idx], vertices[(idx + 1) % len(vertices)]], dtype=float))
    window_collection = Poly3DCollection(
        window_polys,
        facecolors=COLORS["window"],
        edgecolors="#075475",
        linewidths=0.45,
        alpha=0.98,
        zsort="max",
    )
    window_collection.set_sort_zpos(1_000_000)
    ax.add_collection3d(window_collection)
    edge_collection = Line3DCollection(window_edges, colors=COLORS["window"], linewidths=2.0, alpha=1.0, zorder=20)
    edge_collection.set_sort_zpos(1_000_001)
    ax.add_collection3d(edge_collection)

    points = np.array([v for s in surfaces for v in s["vertices"]], dtype=float)
    x_min, x_max = float(points[:, 0].min()), float(points[:, 0].max())
    y_min, y_max = float(points[:, 1].min()), float(points[:, 1].max())
    z_min, z_max = float(points[:, 2].min()), float(points[:, 2].max())
    ax.set_xlim(x_min - 2, x_max + 2)
    ax.set_ylim(y_min - 2, y_max + 2)
    ax.set_zlim(z_min, z_max + 2)
    ax.set_box_aspect((x_max - x_min, y_max - y_min, (z_max - z_min) * 2.15))
    ax.view_init(elev=23, azim=-78)
    ax.set_axis_off()
    ax.set_title("3D building geometry and windows", pad=8)

    # Dimension guides, kept sparse to match the main model figure.
    draw_dimension_3d(
        ax,
        np.array([x_min, y_min - 4.0, z_min]),
        np.array([x_max, y_min - 4.0, z_min]),
        f"{x_max - x_min:.1f} m",
        np.array([0.0, -2.0, -0.2]),
    )
    draw_dimension_3d(
        ax,
        np.array([x_max + 4.0, y_min, z_min]),
        np.array([x_max + 4.0, y_max, z_min]),
        f"{y_max - y_min:.1f} m",
        np.array([2.0, 0.0, -0.2]),
    )
    draw_dimension_3d(
        ax,
        np.array([x_max + 5.0, y_max + 2.0, z_min]),
        np.array([x_max + 5.0, y_max + 2.0, z_max]),
        f"{z_max - z_min:.1f} m",
        np.array([2.0, 0.0, 0.0]),
    )


def projection_u(vertices: np.ndarray, orientation: str) -> np.ndarray:
    if orientation in {"South", "North"}:
        return vertices[:, 0]
    return vertices[:, 1]


def rectangle_union_boundary_segments(rects: list[tuple[float, float, float, float]]) -> list[np.ndarray]:
    """Return exterior segments for a union of axis-aligned rectangles.

    Rectangles are expressed as (x0, x1, y0, y1) in the facade-projection plane.
    """

    if not rects:
        return []
    xs = sorted({round(v, 6) for rect in rects for v in rect[:2]})
    ys = sorted({round(v, 6) for rect in rects for v in rect[2:]})
    occupied: set[tuple[int, int]] = set()
    for x0, x1, y0, y1 in rects:
        rx0, rx1, ry0, ry1 = round(x0, 6), round(x1, 6), round(y0, 6), round(y1, 6)
        for i in range(len(xs) - 1):
            if xs[i] >= rx0 - 1e-6 and xs[i + 1] <= rx1 + 1e-6:
                for j in range(len(ys) - 1):
                    if ys[j] >= ry0 - 1e-6 and ys[j + 1] <= ry1 + 1e-6:
                        occupied.add((i, j))
    segments: list[np.ndarray] = []
    for i, j in occupied:
        x0, x1 = xs[i], xs[i + 1]
        y0, y1 = ys[j], ys[j + 1]
        if (i, j - 1) not in occupied:
            segments.append(np.array([[x0, y0], [x1, y0]], dtype=float))
        if (i, j + 1) not in occupied:
            segments.append(np.array([[x0, y1], [x1, y1]], dtype=float))
        if (i - 1, j) not in occupied:
            segments.append(np.array([[x0, y0], [x0, y1]], dtype=float))
        if (i + 1, j) not in occupied:
            segments.append(np.array([[x1, y0], [x1, y1]], dtype=float))
    return segments


def draw_facade_windows(fig: plt.Figure, spec, surfaces: list[dict], windows: list[dict]) -> None:
    parent = fig.add_subplot(spec)
    parent.set_axis_off()
    panel_label(parent, "b", x=-0.035, y=1.02)
    parent.text(
        0.5,
        1.045,
        "Projected facade windows",
        transform=parent.transAxes,
        ha="center",
        va="bottom",
        fontsize=15.2,
        color="#111111",
    )

    sub = spec.subgridspec(3, 2, height_ratios=[1.0, 1.0, 1.0], hspace=0.42, wspace=0.22)
    positions = {"South": sub[0, :], "East": sub[1, 0], "West": sub[1, 1], "North": sub[2, :]}
    for orientation, slot in positions.items():
        ax = fig.add_subplot(slot)
        walls = [
            surface
            for surface in surfaces
            if str(surface["surface_type"]).lower() == "wall"
            and str(surface["outside"]).lower() == "outdoors"
            and surface["orientation"] == orientation
        ]
        wnds = [window for window in windows if window["orientation"] == orientation]
        u_values = []
        z_values = []
        for wall in walls:
            vertices = np.array(wall["vertices"], dtype=float)
            u_values.extend(projection_u(vertices, orientation).tolist())
            z_values.extend(vertices[:, 2].tolist())
        if not u_values:
            ax.set_axis_off()
            continue
        u_min, u_max = min(u_values), max(u_values)
        z_min, z_max = min(z_values), max(z_values)
        wall_rects: list[tuple[float, float, float, float]] = []
        for wall in walls:
            vertices = np.array(wall["vertices"], dtype=float)
            us = projection_u(vertices, orientation)
            zs = vertices[:, 2]
            wall_rects.append((float(us.min()), float(us.max()), float(zs.min()), float(zs.max())))
            ax.add_patch(
                Rectangle(
                    (float(us.min()), float(zs.min())),
                    float(us.max() - us.min()),
                    float(zs.max() - zs.min()),
                    facecolor=COLORS["pale_gray"],
                    edgecolor="#AAB1B5",
                    linewidth=0.35,
                )
            )
        boundary = rectangle_union_boundary_segments(wall_rects)
        if boundary:
            ax.add_collection(LineCollection(boundary, colors="#687075", linewidths=0.58, zorder=2))
        for window in wnds:
            vertices = np.array(window["vertices"], dtype=float)
            us = projection_u(vertices, orientation)
            zs = vertices[:, 2]
            ax.add_patch(
                Rectangle(
                    (float(us.min()), float(zs.min())),
                    float(us.max() - us.min()),
                    float(zs.max() - zs.min()),
                    facecolor=COLORS["window"],
                    edgecolor="#075475",
                    linewidth=0.25,
                    zorder=3,
                )
            )
        ax.set_xlim(u_min - 1.0, u_max + 1.0)
        ax.set_ylim(z_min - 0.25, z_max + 0.6)
        ax.set_aspect("equal", adjustable="box")
        ax.set_title(f"{orientation} facade", fontsize=11.8, pad=2)
        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_visible(False)
        ax.tick_params(left=False, bottom=False)


def draw_geometry_figure(surfaces: list[dict], windows: list[dict], candidates: pd.DataFrame) -> None:
    floors = floor_zone_polygons(surfaces)
    candidate_bounds = data_bounds(surfaces, candidates)
    floor2_bounds = floor_bounds(floors, 2)
    floor3_bounds = floor_bounds(floors, 3)

    fig = plt.figure(figsize=(14.2, 11.9), constrained_layout=False)
    gs = fig.add_gridspec(
        nrows=3,
        ncols=2,
        height_ratios=[0.80, 1.36, 0.74],
        width_ratios=[1.0, 1.0],
        hspace=0.015,
        wspace=0.14,
    )

    ax3d = fig.add_subplot(gs[0, 0])
    draw_two_facade_geometry(ax3d, surfaces, windows)
    panel_label(ax3d, "a", x=-0.06, y=1.02)

    draw_facade_windows(fig, gs[0, 1], surfaces, windows)

    ax1 = fig.add_subplot(gs[1, :])
    draw_floor_plan(
        ax1,
        1,
        floors,
        surfaces,
        windows,
        candidate_bounds,
        candidates=candidates,
        title="Floor 1 zones and candidate tree sites",
        show_legend=False,
        zone_label_fontsize=10.4,
        candidate_label_fontsize=11.0,
        top_pad_extra=3.8,
        axis_anchor="S",
        title_inside=True,
    )
    panel_label(ax1, "c", x=-0.06, y=1.03)

    ax2 = fig.add_subplot(gs[2, 0])
    draw_floor_plan(
        ax2,
        2,
        floors,
        surfaces,
        windows,
        floor2_bounds,
        title="Floor 2 thermal zones",
        zone_label_fontsize=9.6,
        label_offsets={
            "F2-Z02": (0.0, -1.45),
            "F2-Z04": (-0.35, 0.45),
            "F2-Z06": (-0.20, -0.35),
            "F2-Z07": (0.15, -0.35),
            "F2-Z09": (0.30, 0.35),
            "F2-Z13": (0.0, 0.55),
            "F2-Z16": (-0.85, -1.15),
            "F2-Z17": (1.65, 1.20),
            "F2-Z18": (-1.65, -1.20),
        },
        title_pad=11.0,
        axis_anchor="S",
    )
    panel_label(ax2, "d", x=-0.06, y=1.03)

    ax3 = fig.add_subplot(gs[2, 1])
    draw_floor_plan(
        ax3,
        3,
        floors,
        surfaces,
        windows,
        floor3_bounds,
        title="Floor 3 thermal zones",
        zone_label_fontsize=9.8,
        label_offsets={
            "F3-Z01": (0.0, -0.90),
            "F3-Z02": (-0.25, 0.65),
            "F3-Z06": (0.25, -0.35),
            "F3-Z07": (-0.25, -0.35),
        },
        title_pad=11.0,
        axis_anchor="S",
    )
    panel_label(ax3, "e", x=-0.06, y=1.03)

    handles = [
        Line2D([0], [0], color=COLORS["window"], lw=2.2, label="Windows"),
        Line2D([0], [0], marker="o", color="none", markerfacecolor="#C8CDD2", markersize=8.8, label="Candidate site"),
        Line2D([0], [0], marker="o", color="none", markerfacecolor=COLORS["south"], markersize=8.8, label="South"),
        Line2D([0], [0], marker="s", color="none", markerfacecolor=COLORS["east"], markersize=8.8, label="East/North"),
        Line2D([0], [0], marker="^", color="none", markerfacecolor=COLORS["west"], markersize=8.8, label="West"),
        Line2D([0], [0], marker="o", color="none", markerfacecolor=COLORS["corner"], markersize=8.8, label="Corner"),
    ]
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 0.017), ncol=6, frameon=False, fontsize=14.2)
    fig.subplots_adjust(left=0.035, right=0.985, top=0.955, bottom=0.072)
    save_pub(fig, GEOMETRY_STEM)
    plt.close(fig)


def selected_ids(row: pd.Series) -> list[str]:
    cols = [col for col in row.index if col.startswith("z_GB")]
    ids = [col.replace("z_", "") for col in cols if int(float(row[col])) == 1]
    return sorted(ids, key=lambda s: int(s.replace("GB", "")))


def representative_order(label: str) -> int:
    order = {
        "Total optimum": 0,
        "Peak optimum": 1,
        "Cost-balanced": 2,
        "Heating-preserving": 3,
        "Best N=4": 4,
        "Best N=12": 5,
    }
    return order.get(label, 99)


def concise_type(label: str) -> str:
    mapping = {
        "Total optimum": "Total optimum",
        "Peak optimum": "Peak optimum",
        "Cost-balanced": "Cost-balanced",
        "Heating-preserving": "Heating-preserving",
        "Best N=4": "Best 4-tree",
        "Best N=12": "Best 12-tree",
    }
    return mapping.get(label, label)


def draw_layout_panel(
    ax: plt.Axes,
    row: pd.Series,
    candidates: pd.DataFrame,
    floors: dict[int, dict[str, list[np.ndarray]]],
    surfaces: list[dict],
    windows: list[dict],
    bounds: tuple[float, float, float, float],
) -> None:
    zone_polys = floors[1]
    patches = []
    facecolors = []
    for idx, zone in enumerate(sorted(zone_polys, key=lambda z: zone_parts(z)[1])):
        for poly in zone_polys[zone]:
            patches.append(MplPolygon(poly, closed=True))
            facecolors.append(ZONE_COLORS[idx % len(ZONE_COLORS)])
    ax.add_collection(
        PatchCollection(
            patches,
            facecolor=facecolors,
            edgecolor="none",
            linewidth=0.0,
            alpha=0.44,
            zorder=1,
        )
    )
    boundary = all_zone_boundary_segments(zone_polys)
    if boundary:
        ax.add_collection(LineCollection(boundary, colors="#5A5A5A", linewidths=0.75, zorder=2))
    wall_lines = exterior_wall_lines(surfaces, floor=1)
    if wall_lines:
        ax.add_collection(LineCollection(wall_lines, colors="#111111", linewidths=0.9, zorder=3))
    win_lines = window_plan_lines(windows, floor=1)
    if win_lines:
        ax.add_collection(LineCollection(win_lines, colors=COLORS["window"], linewidths=1.6, zorder=4, capstyle="round"))

    ax.scatter(candidates["x"], candidates["y"], s=13, color="#C5CBD0", edgecolors="none", alpha=0.48, zorder=5)
    sel = candidates[candidates["position_id"].isin(selected_ids(row))]
    for site in sel.itertuples():
        color = FACADE_COLORS.get(str(site.facade), COLORS["gray"])
        ax.add_patch(Circle((float(site.x), float(site.y)), 3.0, facecolor=color, edgecolor=color, alpha=0.18, lw=0.8, zorder=6))
        ax.scatter([site.x], [site.y], s=32, color=color, edgecolors="white", linewidths=0.55, zorder=7)

    x_min, x_max, y_min, y_max = bounds
    ax.set_xlim(x_min - 8.0, x_max + 8.0)
    ax.set_ylim(y_min - 6.5, y_max + 6.5)
    ax.set_aspect("equal", adjustable="box")
    ax.set_axis_off()
    label = concise_type(str(row["representative_type"]))
    title = (
        f"{label} | {row['layout_id']} | N={int(row['N_tree'])}\n"
        f"Total {float(row['verified_annual_total_hvac_kwh_pct_change']):+.2f}% | "
        f"Peak {float(row['verified_peak_cooling_kw_pct_change']):+.2f}% | "
        f"Heat {float(row['verified_annual_heating_kwh_pct_change']):+.2f}%"
    )
    ax.set_title(title, fontsize=11.2, loc="left", pad=4)
    draw_scale_bar(ax, x_min + 5.0, y_max + 3.5, length=20.0)


def draw_optimized_layouts_figure(
    surfaces: list[dict],
    windows: list[dict],
    candidates: pd.DataFrame,
    reps: pd.DataFrame,
    verification: pd.DataFrame,
) -> None:
    floors = floor_zone_polygons(surfaces)
    bounds = data_bounds(surfaces, candidates)
    z_cols = [col for col in reps.columns if col.startswith("z_GB")]
    merged = verification.merge(
        reps[["layout_id"] + z_cols + ["selected_ids"]],
        on="layout_id",
        how="left",
        suffixes=("", "_rep"),
    )
    merged["order"] = merged["representative_type"].map(representative_order)
    merged = merged.sort_values(["order", "layout_id"]).reset_index(drop=True)

    fig, axes = plt.subplots(2, 3, figsize=(13.5, 6.55), constrained_layout=False)
    for ax, (_, row) in zip(axes.flat, merged.iterrows()):
        draw_layout_panel(ax, row, candidates, floors, surfaces, windows, bounds)
    for idx, ax in enumerate(axes.flat):
        panel_label(ax, chr(ord("a") + idx), x=-0.065, y=1.04)

    handles = [
        Line2D([0], [0], marker="o", color="none", markerfacecolor="#C5CBD0", markersize=6, label="Candidate"),
        Line2D([0], [0], marker="o", color="none", markerfacecolor=COLORS["south"], markersize=6, label="South"),
        Line2D([0], [0], marker="s", color="none", markerfacecolor=COLORS["east"], markersize=6, label="East"),
        Line2D([0], [0], marker="^", color="none", markerfacecolor=COLORS["west"], markersize=6, label="West"),
        Line2D([0], [0], marker="s", color="none", markerfacecolor=COLORS["north"], markersize=6, label="North"),
        Line2D([0], [0], marker="o", color="none", markerfacecolor=COLORS["corner"], markersize=6, label="Corner"),
    ]
    fig.legend(handles=handles, loc="lower center", ncol=6, frameon=False, bbox_to_anchor=(0.5, 0.01))
    fig.subplots_adjust(left=0.035, right=0.99, top=0.92, bottom=0.12, wspace=0.10, hspace=0.22)
    save_pub(fig, LAYOUT_STEM)
    plt.close(fig)


def main() -> None:
    apply_style()
    objects = coa.parse_idf(coa.SOURCE_IDF)
    surfaces, windows = coa.read_geometry(objects)
    candidates = pd.read_csv(CANDIDATES_CSV)
    reps = pd.read_csv(REPS_CSV)
    verification = pd.read_csv(VERIFY_CSV)
    draw_geometry_figure(surfaces, windows, candidates)
    draw_optimized_layouts_figure(surfaces, windows, candidates, reps, verification)
    print(f"Wrote {GEOMETRY_STEM.with_suffix('.png')}")
    print(f"Wrote {LAYOUT_STEM.with_suffix('.png')}")


if __name__ == "__main__":
    main()
