"""Create consolidated geometry and typical-scenario manuscript figures.

The geometry plate reuses the previously rendered 3D model, facade elevations,
candidate-position plan, and 3D canopy-model comparison. The typical-scenario
plate expands the earlier typical EnergyPlus result plot into a more
paper-ready summary.
"""

from __future__ import annotations

import math
import importlib.util
import sys
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image, ImageChops
from matplotlib.lines import Line2D
from matplotlib.patches import Ellipse, Patch, Polygon
from mpl_toolkits.mplot3d.art3d import Poly3DCollection


PROJECT_ROOT = Path(__file__).resolve().parents[1]
FIG_DIR = PROJECT_ROOT / "outputs" / "figures"
TABLE_DIR = PROJECT_ROOT / "outputs" / "tables"
DATA_DIR = PROJECT_ROOT / "data"
IDF_PATH = PROJECT_ROOT / "data" / "prototype" / "medium_office_base.idf"
CANDIDATES_CSV = PROJECT_ROOT / "data" / "processed" / "candidate_positions.csv"


COLORS = {
    "black": "#1F1F1F",
    "gray": "#8F8F8F",
    "light_gray": "#E6E8EA",
    "blue": "#4E79A7",
    "teal": "#4FA7A3",
    "green": "#59A14F",
    "gold": "#D8A64E",
    "red": "#E15759",
    "purple": "#7F63B8",
    "orange": "#C47F2E",
}

N_COLORS = {4: "#7EA6D8", 8: "#67B59A", 12: "#E0B35B", 16: "#C95C5C"}


def apply_style() -> None:
    mpl.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "DejaVu Sans", "Liberation Sans"],
            "svg.fonttype": "none",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "font.size": 13.2,
            "axes.spines.right": False,
            "axes.spines.top": False,
            "axes.linewidth": 0.85,
            "axes.labelsize": 13.2,
            "axes.titlesize": 12.8,
            "xtick.labelsize": 11.0,
            "ytick.labelsize": 11.0,
            "legend.frameon": False,
            "legend.fontsize": 11.0,
            "figure.facecolor": "white",
            "savefig.facecolor": "white",
        }
    )


def crop_white(path: Path, pad: int = 14) -> Image.Image:
    image = Image.open(path).convert("RGB")
    bg = Image.new("RGB", image.size, (255, 255, 255))
    diff = ImageChops.difference(image, bg)
    bbox = diff.getbbox()
    if not bbox:
        return image
    left, upper, right, lower = bbox
    left = max(0, left - pad)
    upper = max(0, upper - pad)
    right = min(image.width, right + pad)
    lower = min(image.height, lower + pad)
    return image.crop((left, upper, right, lower))


def load_module(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot import module from {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


VIZ = load_module(PROJECT_ROOT / "src" / "04_visualize_prototype.py", "prototype_viz_for_geometry_overview")


def panel_label(ax: plt.Axes, label: str, x: float = -0.02, y: float = 1.02) -> None:
    ax.text(
        x,
        y,
        label,
        transform=ax.transAxes,
        ha="left",
        va="bottom",
        fontsize=18,
        fontweight="bold",
        color="black",
    )


def save_figure(fig: plt.Figure, stem: str) -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    path = FIG_DIR / stem
    fig.savefig(path.with_suffix(".png"), dpi=600, bbox_inches="tight", pad_inches=0.04)
    fig.savefig(path.with_suffix(".pdf"), bbox_inches="tight", pad_inches=0.04)
    fig.savefig(path.with_suffix(".svg"), bbox_inches="tight", pad_inches=0.04)
    fig.savefig(path.with_suffix(".tiff"), dpi=600, bbox_inches="tight", pad_inches=0.04)


def offset_data_position(ax: plt.Axes, x: float, y: float, dx_pt: float, dy_pt: float) -> tuple[float, float]:
    fig = ax.figure
    start = ax.transData.transform((x, y))
    offset = np.array([dx_pt, dy_pt]) * fig.dpi / 72.0
    return tuple(ax.transData.inverted().transform(start + offset))


def repel_labels(fig: plt.Figure, ax: plt.Axes, texts: list, max_iter: int = 90) -> None:
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    axis_box = ax.get_window_extent(renderer)
    for _ in range(max_iter):
        bboxes = [text.get_window_extent(renderer).expanded(1.05, 1.18) for text in texts]
        shifts = [np.zeros(2, dtype=float) for _ in texts]
        moved = False
        for i in range(len(texts)):
            for j in range(i + 1, len(texts)):
                b1 = bboxes[i]
                b2 = bboxes[j]
                overlap_x = min(b1.x1, b2.x1) - max(b1.x0, b2.x0)
                overlap_y = min(b1.y1, b2.y1) - max(b1.y0, b2.y0)
                if overlap_x <= 0 or overlap_y <= 0:
                    continue
                c1 = np.array([(b1.x0 + b1.x1) / 2, (b1.y0 + b1.y1) / 2])
                c2 = np.array([(b2.x0 + b2.x1) / 2, (b2.y0 + b2.y1) / 2])
                direction = c1 - c2
                norm = np.linalg.norm(direction)
                if norm < 1e-6:
                    direction = np.array([1.0 if i % 2 == 0 else -1.0, 0.8])
                    norm = np.linalg.norm(direction)
                direction = direction / norm
                magnitude = min(overlap_x, overlap_y) * 0.34 + 1.1
                shifts[i] += direction * magnitude
                shifts[j] -= direction * magnitude
                moved = True
        if not moved:
            break
        for text, shift in zip(texts, shifts):
            if np.allclose(shift, 0):
                continue
            current = ax.transData.transform(text.get_position())
            new = current + shift
            new[0] = np.clip(new[0], axis_box.x0 + 8, axis_box.x1 - 8)
            new[1] = np.clip(new[1], axis_box.y0 + 8, axis_box.y1 - 8)
            text.set_position(ax.transData.inverted().transform(new))
        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()


def draw_image_panel(
    ax: plt.Axes,
    image_path: Path,
    label: str,
    title: str,
    pad: int = 18,
    top_trim: float = 0.0,
    bottom_trim: float = 0.0,
    left_trim: float = 0.0,
    right_trim: float = 0.0,
    image_y_shift: float = 0.0,
    label_x: float = -0.02,
) -> None:
    image = crop_white(image_path, pad=pad)
    if top_trim > 0:
        trim_px = int(image.height * top_trim)
        image = image.crop((0, trim_px, image.width, image.height))
    if bottom_trim > 0:
        trim_px = int(image.height * bottom_trim)
        image = image.crop((0, 0, image.width, image.height - trim_px))
    if left_trim > 0 or right_trim > 0:
        left_px = int(image.width * left_trim)
        right_px = int(image.width * (1.0 - right_trim))
        image = image.crop((left_px, 0, right_px, image.height))
    if image_y_shift:
        shift_px = image.height * image_y_shift
        ax.imshow(
            image,
            extent=(-0.5, image.width - 0.5, image.height - 0.5 - shift_px, -0.5 - shift_px),
        )
        ax.set_xlim(-0.5, image.width - 0.5)
        ax.set_ylim(image.height - 0.5, -0.5)
    else:
        ax.imshow(image)
    ax.set_anchor("NW")
    ax.set_axis_off()
    panel_label(ax, label, x=label_x)
    ax.set_title(title, pad=6, fontsize=14.0)


def draw_dimension_2d(
    ax,
    start,
    end,
    text: str,
    tick_orientation: str,
    fontsize: float = 8.8,
    label_offset: tuple[float, float] = (0.0, 0.0),
    rotation: float = 0.0,
) -> None:
    ax.plot([start[0], end[0]], [start[1], end[1]], color="#222222", lw=0.85)
    tick_size = 0.28
    for point in [start, end]:
        if tick_orientation == "vertical":
            p0 = (point[0], point[1] - tick_size)
            p1 = (point[0], point[1] + tick_size)
        else:
            p0 = (point[0] - tick_size, point[1])
            p1 = (point[0] + tick_size, point[1])
        ax.plot([p0[0], p1[0]], [p0[1], p1[1]], color="#222222", lw=0.85)
    midpoint = ((start[0] + end[0]) / 2, (start[1] + end[1]) / 2)
    ax.text(
        midpoint[0] + label_offset[0],
        midpoint[1] + label_offset[1],
        text,
        ha="center",
        va="center",
        fontsize=fontsize,
        rotation=rotation,
        color="#111111",
        bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.88, "pad": 1.0},
    )


def draw_plan_scale_bar(ax: plt.Axes, length: float = 10.0, x: float | None = None, y: float | None = None) -> None:
    x0, x1 = ax.get_xlim()
    y0, y1 = ax.get_ylim()
    x = x0 + 2.6 if x is None else x
    y = y0 + 1.35 if y is None else y
    tick = 0.48
    ax.plot([x, x + length], [y, y], color="#111111", lw=1.35, solid_capstyle="butt", zorder=20)
    ax.plot([x, x], [y - tick, y + tick], color="#111111", lw=1.35, zorder=20)
    ax.plot([x + length, x + length], [y - tick, y + tick], color="#111111", lw=1.35, zorder=20)
    ax.text(
        x + length / 2,
        y + 0.86,
        f"{length:g} m",
        ha="center",
        va="bottom",
        fontsize=12.2,
        color="#111111",
        bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.72, "pad": 0.45},
        zorder=21,
    )


def draw_facade_panel(fig: plt.Figure, spec, label: str = "b") -> None:
    parent = fig.add_subplot(spec)
    parent.set_axis_off()
    panel_label(parent, label, x=-0.02, y=1.02)
    parent.text(
        0.52,
        1.035,
        "Discrete facade windows",
        transform=parent.transAxes,
        ha="center",
        va="bottom",
        fontsize=14.0,
        color="#111111",
    )

    objects = VIZ.parse_idf(IDF_PATH)
    building_surfaces, fenestration_surfaces = VIZ.parse_surfaces(objects)
    exterior_walls = [
        surface
        for surface in building_surfaces
        if surface.surface_type.lower() == "wall" and surface.outside_boundary.strip().lower() == "outdoors"
    ]
    parents = {surface.name: surface for surface in building_surfaces}
    orientations = ["South", "East", "North", "West"]
    facade_ranges = {}
    for orientation in orientations:
        walls = [surface for surface in exterior_walls if VIZ.surface_orientation_from_name(surface.name) == orientation]
        us = [u for wall in walls for u in VIZ.projection_u(wall, orientation)]
        zs = [v[2] for wall in walls for v in wall.vertices]
        facade_ranges[orientation] = (min(us), max(us), min(zs), max(zs))
    common_width = max(values[1] - values[0] for values in facade_ranges.values())
    common_height = max(values[3] - values[2] for values in facade_ranges.values())

    sub = spec.subgridspec(4, 1, height_ratios=[0.13, 1.0, 1.0, 1.0], hspace=0.28)
    middle = sub[2, 0].subgridspec(1, 2, wspace=0.14)
    panel_specs = [
        ("South facade", "South", sub[1, 0]),
        ("East facade", "East", middle[0, 0]),
        ("West facade", "West", middle[0, 1]),
        ("North facade", "North", sub[3, 0]),
    ]
    for panel_title, orientation, axis_spec in panel_specs:
        ax = fig.add_subplot(axis_spec)
        walls = [surface for surface in exterior_walls if VIZ.surface_orientation_from_name(surface.name) == orientation]
        for wall in walls:
            us = VIZ.projection_u(wall, orientation)
            zs = [v[2] for v in wall.vertices]
            rect = Polygon(
                [(min(us), min(zs)), (max(us), min(zs)), (max(us), max(zs)), (min(us), max(zs))],
                closed=True,
                facecolor="#eef2f4",
                edgecolor="#333333",
                linewidth=0.72,
            )
            ax.add_patch(rect)
        for window in fenestration_surfaces:
            if window.surface_type.lower() != "window":
                continue
            parent_surface = parents.get(window.parent)
            if parent_surface is None or VIZ.surface_orientation_from_name(parent_surface.name) != orientation:
                continue
            us = VIZ.projection_u(window, orientation)
            zs = [v[2] for v in window.vertices]
            rect = Polygon(
                [(min(us), min(zs)), (max(us), min(zs)), (max(us), max(zs)), (min(us), max(zs))],
                closed=True,
                facecolor="#6BB7DF",
                edgecolor="#0B6FA4",
                linewidth=0.58,
            )
            ax.add_patch(rect)
        u_min, u_max, z_min, z_max = facade_ranges[orientation]
        width = u_max - u_min
        height = z_max - z_min
        draw_dimension_2d(
            ax,
            (u_min, -0.74),
            (u_max, -0.74),
            f"{width:.1f} m",
            "vertical",
            fontsize=11.2,
            label_offset=(0.0, 0.25),
        )
        draw_dimension_2d(
            ax,
            (u_max + 1.58, z_min),
            (u_max + 1.58, z_max),
            f"{height:.1f} m",
            "horizontal",
            fontsize=11.2,
            label_offset=(1.08, 0.0),
        )
        ax.set_xlim(u_min - 1.05, u_max + 6.2)
        ax.set_ylim(-1.62, z_min + common_height + 1.0)
        ax.set_aspect("equal", adjustable="box")
        ax.set_title(panel_title, fontsize=10.6, pad=1)
        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_visible(False)


def draw_floorplan_candidate_panel(ax: plt.Axes, label: str = "c") -> None:
    objects = VIZ.parse_idf(IDF_PATH)
    building_surfaces, fenestration_surfaces = VIZ.parse_surfaces(objects)
    floors = VIZ.footprint_polygons(building_surfaces)
    exterior = VIZ.exterior_surfaces(building_surfaces)
    exterior_walls = [surface for surface in exterior if surface.surface_type.lower() == "wall"]
    surface_by_name = {surface.name: surface for surface in building_surfaces}
    colors = VIZ.zone_colors()

    for surface in floors:
        xy = [(x, y) for x, y, _ in surface.vertices]
        category = VIZ.zone_category(surface.zone)
        ax.add_patch(
            Polygon(
                xy,
                closed=True,
                facecolor=colors.get(category, "#dddddd"),
                edgecolor="#4A4A4A",
                linewidth=1.05,
                alpha=0.46,
                zorder=1,
            )
        )
        cx = sum(x for x, _ in xy) / len(xy)
        cy = sum(y for _, y in xy) / len(xy)
        label_rotation = 0
        if category in {"West perimeter", "East perimeter"}:
            label_rotation = 90
        elif category == "South perimeter":
            cy += 0.7
        elif category == "North perimeter":
            cy -= 0.7
        ax.text(
            cx,
            cy,
            VIZ.zone_paper_label(surface.zone),
            ha="center",
            va="center",
            fontsize=12.6,
            rotation=label_rotation,
            color="#111111",
            bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.78, "pad": 1.2},
            zorder=4,
        )

    for wall in exterior_walls:
        xy = [(x, y) for x, y, _ in wall.vertices]
        ax.plot(
            [p[0] for p in xy + [xy[0]]],
            [p[1] for p in xy + [xy[0]]],
            color="#111111",
            linewidth=1.25,
            zorder=3,
        )

    for window in fenestration_surfaces:
        if window.surface_type.lower() != "window":
            continue
        parent_surface = surface_by_name.get(window.parent)
        if parent_surface is None:
            continue
        orientation = VIZ.surface_orientation_from_name(parent_surface.name)
        if orientation is None:
            continue
        xs = [v[0] for v in window.vertices]
        ys = [v[1] for v in window.vertices]
        parent_xs = [v[0] for v in parent_surface.vertices]
        parent_ys = [v[1] for v in parent_surface.vertices]
        if orientation == "South":
            y = min(parent_ys) - 0.02
            ax.plot([min(xs), max(xs)], [y, y], color="#0077AA", lw=2.6, solid_capstyle="round", zorder=5)
        elif orientation == "North":
            y = max(parent_ys) + 0.02
            ax.plot([min(xs), max(xs)], [y, y], color="#0077AA", lw=2.6, solid_capstyle="round", zorder=5)
        elif orientation == "East":
            x = max(parent_xs) + 0.02
            ax.plot([x, x], [min(ys), max(ys)], color="#0077AA", lw=2.6, solid_capstyle="round", zorder=5)
        elif orientation == "West":
            x = min(parent_xs) - 0.02
            ax.plot([x, x], [min(ys), max(ys)], color="#0077AA", lw=2.6, solid_capstyle="round", zorder=5)

    candidates = pd.read_csv(CANDIDATES_CSV)
    style_by_facade = {
        "South": ("#1f77b4", "o", "South candidates"),
        "East": ("#2ca02c", "s", "East candidates"),
        "West": ("#d62728", "^", "West candidates"),
        "North": ("#8064A2", "D", "North candidates"),
        "Corner": ("#C47F2E", "P", "Corner candidates"),
    }
    for facade, (color, marker, legend_label) in style_by_facade.items():
        group = candidates[candidates["facade"] == facade]
        ax.scatter(
            group["x"],
            group["y"],
            s=44,
            color=color,
            marker=marker,
            edgecolor="white",
            linewidth=0.6,
            label=legend_label,
            zorder=7,
        )
        for _, row in group.iterrows():
            x = float(row["x"])
            y = float(row["y"])
            layer = str(row.get("distance_layer", ""))
            if facade == "South":
                if layer == "Far":
                    dx, dy, ha, va = 0, -8, "center", "top"
                else:
                    dx, dy, ha, va = 0, 8, "center", "bottom"
            elif facade == "North":
                if layer == "Far":
                    dx, dy, ha, va = 0, 8, "center", "bottom"
                else:
                    dx, dy, ha, va = 0, -8, "center", "top"
            elif facade == "East":
                dx, dy, ha, va = 7, 0, "left", "center"
            elif facade == "West":
                dx, dy, ha, va = -7, 0, "right", "center"
            else:
                dx = -7 if x < 0 else 7
                dy = -7 if y < 0 else 7
                ha = "right" if x < 0 else "left"
                va = "top" if y < 0 else "bottom"
            ax.annotate(
                str(row["position_id"]),
                (x, y),
                xytext=(dx, dy),
                textcoords="offset points",
                ha=ha,
                va=va,
                fontsize=10.2,
                color="#222222",
                clip_on=False,
                bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.76, "pad": 0.55},
                zorder=8,
            )

    x_min, x_max, y_min, y_max, _, _ = VIZ.bounds(exterior)
    ax.set_xlim(x_min - 17.0, x_max + 17.0)
    ax.set_ylim(y_min - 16.0, y_max + 17.0)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel("")
    ax.set_ylabel("")
    ax.set_xticks([])
    ax.set_yticks([])
    ax.grid(False)
    for spine in ax.spines.values():
        spine.set_visible(False)
    draw_plan_scale_bar(ax, length=10.0, x=7.0, y=6.2)
    ax.set_title("Ground-floor zones and tree candidates", fontsize=14.0, pad=5)
    panel_label(ax, label, x=-0.055, y=1.02)
    ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.83, -0.105),
        ncol=5,
        frameon=False,
        fontsize=12.0,
        handletextpad=0.5,
        columnspacing=1.7,
    )


TREE_HEIGHT_M = 9.0
CROWN_BOTTOM_M = 2.5
CROWN_DIAMETER_M = 6.0


def ellipse_plane_face(orientation: str, segments: int = 96) -> list[tuple[float, float, float]]:
    r = CROWN_DIAMETER_M / 2.0
    rz = (TREE_HEIGHT_M - CROWN_BOTTOM_M) / 2.0
    cz = (TREE_HEIGHT_M + CROWN_BOTTOM_M) / 2.0
    vertices = []
    for i in range(segments):
        angle = 2.0 * math.pi * i / segments
        h = r * math.cos(angle)
        z = cz + rz * math.sin(angle)
        if orientation == "east_west":
            vertices.append((h, 0.0, z))
        else:
            vertices.append((0.0, h, z))
    return vertices


def faceted_tree_faces(mode: str) -> list[list[tuple[float, float, float]]]:
    r = CROWN_DIAMETER_M / 2.0
    rz = (TREE_HEIGHT_M - CROWN_BOTTOM_M) / 2.0
    cz = (TREE_HEIGHT_M + CROWN_BOTTOM_M) / 2.0
    if mode == "face18":
        segments = 6
        polar_angles = [0.0, math.pi / 3.0, 2.0 * math.pi / 3.0, math.pi]
    elif mode == "face48":
        segments = 12
        polar_angles = [0.0, math.pi / 4.0, math.pi / 2.0, 3.0 * math.pi / 4.0, math.pi]
    else:
        raise ValueError(mode)
    max_sin = max(math.sin(a) for a in polar_angles)
    rings = []
    for polar in polar_angles:
        ring_r = r * math.sin(polar) / max_sin
        z = cz + rz * math.cos(polar)
        ring = []
        for i in range(segments):
            az = 2.0 * math.pi * i / segments
            ring.append((ring_r * math.cos(az), ring_r * math.sin(az), z))
        rings.append(ring)
    faces = []
    for ring_index in range(len(rings) - 1):
        upper = rings[ring_index]
        lower = rings[ring_index + 1]
        for i in range(segments):
            j = (i + 1) % segments
            if ring_index == 0:
                faces.append([upper[i], lower[i], lower[j]])
            elif ring_index == len(rings) - 2:
                faces.append([upper[i], upper[j], lower[j]])
            else:
                faces.append([upper[i], upper[j], lower[j], lower[i]])
    return faces


def single_tree_faces(mode: str) -> list[list[tuple[float, float, float]]]:
    if mode == "single":
        return [ellipse_plane_face("east_west")]
    if mode == "cross2":
        return [ellipse_plane_face("east_west"), ellipse_plane_face("north_south")]
    return faceted_tree_faces(mode)


def format_tree_axis(ax) -> None:
    ax.view_init(elev=18, azim=-43)
    ax.set_xlim(-3.8, 3.8)
    ax.set_ylim(-3.8, 3.8)
    ax.set_zlim(0.0, 9.8)
    ax.set_box_aspect((1.0, 1.0, 1.25))
    ax.set_axis_off()


def draw_single_tree_model(ax, mode: str) -> None:
    faces = single_tree_faces(mode)
    collection = Poly3DCollection(
        faces,
        facecolors="#66AD72",
        edgecolors="#1F6E3D",
        linewidths=0.72 if mode in {"single", "cross2"} else 0.45,
        alpha=0.62,
        zsort="average",
    )
    ax.add_collection3d(collection)
    if mode == "cross2":
        ax.plot(
            [0, 0],
            [0, 0],
            [CROWN_BOTTOM_M, TREE_HEIGHT_M],
            color="#14532D",
            lw=1.25,
            alpha=0.95,
            zorder=6,
        )
    ax.plot([0, 0], [0, 0], [0, CROWN_BOTTOM_M], color="#7C4A2D", lw=2.0, zorder=5)
    theta = np.linspace(0, 2 * np.pi, 120)
    ax.plot(3.0 * np.cos(theta), 3.0 * np.sin(theta), np.zeros_like(theta), color="#D4D9DD", lw=0.8, alpha=0.8)
    format_tree_axis(ax)


def draw_tree_model_panel(fig: plt.Figure, spec, label: str = "d") -> None:
    parent = fig.add_subplot(spec)
    parent.set_axis_off()
    panel_label(parent, label, x=-0.045, y=1.015)
    parent.set_title("Tree-canopy models", fontsize=13.4, pad=4)
    sub = spec.subgridspec(3, 2, height_ratios=[0.18, 1.0, 1.0], wspace=0.04, hspace=0.06)
    modes = ["single", "cross2", "face18", "face48"]
    titles = [
        "Single ellipse\n1 surface",
        "Crossed ellipses\n2 surfaces",
        "18-face ellipsoid\n18 surfaces",
        "48-face ellipsoid\n48 surfaces",
    ]
    for i, (mode, title) in enumerate(zip(modes, titles)):
        ax = fig.add_subplot(sub[i // 2 + 1, i % 2], projection="3d", computed_zorder=False)
        draw_single_tree_model(ax, mode)
        ax.text2D(
            0.5,
            1.00,
            title,
            transform=ax.transAxes,
            ha="center",
            va="bottom",
            fontsize=10.2,
            fontweight="normal",
            linespacing=0.95,
            clip_on=False,
        )


def draw_tree_dimension_panel(ax: plt.Axes, label: str = "e") -> None:
    ax.set_axis_off()
    panel_label(ax, label, x=-0.01, y=1.02)
    ax.set_title("Single-tree geometric module", fontsize=15.2, pad=5)
    ax = ax.inset_axes([0.31, 0.0, 0.38, 0.86])
    ax.set_axis_off()
    ax.set_xlim(-4.8, 5.8)
    ax.set_ylim(-0.3, 9.8)
    ax.set_aspect("equal", adjustable="box")
    crown_center = (0.0, (TREE_HEIGHT_M + CROWN_BOTTOM_M) / 2.0)
    crown = Ellipse(
        crown_center,
        width=CROWN_DIAMETER_M,
        height=TREE_HEIGHT_M - CROWN_BOTTOM_M,
        facecolor="#8FC99A",
        edgecolor="#2D7A43",
        linewidth=1.4,
        alpha=0.58,
    )
    ax.add_patch(crown)
    ax.plot([0, 0], [0, CROWN_BOTTOM_M], color="#7C4A2D", lw=3.0, solid_capstyle="round")
    ax.plot([-3.6, 3.6], [0, 0], color="#5B6470", lw=1.0)
    ax.annotate("", xy=(4.15, TREE_HEIGHT_M), xytext=(4.15, 0), arrowprops={"arrowstyle": "<->", "lw": 1.2, "color": "#1F2937"})
    ax.text(4.34, TREE_HEIGHT_M / 2, "Tree height\n9.0 m", va="center", fontsize=10.4)
    ax.annotate("", xy=(-3.95, CROWN_BOTTOM_M), xytext=(-3.95, 0), arrowprops={"arrowstyle": "<->", "lw": 1.2, "color": "#1F2937"})
    ax.text(-4.52, CROWN_BOTTOM_M / 2, "Crown\nbottom\n2.5 m", va="center", ha="right", fontsize=10.0)
    ax.annotate("", xy=(3.0, crown_center[1]), xytext=(-3.0, crown_center[1]), arrowprops={"arrowstyle": "<->", "lw": 1.2, "color": "#1F2937"})
    ax.text(0, crown_center[1] + 0.55, "Crown diameter 6.0 m", ha="center", fontsize=10.4)
    ax.text(0, -0.12, "Ground", ha="center", va="top", fontsize=9.8, color="#4B5563")


def make_geometry_overview() -> None:
    fig = plt.figure(figsize=(252 / 25.4, 250 / 25.4), dpi=300)
    outer = fig.add_gridspec(
        2,
        1,
        left=0.015,
        right=0.985,
        top=0.955,
        bottom=0.055,
        hspace=0.085,
        height_ratios=[0.94, 1.16],
    )
    top = outer[0].subgridspec(1, 2, wspace=0.035, width_ratios=[1.25, 0.75])
    bottom = outer[1].subgridspec(1, 2, wspace=0.060, width_ratios=[1.14, 0.86])
    ax_a = fig.add_subplot(top[0, 0])
    ax_b_placeholder = fig.add_subplot(top[0, 1])
    ax_c = fig.add_subplot(bottom[0, 0])
    ax_d_placeholder = fig.add_subplot(bottom[0, 1])

    draw_image_panel(
        ax_a,
        FIG_DIR / "prototype_3d.png",
        "a",
        "3D building and thermal zones",
        6,
        top_trim=0.14,
        left_trim=0.035,
        right_trim=0.01,
        image_y_shift=0.10,
    )
    ax_b_placeholder.remove()
    draw_tree_model_panel(fig, top[0, 1], "b")
    draw_floorplan_candidate_panel(ax_c, "c")
    ax_d_placeholder.remove()
    draw_facade_panel(fig, bottom[0, 1], "d")
    save_figure(fig, "nature_manuscript_geometry_overview")
    plt.close(fig)


def zone_label(zone: str) -> str:
    zone = zone.upper()
    level = "BOT" if "_BOT_" in zone else "MID" if "_MID_" in zone else "TOP" if "_TOP_" in zone else "CORE"
    facade = ""
    if "ZN_1" in zone:
        facade = "S"
    elif "ZN_2" in zone:
        facade = "E"
    elif "ZN_3" in zone:
        facade = "N"
    elif "ZN_4" in zone:
        facade = "W"
    return f"{level} {facade}".strip()


def make_typical_energy_results() -> None:
    results = pd.read_csv(TABLE_DIR / "eplus_results_typical.csv")
    layouts = pd.read_csv(DATA_DIR / "processed" / "layout_samples.csv")

    typical = results[results["layout_id"] != "L0000"].merge(
        layouts[["layout_id", "orientation_pattern", "distance_pattern", "n_corner"]],
        on="layout_id",
        how="left",
    )
    typical = typical.sort_values("layout_id").reset_index(drop=True)
    typical["cooling_reduction"] = -typical["annual_cooling_kwh_pct_change"]
    typical["total_reduction"] = -typical["annual_total_hvac_kwh_pct_change"]
    typical["peak_reduction"] = -typical["peak_cooling_kw_pct_change"]
    typical["heating_penalty"] = typical["annual_heating_kwh_pct_change"]

    fig = plt.figure(figsize=(255 / 25.4, 226 / 25.4), dpi=300)
    grid = fig.add_gridspec(
        2,
        3,
        left=0.075,
        right=0.985,
        top=0.94,
        bottom=0.165,
        wspace=0.30,
        hspace=0.46,
        width_ratios=[1.0, 1.28, 1.0],
    )
    ax_a = fig.add_subplot(grid[0, :])
    ax_b = fig.add_subplot(grid[1, 0])
    ax_c = fig.add_subplot(grid[1, 1])
    ax_d = fig.add_subplot(grid[1, 2])

    # Panel a: retain every typical layout and label each point. Small deterministic
    # offsets keep labels legible without hiding the data cloud.
    panel_label(ax_a, "a")
    ax_a.set_title("All typical layouts: cooling benefit and heating penalty")
    for n in [4, 8, 12]:
        d = typical[typical["N_tree"] == n]
        ax_a.scatter(
            d["cooling_reduction"],
            d["heating_penalty"],
            s=50,
            color=N_COLORS[n],
            alpha=0.82,
            edgecolor="white",
            linewidth=0.45,
            label=f"Tree number = {n}",
        )
    label_offsets = [(5, 5), (7, -9), (-18, 6), (-19, -8), (8, 7), (-14, 11)]
    texts = []
    label_points = []
    for idx, row in typical.iterrows():
        dx, dy = label_offsets[idx % len(label_offsets)]
        tx, ty = offset_data_position(ax_a, row["cooling_reduction"], row["heating_penalty"], dx, dy)
        texts.append(
            ax_a.text(
                tx,
                ty,
                row["layout_id"],
                fontsize=6.7,
                color="#202020",
                zorder=4,
            )
        )
        label_points.append((row["cooling_reduction"], row["heating_penalty"]))
    repel_labels(fig, ax_a, texts)
    for text, (x, y) in zip(texts, label_points):
        tx, ty = text.get_position()
        ax_a.plot([x, tx], [y, ty], color="#A8A8A8", lw=0.22, alpha=0.8, zorder=1)
        text.set_zorder(4)
    ax_a.set_xlabel("Annual cooling reduction (%)")
    ax_a.set_ylabel("Heating-energy increase (%)")
    ax_a.set_xlim(1.25, 4.95)
    ax_a.set_ylim(3.1, 20.8)
    ax_a.grid(color=COLORS["light_gray"], lw=0.55)
    ax_a.legend(loc="upper left", ncol=3, handletextpad=0.25, columnspacing=0.9)

    def box_strip(
        ax: plt.Axes,
        df: pd.DataFrame,
        category: str,
        value: str,
        order: list,
        title: str,
        ylabel: str,
        colors: list[str],
        label_size: float = 8.4,
        labels: list[str] | None = None,
    ) -> None:
        values = [df.loc[df[category] == cat, value].dropna().to_numpy() for cat in order]
        positions = np.arange(1, len(order) + 1)
        bp = ax.boxplot(
            values,
            positions=positions,
            widths=0.52,
            patch_artist=True,
            showfliers=False,
            medianprops={"color": "#1f1f1f", "linewidth": 1.0},
            whiskerprops={"color": "#555555", "linewidth": 0.8},
            capprops={"color": "#555555", "linewidth": 0.8},
            boxprops={"edgecolor": "#444444", "linewidth": 0.8},
        )
        for patch, color in zip(bp["boxes"], colors):
            patch.set_facecolor(color)
            patch.set_alpha(0.38)
        for pos, cat, color in zip(positions, order, colors):
            vals = df.loc[df[category] == cat, value].dropna().to_numpy()
            if len(vals) == 0:
                continue
            jitter = np.linspace(-0.15, 0.15, len(vals)) if len(vals) > 1 else np.array([0.0])
            ax.scatter(
                np.full(len(vals), pos) + jitter,
                vals,
                s=21,
                color=color,
                edgecolor="white",
                linewidth=0.45,
                alpha=0.88,
                zorder=3,
            )
        ax.set_xticks(positions)
        if labels is None:
            labels = [str(cat).replace("_", "\n") for cat in order]
        ax.set_xticklabels(labels, fontsize=label_size)
        ax.set_title(title)
        ax.set_ylabel(ylabel)
        ax.grid(axis="y", color=COLORS["light_gray"], lw=0.55)

    panel_label(ax_b, "b", x=-0.16, y=1.06)
    n_order = [4, 8, 12, 16]
    n_order = [n for n in n_order if n in set(typical["N_tree"])]
    box_strip(
        ax_b,
        typical,
        "N_tree",
        "total_reduction",
        n_order,
        "Total HVAC by tree number",
        "Total-HVAC reduction (%)",
        [N_COLORS[n] for n in n_order],
        label_size=11.0,
    )

    panel_label(ax_c, "c", x=-0.16, y=1.06)
    orient_order = [
        "south_dominant",
        "west_dominant",
        "east_dominant",
        "north_dominant",
        "south_west",
        "east_west",
        "balanced",
        "south_limited",
    ]
    orient_order = [cat for cat in orient_order if cat in set(typical["orientation_pattern"])]
    orient_colors = ["#D8A64E", "#C95C5C", "#59A14F", "#7F63B8", "#9C8B5C", "#4FA7A3", "#7EA6D8", "#8F8F8F"][
        : len(orient_order)
    ]
    box_strip(
        ax_c,
        typical,
        "orientation_pattern",
        "total_reduction",
        orient_order,
        "Total HVAC by orientation",
        "Total-HVAC reduction (%)",
        orient_colors,
        label_size=10.4,
        labels=["S\n dom.", "W\n dom.", "E\n dom.", "N\n dom.", "S-W", "E-W", "bal.", "S\n lim."][: len(orient_order)],
    )
    ax_c.text(
        0.5,
        -0.24,
        "S=south; W=west; E=east; N=north; dom.=dominant; bal.=balanced; lim.=limited",
        transform=ax_c.transAxes,
        ha="center",
        va="top",
        fontsize=8.6,
        color="#333333",
    )

    panel_label(ax_d, "d", x=-0.16, y=1.06)
    dist_order = ["near", "mixed", "far"]
    dist_order = [cat for cat in dist_order if cat in set(typical["distance_pattern"])]
    dist_colors = ["#67B59A", "#7EA6D8", "#8F8F8F"][: len(dist_order)]
    box_strip(
        ax_d,
        typical,
        "distance_pattern",
        "total_reduction",
        dist_order,
        "Total HVAC by distance",
        "Total-HVAC reduction (%)",
        dist_colors,
        label_size=11.0,
    )

    save_figure(fig, "nature_typical_energy_results")
    plt.close(fig)

    source = typical[
        [
            "layout_id",
            "layout_name",
            "N_tree",
            "orientation_pattern",
            "distance_pattern",
            "annual_cooling_kwh_pct_change",
            "annual_heating_kwh_pct_change",
            "annual_total_hvac_kwh_pct_change",
            "peak_cooling_kw_pct_change",
        ]
    ].copy()
    source.to_csv(TABLE_DIR / "manuscript_typical_energy_results_source.csv", index=False, encoding="utf-8-sig")


def main() -> None:
    apply_style()
    make_geometry_overview()
    make_typical_energy_results()
    print("Wrote geometry and typical result figures to", FIG_DIR)


if __name__ == "__main__":
    main()
