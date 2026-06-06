"""Visualize the localized Medium Office prototype geometry.

This script parses the IDF geometry directly, so it does not require an
EnergyPlus run. It creates:

- outputs/figures/prototype_3d.png
- outputs/figures/prototype_floorplan.png
- outputs/figures/prototype_floorplan_with_tree_candidates.png
- outputs/figures/prototype_facade_elevations.png
- outputs/figures/prototype_thermal_zone_floorplans.png
- outputs/figures/prototype_thermal_zones_3d.png
- outputs/tables/prototype_geometry_summary.csv
"""

from __future__ import annotations

import csv
import math
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.patches import Polygon as PolygonPatch
from mpl_toolkits.mplot3d.art3d import Poly3DCollection


PROJECT_ROOT = Path(__file__).resolve().parents[1]
IDF_PATH = PROJECT_ROOT / "data" / "prototype" / "medium_office_base.idf"
CANDIDATES_CSV = PROJECT_ROOT / "data" / "processed" / "candidate_positions.csv"
FIG_DIR = PROJECT_ROOT / "outputs" / "figures"
TABLE_DIR = PROJECT_ROOT / "outputs" / "tables"


@dataclass
class IdfObject:
    obj_type: str
    fields: list[str]

    @property
    def name(self) -> str:
        return str(self.fields[0]).strip() if self.fields else ""


@dataclass
class Surface:
    name: str
    surface_type: str
    construction: str
    zone: str
    outside_boundary: str
    vertices: list[tuple[float, float, float]]
    parent: str = ""

    @property
    def area(self) -> float:
        return polygon_area(self.vertices)

    @property
    def z_mean(self) -> float:
        return sum(v[2] for v in self.vertices) / len(self.vertices)


def strip_comments(text: str) -> str:
    return "\n".join(line.split("!", 1)[0] for line in text.splitlines())


def parse_idf(path: Path) -> list[IdfObject]:
    text = strip_comments(path.read_text(encoding="utf-8", errors="ignore"))
    statements = []
    current = []
    for char in text:
        current.append(char)
        if char == ";":
            statements.append("".join(current))
            current = []

    objects = []
    for statement in statements:
        parts = [part.strip() for part in statement.replace(";", "").split(",")]
        if parts and parts[0]:
            objects.append(IdfObject(parts[0], parts[1:]))
    return objects


def object_type(obj: IdfObject) -> str:
    return obj.obj_type.strip().lower()


def vertices_from_fields(fields: list[str], count_index: int, coord_start: int) -> list[tuple[float, float, float]]:
    try:
        n_vertices = int(float(fields[count_index]))
    except (IndexError, ValueError):
        return []

    vertices = []
    for i in range(n_vertices):
        j = coord_start + i * 3
        try:
            vertices.append((float(fields[j]), float(fields[j + 1]), float(fields[j + 2])))
        except (IndexError, ValueError):
            return []
    return vertices


def polygon_area(vertices: list[tuple[float, float, float]]) -> float:
    if len(vertices) < 3:
        return 0.0
    cross = [0.0, 0.0, 0.0]
    for i, v1 in enumerate(vertices):
        v2 = vertices[(i + 1) % len(vertices)]
        cross[0] += v1[1] * v2[2] - v1[2] * v2[1]
        cross[1] += v1[2] * v2[0] - v1[0] * v2[2]
        cross[2] += v1[0] * v2[1] - v1[1] * v2[0]
    return 0.5 * math.sqrt(sum(c * c for c in cross))


def parse_surfaces(objects: list[IdfObject]) -> tuple[list[Surface], list[Surface]]:
    building_surfaces: list[Surface] = []
    fenestration_surfaces: list[Surface] = []

    for obj in objects:
        typ = object_type(obj)
        if typ == "buildingsurface:detailed":
            vertices = vertices_from_fields(obj.fields, count_index=10, coord_start=11)
            building_surfaces.append(
                Surface(
                    name=obj.fields[0],
                    surface_type=obj.fields[1],
                    construction=obj.fields[2],
                    zone=obj.fields[3],
                    outside_boundary=obj.fields[5],
                    vertices=vertices,
                )
            )
        elif typ == "fenestrationsurface:detailed":
            vertices = vertices_from_fields(obj.fields, count_index=8, coord_start=9)
            fenestration_surfaces.append(
                Surface(
                    name=obj.fields[0],
                    surface_type=obj.fields[1],
                    construction=obj.fields[2],
                    zone="",
                    outside_boundary="",
                    parent=obj.fields[3],
                    vertices=vertices,
                )
            )
    return building_surfaces, fenestration_surfaces


def bounds(surfaces: list[Surface]) -> tuple[float, float, float, float, float, float]:
    xs, ys, zs = [], [], []
    for surface in surfaces:
        for x, y, z in surface.vertices:
            xs.append(x)
            ys.append(y)
            zs.append(z)
    return min(xs), max(xs), min(ys), max(ys), min(zs), max(zs)


def set_axes_equal(ax, surfaces: list[Surface]) -> None:
    x_min, x_max, y_min, y_max, z_min, z_max = bounds(surfaces)
    max_range = max(x_max - x_min, y_max - y_min, z_max - z_min)
    x_mid = (x_max + x_min) / 2
    y_mid = (y_max + y_min) / 2
    z_mid = (z_max + z_min) / 2
    ax.set_xlim(x_mid - max_range / 2, x_mid + max_range / 2)
    ax.set_ylim(y_mid - max_range / 2, y_mid + max_range / 2)
    ax.set_zlim(max(0, z_mid - max_range / 2), z_mid + max_range / 2)


def exterior_surfaces(building_surfaces: list[Surface]) -> list[Surface]:
    return [
        s for s in building_surfaces
        if s.outside_boundary.strip().lower() == "outdoors"
    ]


def offset_window_for_view(
    window: Surface,
    parent: Surface | None,
    offset: float = 0.20,
) -> list[tuple[float, float, float]]:
    """Move coplanar windows slightly outward so opaque walls do not hide them."""

    orientation = surface_orientation_from_name(parent.name) if parent else None
    shifted = []
    for x, y, z in window.vertices:
        if orientation == "South":
            shifted.append((x, y - offset, z))
        elif orientation == "North":
            shifted.append((x, y + offset, z))
        elif orientation == "East":
            shifted.append((x + offset, y, z))
        elif orientation == "West":
            shifted.append((x - offset, y, z))
        else:
            shifted.append((x, y, z))
    return shifted


def draw_3d_segment_label(
    ax,
    start: tuple[float, float, float],
    end: tuple[float, float, float],
    label: str,
    tick_axis: str,
    tick_size: float = 0.55,
    label_offset: tuple[float, float, float] = (0.0, 0.0, 0.0),
    fontsize: float = 13.8,
) -> None:
    """Draw a dimension segment with end ticks in a 3D view."""

    ax.plot(
        [start[0], end[0]],
        [start[1], end[1]],
        [start[2], end[2]],
        color="#222222",
        linewidth=1.15,
    )
    for point in [start, end]:
        if tick_axis == "x":
            p0 = (point[0] - tick_size, point[1], point[2])
            p1 = (point[0] + tick_size, point[1], point[2])
        elif tick_axis == "y":
            p0 = (point[0], point[1] - tick_size, point[2])
            p1 = (point[0], point[1] + tick_size, point[2])
        else:
            p0 = (point[0] - tick_size, point[1], point[2])
            p1 = (point[0] + tick_size, point[1], point[2])
        ax.plot([p0[0], p1[0]], [p0[1], p1[1]], [p0[2], p1[2]], color="#222222", linewidth=1.15)

    midpoint = tuple((start[i] + end[i]) / 2 + label_offset[i] for i in range(3))
    ax.text(
        midpoint[0],
        midpoint[1],
        midpoint[2],
        label,
        fontsize=fontsize,
        ha="center",
        va="center",
        color="#111111",
        bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.85, "pad": 1.5},
    )


def plot_3d(building_surfaces: list[Surface], fenestration_surfaces: list[Surface]) -> None:
    exterior = exterior_surfaces(building_surfaces)
    surface_by_name = {surface.name: surface for surface in building_surfaces}
    visible_window_orientations = {"South", "East"}
    fig = plt.figure(figsize=(10, 8), dpi=180)
    ax = fig.add_subplot(111, projection="3d", computed_zorder=False)
    x_min, x_max, y_min, y_max, z_min, z_max = bounds(exterior)

    color_by_type = {
        "Wall": "#dce7ec",
        "Roof": "#c7d0d6",
        "Floor": "#e9ecef",
    }
    for surface_type, color in color_by_type.items():
        polys = [s.vertices for s in exterior if s.surface_type == surface_type and len(s.vertices) >= 3]
        if not polys:
            continue
        collection = Poly3DCollection(
            polys,
            facecolors=color,
            edgecolors="#3d3d3d",
            linewidths=0.35,
            alpha=1.0,
            label=surface_type,
            zsort="min",
        )
        collection.set_zorder(1)
        ax.add_collection3d(collection)

    windows = []
    for surface in fenestration_surfaces:
        if surface.surface_type.lower() != "window":
            continue
        parent = surface_by_name.get(surface.parent)
        if parent is None:
            continue
        if surface_orientation_from_name(parent.name) not in visible_window_orientations:
            continue
        windows.append(offset_window_for_view(surface, parent))
    if windows:
        window_collection = Poly3DCollection(
            windows,
            facecolors="#0284c7",
            edgecolors="#075985",
            linewidths=0.45,
            alpha=1.0,
            label="Windows",
            zsort="min",
        )
        window_collection.set_zorder(8)
        ax.add_collection3d(
            window_collection
        )
        for vertices in windows:
            closed = vertices + [vertices[0]]
            ax.plot(
                [p[0] for p in closed],
                [p[1] for p in closed],
                [p[2] for p in closed],
                color="#075985",
                linewidth=0.65,
                zorder=9,
            )

    top_zone_surfaces = [
        s for s in thermal_zone_floor_surfaces(building_surfaces)
        if floor_label(s.zone) == "Top floor"
    ]
    colors = zone_colors()
    roof_zone_polys = []
    roof_zone_colors = []
    for surface in top_zone_surfaces:
        roof_zone_polys.append([(x, y, z_max + 0.035) for x, y, _ in surface.vertices])
        roof_zone_colors.append(colors[zone_category(surface.zone)])
    if roof_zone_polys:
        ax.add_collection3d(
            Poly3DCollection(
                roof_zone_polys,
                facecolors=roof_zone_colors,
                edgecolors="#333333",
                linewidths=0.55,
                alpha=0.96,
                zorder=6,
            )
        )
        for surface in top_zone_surfaces:
            cx = sum(x for x, _, _ in surface.vertices) / len(surface.vertices)
            cy = sum(y for _, y, _ in surface.vertices) / len(surface.vertices)
            ax.text(
                cx,
                cy,
                z_max + 0.42,
                zone_short_label(surface.zone),
                ha="center",
                va="center",
                fontsize=13.2,
                color="#111111",
                zorder=20,
                bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.94, "pad": 1.8},
            )

    draw_3d_segment_label(
        ax,
        (x_min, y_min - 4.0, z_min),
        (x_max, y_min - 4.0, z_min),
        f"{x_max - x_min:.1f} m",
        tick_axis="y",
        label_offset=(0.0, -1.25, 0.15),
    )
    draw_3d_segment_label(
        ax,
        (x_max + 4.0, y_min, z_min),
        (x_max + 4.0, y_max, z_min),
        f"{y_max - y_min:.1f} m",
        tick_axis="x",
        label_offset=(2.0, 0.0, 0.15),
    )
    draw_3d_segment_label(
        ax,
        (x_max + 4.0, y_max + 3.2, z_min),
        (x_max + 4.0, y_max + 3.2, z_max),
        f"{z_max - z_min:.1f} m",
        tick_axis="x",
        label_offset=(2.1, 0.0, 0.0),
    )

    ax.set_title("Nanjing Medium Office Prototype - 3D Geometry", fontsize=16, pad=18)
    ax.view_init(elev=25, azim=-55)
    ax.set_xlim(x_min - 5.0, x_max + 8.5)
    ax.set_ylim(y_min - 6.0, y_max + 6.0)
    ax.set_zlim(z_min, z_max + 1.6)
    ax.set_box_aspect((x_max - x_min + 13.5, y_max - y_min + 12.0, z_max - z_min + 1.6))
    ax.set_axis_off()
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "prototype_3d.png", bbox_inches="tight")
    plt.close(fig)


def footprint_polygons(building_surfaces: list[Surface], z_max: float = 0.2) -> list[Surface]:
    return [
        s for s in building_surfaces
        if s.surface_type.lower() == "floor" and s.z_mean <= z_max
    ]


def thermal_zone_floor_surfaces(building_surfaces: list[Surface]) -> list[Surface]:
    return [
        s for s in building_surfaces
        if s.surface_type.lower() == "floor" and s.zone
    ]


def zone_z_bounds(building_surfaces: list[Surface]) -> dict[str, tuple[float, float]]:
    grouped: dict[str, list[float]] = defaultdict(list)
    for surface in building_surfaces:
        if surface.zone:
            grouped[surface.zone].extend(v[2] for v in surface.vertices)
    return {zone: (min(zs), max(zs)) for zone, zs in grouped.items()}


def zone_category(zone: str) -> str:
    if zone.startswith("Core"):
        return "Core"
    if zone.endswith("_ZN_1"):
        return "South perimeter"
    if zone.endswith("_ZN_2"):
        return "East perimeter"
    if zone.endswith("_ZN_3"):
        return "North perimeter"
    if zone.endswith("_ZN_4"):
        return "West perimeter"
    return "Other"


def floor_label(zone: str) -> str:
    lowered = zone.lower()
    if "_bot" in lowered or "bottom" in lowered:
        return "Bottom floor"
    if "_mid" in lowered:
        return "Middle floor"
    if "_top" in lowered:
        return "Top floor"
    return "Unknown floor"


def zone_short_label(zone: str) -> str:
    category = zone_category(zone)
    if category == "Core":
        return "Core"
    return category.replace(" perimeter", "")


def zone_paper_label(zone: str) -> str:
    category = zone_category(zone)
    if category == "Core":
        return "Core zone"
    return f"{category.replace(' perimeter', '')} zone"


def zone_colors() -> dict[str, str]:
    return {
        "South perimeter": "#f3b2c1",
        "East perimeter": "#a7d8d2",
        "North perimeter": "#9ccce3",
        "West perimeter": "#ffe08a",
        "Core": "#c7b7ea",
        "Other": "#dddddd",
    }


def surface_orientation_from_name(name: str) -> str | None:
    lowered = name.lower()
    for orientation in ["south", "east", "north", "west"]:
        if f"_{orientation}" in lowered or lowered.endswith(orientation):
            return orientation.capitalize()
    return None


def projection_u(surface: Surface, orientation: str) -> list[float]:
    if orientation in {"South", "North"}:
        return [v[0] for v in surface.vertices]
    return [v[1] for v in surface.vertices]


def draw_2d_dimension_line(
    ax,
    start: tuple[float, float],
    end: tuple[float, float],
    label: str,
    tick_orientation: str,
    tick_size: float = 0.35,
    label_offset: tuple[float, float] = (0.0, 0.0),
    fontsize: float = 12.0,
) -> None:
    """Draw a dimension segment with end ticks on a 2D axes."""

    ax.plot([start[0], end[0]], [start[1], end[1]], color="#222222", linewidth=1.05)
    for point in [start, end]:
        if tick_orientation == "vertical":
            p0 = (point[0], point[1] - tick_size)
            p1 = (point[0], point[1] + tick_size)
        else:
            p0 = (point[0] - tick_size, point[1])
            p1 = (point[0] + tick_size, point[1])
        ax.plot([p0[0], p1[0]], [p0[1], p1[1]], color="#222222", linewidth=1.05)

    midpoint = ((start[0] + end[0]) / 2 + label_offset[0], (start[1] + end[1]) / 2 + label_offset[1])
    ax.text(
        midpoint[0],
        midpoint[1],
        label,
        ha="center",
        va="center",
        fontsize=fontsize,
        color="#111111",
        bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.9, "pad": 1.5},
    )


def plot_facade_elevations(building_surfaces: list[Surface], fenestration_surfaces: list[Surface]) -> None:
    exterior_walls = [
        s for s in building_surfaces
        if s.surface_type.lower() == "wall" and s.outside_boundary.strip().lower() == "outdoors"
    ]
    parents = {s.name: s for s in building_surfaces}
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 7.0), dpi=180)
    orientations = ["South", "East", "North", "West"]
    facade_ranges = {}
    for orientation in orientations:
        walls = [s for s in exterior_walls if surface_orientation_from_name(s.name) == orientation]
        us = [u for wall in walls for u in projection_u(wall, orientation)]
        zs = [v[2] for wall in walls for v in wall.vertices]
        facade_ranges[orientation] = (min(us), max(us), min(zs), max(zs))
    common_width = max(values[1] - values[0] for values in facade_ranges.values())
    common_height = max(values[3] - values[2] for values in facade_ranges.values())

    for ax, orientation in zip(axes.ravel(), orientations):
        walls = [s for s in exterior_walls if surface_orientation_from_name(s.name) == orientation]
        for wall in walls:
            us = projection_u(wall, orientation)
            zs = [v[2] for v in wall.vertices]
            rect = PolygonPatch(
                [
                    (min(us), min(zs)),
                    (max(us), min(zs)),
                    (max(us), max(zs)),
                    (min(us), max(zs)),
                ],
                closed=True,
                facecolor="#eef2f4",
                edgecolor="#333333",
                linewidth=0.75,
                alpha=1.0,
            )
            ax.add_patch(rect)

        windows = []
        for win in fenestration_surfaces:
            if win.surface_type.lower() != "window":
                continue
            parent = parents.get(win.parent)
            if parent and surface_orientation_from_name(parent.name) == orientation:
                windows.append(win)
        for win in windows:
            us = projection_u(win, orientation)
            zs = [v[2] for v in win.vertices]
            rect = PolygonPatch(
                [
                    (min(us), min(zs)),
                    (max(us), min(zs)),
                    (max(us), max(zs)),
                    (min(us), max(zs)),
                ],
                closed=True,
                facecolor="#6bb7df",
                edgecolor="#0b6fa4",
                linewidth=0.65,
                alpha=1.0,
            )
            ax.add_patch(rect)

        u_min, u_max, z_min, z_max = facade_ranges[orientation]
        width = u_max - u_min
        height = z_max - z_min
        draw_2d_dimension_line(
            ax,
            (u_min, -0.72),
            (u_max, -0.72),
            f"{width:.1f} m",
            tick_orientation="vertical",
            label_offset=(0.0, -0.52),
            fontsize=12.0,
        )
        draw_2d_dimension_line(
            ax,
            (u_max + 1.65, z_min),
            (u_max + 1.65, z_max),
            f"{height:.1f} m",
            tick_orientation="horizontal",
            label_offset=(1.28, 0.0),
            fontsize=12.0,
        )
        ax.set_xlim(u_min - 1.4, u_min + common_width + 5.4)
        ax.set_ylim(-1.75, z_min + common_height + 1.05)
        ax.set_aspect("equal", adjustable="box")
        ax.set_title(f"{orientation} facade", fontsize=15, pad=9)
        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_visible(False)

    fig.suptitle("Facade Elevations with Discrete Floor-to-Ceiling Window Strips", fontsize=17)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG_DIR / "prototype_facade_elevations.png", bbox_inches="tight")
    plt.close(fig)


def plot_thermal_zone_floorplans(building_surfaces: list[Surface]) -> None:
    floors = thermal_zone_floor_surfaces(building_surfaces)
    floors_by_level: dict[str, list[Surface]] = defaultdict(list)
    for surface in floors:
        floors_by_level[floor_label(surface.zone)].append(surface)

    level_order = ["Bottom floor", "Middle floor", "Top floor"]
    colors = zone_colors()
    exterior = exterior_surfaces(building_surfaces)
    x_min, x_max, y_min, y_max, _, _ = bounds(exterior)

    fig, axes = plt.subplots(1, 3, figsize=(15, 5.4), dpi=180)
    for ax, level in zip(axes, level_order):
        for surface in sorted(floors_by_level[level], key=lambda s: zone_category(s.zone)):
            xy = [(x, y) for x, y, _ in surface.vertices]
            category = zone_category(surface.zone)
            patch = PolygonPatch(
                xy,
                closed=True,
                facecolor=colors[category],
                edgecolor="#333333",
                linewidth=1.0,
                alpha=0.86,
            )
            ax.add_patch(patch)
            cx = sum(x for x, _, _ in surface.vertices) / len(surface.vertices)
            cy = sum(y for _, y, _ in surface.vertices) / len(surface.vertices)
            ax.text(cx, cy, zone_short_label(surface.zone), ha="center", va="center", fontsize=10)

        draw_2d_dimension_line(
            ax,
            (x_min, y_min - 0.9),
            (x_max, y_min - 0.9),
            f"{x_max - x_min:.1f} m",
            tick_orientation="vertical",
            tick_size=0.42,
            label_offset=(0.0, -0.58),
            fontsize=11.5,
        )
        draw_2d_dimension_line(
            ax,
            (x_max + 2.2, y_min),
            (x_max + 2.2, y_max),
            f"{y_max - y_min:.1f} m",
            tick_orientation="horizontal",
            tick_size=0.42,
            label_offset=(1.45, 0.0),
            fontsize=11.5,
        )

        ax.set_title(level, fontsize=14, pad=8)
        ax.set_aspect("equal", adjustable="box")
        ax.set_xlim(x_min - 1.0, x_max + 5.6)
        ax.set_ylim(y_min - 2.2, y_max + 1.0)
        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_visible(False)

    legend_handles = [
        Patch(facecolor=color, edgecolor="#333333", label=category)
        for category, color in colors.items()
        if category != "Other"
    ]
    fig.legend(handles=legend_handles, loc="lower center", ncol=5, frameon=False, fontsize=10.5)
    fig.suptitle("Thermal Zone Layout by Floor", fontsize=17)
    fig.tight_layout(rect=(0, 0.09, 1, 0.94))
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG_DIR / "prototype_thermal_zone_floorplans.png", bbox_inches="tight")
    plt.close(fig)


def prism_faces(xy: list[tuple[float, float]], z_min: float, z_max: float) -> list[list[tuple[float, float, float]]]:
    bottom = [(x, y, z_min) for x, y in xy]
    top = [(x, y, z_max) for x, y in xy]
    faces = [bottom, top]
    for i, p1 in enumerate(xy):
        p2 = xy[(i + 1) % len(xy)]
        faces.append(
            [
                (p1[0], p1[1], z_min),
                (p2[0], p2[1], z_min),
                (p2[0], p2[1], z_max),
                (p1[0], p1[1], z_max),
            ]
        )
    return faces


def plot_thermal_zones_3d(building_surfaces: list[Surface]) -> None:
    floors = thermal_zone_floor_surfaces(building_surfaces)
    z_by_zone = zone_z_bounds(building_surfaces)
    colors = zone_colors()
    exterior = exterior_surfaces(building_surfaces)
    x_min, x_max, y_min, y_max, z_min, z_max = bounds(exterior)

    fig = plt.figure(figsize=(10, 8), dpi=180)
    ax = fig.add_subplot(111, projection="3d")

    for surface in sorted(floors, key=lambda s: (s.z_mean, zone_category(s.zone))):
        zone_z_min, zone_z_max = z_by_zone[surface.zone]
        xy = [(x, y) for x, y, _ in surface.vertices]
        category = zone_category(surface.zone)
        collection = Poly3DCollection(
            prism_faces(xy, zone_z_min, zone_z_max),
            facecolors=colors[category],
            edgecolors="#333333",
            linewidths=0.35,
            alpha=0.50,
        )
        ax.add_collection3d(collection)

        cx = sum(x for x, _, _ in surface.vertices) / len(surface.vertices)
        cy = sum(y for _, y, _ in surface.vertices) / len(surface.vertices)
        cz = (zone_z_min + zone_z_max) / 2
        ax.text(
            cx,
            cy,
            cz,
            zone_short_label(surface.zone),
            ha="center",
            va="center",
            fontsize=7.8,
            color="#111111",
            bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.55, "pad": 0.8},
        )

    draw_3d_segment_label(
        ax,
        (x_min, y_min - 4.0, z_min),
        (x_max, y_min - 4.0, z_min),
        f"{x_max - x_min:.1f} m",
        tick_axis="y",
        label_offset=(0.0, -1.25, 0.15),
    )
    draw_3d_segment_label(
        ax,
        (x_max + 4.0, y_min, z_min),
        (x_max + 4.0, y_max, z_min),
        f"{y_max - y_min:.1f} m",
        tick_axis="x",
        label_offset=(2.0, 0.0, 0.15),
    )
    draw_3d_segment_label(
        ax,
        (x_max + 4.0, y_max + 3.2, z_min),
        (x_max + 4.0, y_max + 3.2, z_max),
        f"{z_max - z_min:.1f} m",
        tick_axis="x",
        label_offset=(2.1, 0.0, 0.0),
    )

    ax.set_title("Medium Office Thermal Zones - 3D", fontsize=16, pad=18)
    ax.view_init(elev=25, azim=-55)
    ax.set_xlim(x_min - 5.0, x_max + 8.5)
    ax.set_ylim(y_min - 6.0, y_max + 6.0)
    ax.set_zlim(z_min, z_max + 1.6)
    ax.set_box_aspect((x_max - x_min + 13.5, y_max - y_min + 12.0, z_max - z_min + 1.6))
    ax.set_axis_off()
    legend_handles = [
        Patch(facecolor=color, edgecolor="#333333", label=category)
        for category, color in colors.items()
        if category != "Other"
    ]
    ax.legend(handles=legend_handles, loc="upper left", bbox_to_anchor=(0.0, 0.98), frameon=False, fontsize=9.5)
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "prototype_thermal_zones_3d.png", bbox_inches="tight")
    plt.close(fig)


def plot_floorplan(
    building_surfaces: list[Surface],
    fenestration_surfaces: list[Surface],
    with_candidates: bool,
) -> None:
    floors = footprint_polygons(building_surfaces)
    exterior_walls = [
        s for s in building_surfaces
        if s.surface_type.lower() == "wall" and s.outside_boundary.strip().lower() == "outdoors"
    ]

    fig_size = (11.2, 8.0) if with_candidates else (8.0, 5.8)
    fig, ax = plt.subplots(figsize=fig_size, dpi=300)
    paper_zone_colors = zone_colors()
    for surface in floors:
        xy = [(x, y) for x, y, _ in surface.vertices]
        category = zone_category(surface.zone)
        patch = PolygonPatch(
            xy,
            closed=True,
            facecolor=paper_zone_colors[category],
            edgecolor="#4a4a4a",
            linewidth=1.15,
            alpha=0.48,
        )
        ax.add_patch(patch)
        cx = sum(x for x, _, _ in surface.vertices) / len(surface.vertices)
        cy = sum(y for _, y, _ in surface.vertices) / len(surface.vertices)
        ax.text(
            cx,
            cy,
            zone_paper_label(surface.zone),
            ha="center",
            va="center",
            fontsize=9.8,
            color="#111111",
            bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.70, "pad": 1.4},
        )

    for wall in exterior_walls:
        xy = [(x, y) for x, y, _ in wall.vertices]
        ax.plot(
            [p[0] for p in xy + [xy[0]]],
            [p[1] for p in xy + [xy[0]]],
            color="#111111",
            linewidth=1.55,
            zorder=2,
        )

    bottom_windows = [w for w in fenestration_surfaces if "_bot_" in w.name.lower() and w.surface_type.lower() == "window"]
    for win in bottom_windows:
        xy = [(x, y) for x, y, _ in win.vertices]
        ax.plot(
            [p[0] for p in xy + [xy[0]]],
            [p[1] for p in xy + [xy[0]]],
            color="#0072B2",
            linewidth=2.4,
            solid_capstyle="round",
            zorder=4,
        )

    if with_candidates and CANDIDATES_CSV.exists():
        with CANDIDATES_CSV.open("r", encoding="utf-8-sig", newline="") as f:
            candidates = list(csv.DictReader(f))
        styles = {
            "South": ("#1f77b4", "o"),
            "East": ("#2ca02c", "s"),
            "West": ("#d62728", "^"),
            "North": ("#8064A2", "D"),
            "Corner": ("#C47F2E", "P"),
        }
        for facade, (color, marker) in styles.items():
            group = [r for r in candidates if r["facade"] == facade]
            ax.scatter(
                [float(r["x"]) for r in group],
                [float(r["y"]) for r in group],
                s=46,
                color=color,
                marker=marker,
                edgecolor="white",
                linewidth=0.75,
                label=f"{facade} candidates",
                zorder=5,
            )
            for r in group:
                x = float(r["x"])
                y = float(r["y"])
                layer = str(r.get("distance_layer", ""))
                is_corner = str(r.get("position_type", "")) == "Corner"
                if facade == "South":
                    if layer == "Far":
                        label_offset = (0, -10)
                        vertical_alignment = "top"
                    else:
                        label_offset = (0, 10)
                        vertical_alignment = "bottom"
                    horizontal_alignment = "center"
                elif facade == "North":
                    if layer == "Far":
                        label_offset = (0, 10)
                        vertical_alignment = "bottom"
                    else:
                        label_offset = (0, -10)
                        vertical_alignment = "top"
                    horizontal_alignment = "center"
                elif facade == "East":
                    label_offset = (8, 0)
                    horizontal_alignment = "left"
                    vertical_alignment = "center"
                elif facade == "West":
                    label_offset = (-8, 0)
                    horizontal_alignment = "right"
                    vertical_alignment = "center"
                else:
                    if x < 0:
                        dx = -8
                        horizontal_alignment = "right"
                    else:
                        dx = 8
                        horizontal_alignment = "left"
                    if y < 0:
                        dy = -8
                        vertical_alignment = "top"
                    else:
                        dy = 8
                        vertical_alignment = "bottom"
                    label_offset = (dx, dy)
                if is_corner:
                    pass
                ax.annotate(
                    r["position_id"],
                    (x, y),
                    xytext=label_offset,
                    textcoords="offset points",
                    fontsize=7.2,
                    ha=horizontal_alignment,
                    va=vertical_alignment,
                    color="#111111",
                    clip_on=False,
                    bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.82, "pad": 0.7},
                )

    x_min, x_max, y_min, y_max, _, _ = bounds(exterior_surfaces(building_surfaces))
    if with_candidates:
        ax.set_xlim(x_min - 17.0, x_max + 17.0)
        ax.set_ylim(y_min - 13.0, y_max + 17.0)
    else:
        ax.set_xlim(x_min - 2.0, x_max + 2.0)
        ax.set_ylim(y_min - 2.0, y_max + 2.0)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel("x coordinate (m, east positive)", fontsize=11.2)
    ax.set_ylabel("y coordinate (m, north positive)", fontsize=11.2)
    title = "(a) Ground-floor thermal zones"
    if with_candidates:
        title += " and candidate tree positions"
    ax.set_title(title, fontsize=11.8, fontweight="bold", loc="left", pad=7)
    ax.tick_params(axis="both", labelsize=10.4, width=1.0, length=4.0)
    ax.grid(True, linestyle="--", linewidth=0.45, alpha=0.32)
    for spine in ax.spines.values():
        spine.set_linewidth(1.0)
    if with_candidates:
        ax.legend(
            loc="upper center",
            bbox_to_anchor=(0.5, -0.085),
            ncol=5,
            frameon=False,
            fontsize=10.4,
            handletextpad=0.55,
            columnspacing=1.8,
        )

    FIG_DIR.mkdir(parents=True, exist_ok=True)
    filename = "prototype_floorplan_with_tree_candidates.png" if with_candidates else "prototype_floorplan.png"
    fig.tight_layout()
    fig.savefig(FIG_DIR / filename, bbox_inches="tight")
    fig.savefig(FIG_DIR / filename.replace(".png", ".pdf"), bbox_inches="tight")
    plt.close(fig)


def write_summary(building_surfaces: list[Surface], fenestration_surfaces: list[Surface]) -> None:
    exterior = exterior_surfaces(building_surfaces)
    walls = [s for s in exterior if s.surface_type.lower() == "wall"]
    windows = [s for s in fenestration_surfaces if s.surface_type.lower() == "window"]
    x_min, x_max, y_min, y_max, z_min, z_max = bounds(exterior)

    rows = [
        ("building_surface_count", len(building_surfaces)),
        ("fenestration_surface_count", len(fenestration_surfaces)),
        ("exterior_surface_count", len(exterior)),
        ("window_count", len(windows)),
        ("exterior_wall_area_m2", round(sum(s.area for s in walls), 3)),
        ("window_area_m2", round(sum(s.area for s in windows), 3)),
        ("whole_building_wwr", round(sum(s.area for s in windows) / sum(s.area for s in walls), 6)),
        ("x_min_m", round(x_min, 3)),
        ("x_max_m", round(x_max, 3)),
        ("y_min_m", round(y_min, 3)),
        ("y_max_m", round(y_max, 3)),
        ("z_min_m", round(z_min, 3)),
        ("z_max_m", round(z_max, 3)),
    ]

    zone_counts = Counter(s.zone for s in building_surfaces if s.zone)
    for zone, count in sorted(zone_counts.items()):
        rows.append((f"surface_count_zone_{zone}", count))

    TABLE_DIR.mkdir(parents=True, exist_ok=True)
    with (TABLE_DIR / "prototype_geometry_summary.csv").open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["parameter", "value"])
        writer.writerows(rows)


def main() -> None:
    objects = parse_idf(IDF_PATH)
    building_surfaces, fenestration_surfaces = parse_surfaces(objects)
    plot_3d(building_surfaces, fenestration_surfaces)
    plot_floorplan(building_surfaces, fenestration_surfaces, with_candidates=False)
    plot_floorplan(building_surfaces, fenestration_surfaces, with_candidates=True)
    plot_facade_elevations(building_surfaces, fenestration_surfaces)
    plot_thermal_zone_floorplans(building_surfaces)
    plot_thermal_zones_3d(building_surfaces)
    write_summary(building_surfaces, fenestration_surfaces)

    print(f"Visualized IDF: {IDF_PATH}")
    print(f"Building surfaces: {len(building_surfaces)}")
    print(f"Fenestration surfaces: {len(fenestration_surfaces)}")
    print(f"Wrote figures to: {FIG_DIR}")
    print(f"Wrote summary to: {TABLE_DIR / 'prototype_geometry_summary.csv'}")


if __name__ == "__main__":
    main()
