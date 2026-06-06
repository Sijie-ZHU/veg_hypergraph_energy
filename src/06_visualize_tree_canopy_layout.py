"""Visualize a sample vegetation layout with 3D tree-canopy bodies.

Default output:
- outputs/figures/tree_canopy_layout_L0001_3d.png
- outputs/figures/tree_canopy_layout_L0001_3d.pdf
"""

from __future__ import annotations

import csv
import importlib.util
import math
import sys
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from mpl_toolkits.mplot3d.art3d import Poly3DCollection


PROJECT_ROOT = Path(__file__).resolve().parents[1]
FIG_DIR = PROJECT_ROOT / "outputs" / "figures"
CANDIDATES_CSV = PROJECT_ROOT / "data" / "processed" / "candidate_positions.csv"
LAYOUTS_CSV = PROJECT_ROOT / "data" / "processed" / "layout_samples.csv"
IDF_PATH = PROJECT_ROOT / "data" / "prototype" / "medium_office_base.idf"
DEFAULT_LAYOUT_ID = "L0001"
TREE_HEIGHT_M = 9.0
CROWN_BOTTOM_M = 2.5
CROWN_DIAMETER_M = 6.0
CANOPY_AZIMUTH_SEGMENTS = 8
CANOPY_POLAR_ANGLES = [0.0, math.pi / 3.0, 2.0 * math.pi / 3.0, math.pi]


def load_module(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot import module from {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


viz = load_module(PROJECT_ROOT / "src" / "04_visualize_prototype.py", "prototype_viz")
trees = load_module(PROJECT_ROOT / "src" / "05_generate_tree_shading_idfs.py", "tree_shading")
CANOPY_AZIMUTH_SEGMENTS = trees.CANOPY_AZIMUTH_SEGMENTS
CANOPY_POLAR_ANGLES = trees.CANOPY_POLAR_ANGLES


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def selected_layout(layout_id: str) -> dict[str, str]:
    for row in read_csv(LAYOUTS_CSV):
        if row["layout_id"] == layout_id:
            return row
    raise ValueError(f"Layout not found: {layout_id}")


def selected_candidates(layout: dict[str, str]) -> list[trees.Candidate]:
    candidates = trees.load_candidates(CANDIDATES_CSV)
    selected = []
    for candidate in candidates:
        if layout.get(f"z_{candidate.position_id}", "0") == "1":
            selected.append(candidate)
    return selected


def selected_tree_faces(candidates: list[trees.Candidate]) -> list[list[tuple[float, float, float]]]:
    faces = []
    for candidate in candidates:
        faces.extend(trees.canopy_faces(candidate))
    return faces


def canopy_ring_points_24(candidate: trees.Candidate, polar_angle: float) -> list[tuple[float, float, float]]:
    horizontal_radius = CROWN_DIAMETER_M / 2.0
    vertical_radius = (TREE_HEIGHT_M - CROWN_BOTTOM_M) / 2.0
    center_z = (TREE_HEIGHT_M + CROWN_BOTTOM_M) / 2.0
    max_discrete_sin = max(math.sin(angle) for angle in CANOPY_POLAR_ANGLES)
    ring_radius = horizontal_radius * math.sin(polar_angle) / max_discrete_sin
    z = center_z + vertical_radius * math.cos(polar_angle)
    points = []
    for i in range(CANOPY_AZIMUTH_SEGMENTS):
        azimuth = 2.0 * math.pi * i / CANOPY_AZIMUTH_SEGMENTS
        points.append((candidate.x + ring_radius * math.cos(azimuth), candidate.y + ring_radius * math.sin(azimuth), z))
    return points


def canopy_faces_24(candidate: trees.Candidate) -> list[list[tuple[float, float, float]]]:
    rings = [canopy_ring_points_24(candidate, angle) for angle in CANOPY_POLAR_ANGLES]
    faces = []
    for ring_index in range(len(rings) - 1):
        upper = rings[ring_index]
        lower = rings[ring_index + 1]
        for i in range(CANOPY_AZIMUTH_SEGMENTS):
            j = (i + 1) % CANOPY_AZIMUTH_SEGMENTS
            if ring_index == 0:
                faces.append([upper[i], lower[i], lower[j]])
            elif ring_index == len(rings) - 2:
                faces.append([upper[i], upper[j], lower[j]])
            else:
                faces.append([upper[i], upper[j], lower[j], lower[i]])
    return faces


def plot_tree_layout_3d(layout_id: str = DEFAULT_LAYOUT_ID) -> Path:
    layout = selected_layout(layout_id)
    tree_candidates = selected_candidates(layout)

    objects = viz.parse_idf(IDF_PATH)
    building_surfaces, fenestration_surfaces = viz.parse_surfaces(objects)
    exterior = viz.exterior_surfaces(building_surfaces)
    surface_by_name = {surface.name: surface for surface in building_surfaces}
    x_min, x_max, y_min, y_max, z_min, z_max = viz.bounds(exterior)

    fig = plt.figure(figsize=(8.2, 5.4), dpi=300)
    ax = fig.add_subplot(111, projection="3d", computed_zorder=False)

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
            linewidths=0.26,
            alpha=1.0,
            zsort="min",
        )
        collection.set_zorder(1)
        ax.add_collection3d(collection)

    visible_window_orientations = {"South", "East"}
    windows = []
    for surface in fenestration_surfaces:
        if surface.surface_type.lower() != "window":
            continue
        parent = surface_by_name.get(surface.parent)
        if parent is None:
            continue
        if viz.surface_orientation_from_name(parent.name) not in visible_window_orientations:
            continue
        windows.append(viz.offset_window_for_view(surface, parent, offset=0.22))
    if windows:
        window_collection = Poly3DCollection(
            windows,
            facecolors="#0284c7",
            edgecolors="#075985",
            linewidths=0.26,
            alpha=1.0,
            zsort="min",
        )
        window_collection.set_zorder(8)
        ax.add_collection3d(window_collection)

    canopy_faces = selected_tree_faces(tree_candidates)
    if canopy_faces:
        canopy_collection = Poly3DCollection(
            canopy_faces,
            facecolors="#55a868",
            edgecolors="#14532d",
            linewidths=0.34,
            alpha=0.56,
            zsort="min",
        )
        canopy_collection.set_zorder(10)
        ax.add_collection3d(canopy_collection)

        for candidate in tree_candidates:
            ax.plot(
                [candidate.x, candidate.x],
                [candidate.y, candidate.y],
                [0.0, CROWN_BOTTOM_M],
                color="#7c4a2d",
                linewidth=1.45,
                zorder=11,
            )
            equator = trees.canopy_ring_points(candidate, CANOPY_POLAR_ANGLES[1])
            closed_equator = equator + [equator[0]]
            ax.plot(
                [p[0] for p in closed_equator],
                [p[1] for p in closed_equator],
                [p[2] for p in closed_equator],
                color="#14532d",
                linewidth=0.75,
                zorder=11,
            )
            ax.text(
                candidate.x,
                candidate.y - 0.85,
                TREE_HEIGHT_M + 0.62,
                candidate.position_id,
                fontsize=8.6,
                ha="center",
                va="bottom",
                color="#0f172a",
                bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.82, "pad": 0.65},
                zorder=12,
            )

    legend_handles = [
        Patch(facecolor="#dce7ec", edgecolor="#3d3d3d", label="Opaque building envelope"),
        Patch(facecolor="#0284c7", edgecolor="#075985", label="Visible windows"),
        Patch(facecolor="#55a868", edgecolor="#14532d", alpha=0.62, label=f"{trees.canopy_face_count()}-face tree canopy"),
    ]
    ax.legend(
        handles=legend_handles,
        loc="upper left",
        bbox_to_anchor=(0.015, 0.985),
        frameon=True,
        framealpha=0.92,
        edgecolor="#d1d5db",
        fontsize=8.2,
        borderpad=0.45,
        labelspacing=0.35,
        handlelength=1.25,
    )

    ax.text2D(
        0.015,
        0.045,
        f"{layout_id}: {layout['layout_name']} | {trees.canopy_face_count()} faces/tree | target tau=0.15/0.35/0.60",
        transform=ax.transAxes,
        fontsize=8.5,
        color="#1f2937",
    )
    ax.view_init(elev=22, azim=-57)
    ax.set_xlim(x_min - 9.0, x_max + 5.0)
    ax.set_ylim(y_min - 12.0, y_max + 3.4)
    ax.set_zlim(z_min, z_max + 0.9)
    ax.set_box_aspect((x_max - x_min + 14.0, y_max - y_min + 15.4, z_max - z_min + 0.9))
    ax.set_axis_off()

    FIG_DIR.mkdir(parents=True, exist_ok=True)
    output_png = FIG_DIR / f"tree_canopy_layout_{layout_id}_3d.png"
    output_pdf = FIG_DIR / f"tree_canopy_layout_{layout_id}_3d.pdf"
    fig.subplots_adjust(left=0.0, right=1.0, bottom=0.0, top=1.0)
    fig.savefig(output_png, bbox_inches="tight")
    fig.savefig(output_pdf, bbox_inches="tight")
    plt.close(fig)
    return output_png


def main() -> None:
    output = plot_tree_layout_3d(DEFAULT_LAYOUT_ID)
    print(f"Wrote tree-canopy layout visualization to: {output}")


if __name__ == "__main__":
    main()
