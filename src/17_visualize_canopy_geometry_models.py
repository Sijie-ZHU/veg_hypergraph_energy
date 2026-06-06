"""Visualize the tree-canopy geometry models in a typical scene.

Outputs:
- outputs/figures/canopy_geometry_models_scene_L0001.png
- outputs/figures/canopy_geometry_models_scene_L0001.pdf
- outputs/figures/canopy_geometry_models_closeup.png
- outputs/figures/canopy_geometry_models_closeup.pdf
"""

from __future__ import annotations

import csv
import importlib.util
import sys
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from mpl_toolkits.mplot3d.art3d import Poly3DCollection


PROJECT_ROOT = Path(__file__).resolve().parents[1]
FIG_DIR = PROJECT_ROOT / "outputs" / "figures"
IDF_PATH = PROJECT_ROOT / "data" / "prototype" / "medium_office_base.idf"
CANDIDATES_CSV = PROJECT_ROOT / "data" / "processed" / "candidate_positions.csv"
LAYOUTS_CSV = PROJECT_ROOT / "data" / "processed" / "layout_samples.csv"
DEFAULT_LAYOUT_ID = "L0001"

MODES = ["single", "cross2", "face18", "face48"]
MODE_LABELS = {
    "single": "Single ellipse",
    "cross2": "Crossed ellipses",
    "face18": "18-face ellipsoid",
    "face48": "48-face ellipsoid",
}
MODE_NOTES = {
    "single": "1 surface/tree, tau = target",
    "cross2": "2 surfaces/tree, tau = sqrt(target)",
    "face18": "18 surfaces/tree, tau = sqrt(target)",
    "face48": "48 surfaces/tree, tau = sqrt(target)",
}


def load_module(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot import module from {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


viz = load_module(PROJECT_ROOT / "src" / "04_visualize_prototype.py", "prototype_viz_models")
compare = load_module(PROJECT_ROOT / "src" / "16_compare_tree_geometry_cases.py", "canopy_compare_models")
trees = compare.trees


def read_csv_dicts(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def selected_layout(layout_id: str) -> dict[str, str]:
    for row in read_csv_dicts(LAYOUTS_CSV):
        if row["layout_id"] == layout_id:
            return row
    raise ValueError(f"Layout not found: {layout_id}")


def selected_candidates(layout: dict[str, str]) -> list[trees.Candidate]:
    candidates = trees.load_candidates(CANDIDATES_CSV)
    return [candidate for candidate in candidates if str(layout.get(f"z_{candidate.position_id}", "0")).strip() == "1"]


def tree_faces(mode: str, candidates: list[trees.Candidate]) -> list[list[tuple[float, float, float]]]:
    faces = []
    for candidate in candidates:
        faces.extend(compare.canopy_faces(mode, candidate))
    return faces


def draw_building(ax) -> tuple[float, float, float, float, float, float]:
    objects = viz.parse_idf(IDF_PATH)
    building_surfaces, fenestration_surfaces = viz.parse_surfaces(objects)
    exterior = viz.exterior_surfaces(building_surfaces)
    surface_by_name = {surface.name: surface for surface in building_surfaces}
    x_min, x_max, y_min, y_max, z_min, z_max = viz.bounds(exterior)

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
            edgecolors="#374151",
            linewidths=0.18,
            alpha=1.0,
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
        if viz.surface_orientation_from_name(parent.name) not in {"South", "East"}:
            continue
        windows.append(viz.offset_window_for_view(surface, parent, offset=0.22))
    if windows:
        collection = Poly3DCollection(
            windows,
            facecolors="#0284c7",
            edgecolors="#075985",
            linewidths=0.18,
            alpha=1.0,
            zsort="min",
        )
        collection.set_zorder(8)
        ax.add_collection3d(collection)

    return x_min, x_max, y_min, y_max, z_min, z_max


def draw_canopy_model(ax, mode: str, candidates: list[trees.Candidate]) -> None:
    faces = tree_faces(mode, candidates)
    if faces:
        collection = Poly3DCollection(
            faces,
            facecolors="#55a868",
            edgecolors="#14532d",
            linewidths=0.38 if mode in {"single", "cross2"} else 0.30,
            alpha=0.58,
            zsort="min",
        )
        collection.set_zorder(10)
        ax.add_collection3d(collection)

    for candidate in candidates:
        ax.plot(
            [candidate.x, candidate.x],
            [candidate.y, candidate.y],
            [0.0, compare.CROWN_BOTTOM_M],
            color="#7c4a2d",
            linewidth=1.10,
            zorder=11,
        )


def format_scene_axis(ax, bounds: tuple[float, float, float, float, float, float]) -> None:
    x_min, x_max, y_min, y_max, z_min, z_max = bounds
    ax.view_init(elev=22, azim=-57)
    ax.set_xlim(x_min - 9.0, x_max + 5.0)
    ax.set_ylim(y_min - 12.0, y_max + 3.4)
    ax.set_zlim(z_min, z_max + 1.0)
    ax.set_box_aspect((x_max - x_min + 14.0, y_max - y_min + 15.4, z_max - z_min + 1.0))
    ax.set_axis_off()


def plot_scene(layout_id: str = DEFAULT_LAYOUT_ID) -> tuple[Path, Path]:
    layout = selected_layout(layout_id)
    candidates = selected_candidates(layout)

    fig = plt.figure(figsize=(15.4, 7.0), dpi=260)
    axes = [fig.add_subplot(2, 2, i + 1, projection="3d", computed_zorder=False) for i in range(4)]

    for index, (ax, mode) in enumerate(zip(axes, MODES), start=1):
        scene_bounds = draw_building(ax)
        draw_canopy_model(ax, mode, candidates)
        format_scene_axis(ax, scene_bounds)
        ax.text2D(
            0.02,
            0.96,
            f"({chr(96 + index)}) {MODE_LABELS[mode]}",
            transform=ax.transAxes,
            fontsize=13.5,
            fontweight="bold",
            color="#111827",
        )
        ax.text2D(
            0.02,
            0.90,
            MODE_NOTES[mode],
            transform=ax.transAxes,
            fontsize=9.8,
            color="#374151",
        )
    legend_handles = [
        Patch(facecolor="#dce7ec", edgecolor="#374151", label="Opaque envelope"),
        Patch(facecolor="#0284c7", edgecolor="#075985", label="Visible windows"),
        Patch(facecolor="#55a868", edgecolor="#14532d", alpha=0.58, label="Tree canopy model"),
    ]
    fig.legend(
        handles=legend_handles,
        loc="lower center",
        ncol=3,
        frameon=False,
        fontsize=10.8,
        bbox_to_anchor=(0.5, 0.018),
    )
    fig.text(
        0.5,
        0.082,
        f"Typical layout {layout_id}: {layout['layout_name']} | Tree height 9 m, crown bottom 2.5 m, crown diameter 6 m",
        ha="center",
        va="center",
        fontsize=10.8,
        color="#1f2937",
    )
    fig.subplots_adjust(left=0.005, right=0.995, bottom=0.14, top=0.995, wspace=0.005, hspace=0.02)

    FIG_DIR.mkdir(parents=True, exist_ok=True)
    png = FIG_DIR / f"canopy_geometry_models_scene_{layout_id}.png"
    pdf = FIG_DIR / f"canopy_geometry_models_scene_{layout_id}.pdf"
    fig.savefig(png, bbox_inches="tight")
    fig.savefig(pdf, bbox_inches="tight")
    plt.close(fig)
    return png, pdf


def draw_closeup_trunk(ax, candidate: trees.Candidate) -> None:
    ax.plot(
        [candidate.x, candidate.x],
        [candidate.y, candidate.y],
        [0.0, compare.CROWN_BOTTOM_M],
        color="#7c4a2d",
        linewidth=2.0,
        zorder=11,
    )


def format_closeup_axis(ax, candidate: trees.Candidate) -> None:
    r = compare.CROWN_DIAMETER_M / 2.0
    ax.view_init(elev=18, azim=-42)
    ax.set_xlim(candidate.x - r - 0.6, candidate.x + r + 0.6)
    ax.set_ylim(candidate.y - r - 0.6, candidate.y + r + 0.6)
    ax.set_zlim(0.0, compare.TREE_HEIGHT_M + 0.5)
    ax.set_box_aspect((1.0, 1.0, 1.25))
    ax.set_axis_off()


def plot_closeup(layout_id: str = DEFAULT_LAYOUT_ID) -> tuple[Path, Path]:
    candidates = selected_candidates(selected_layout(layout_id))
    candidate = candidates[0]
    fig = plt.figure(figsize=(13.6, 3.4), dpi=260)
    axes = [fig.add_subplot(1, 4, i + 1, projection="3d", computed_zorder=False) for i in range(4)]

    for index, (ax, mode) in enumerate(zip(axes, MODES), start=1):
        faces = compare.canopy_faces(mode, candidate)
        collection = Poly3DCollection(
            faces,
            facecolors="#55a868",
            edgecolors="#14532d",
            linewidths=0.62 if mode in {"single", "cross2"} else 0.44,
            alpha=0.60,
            zsort="min",
        )
        ax.add_collection3d(collection)
        draw_closeup_trunk(ax, candidate)
        format_closeup_axis(ax, candidate)
        ax.text2D(
            0.02,
            0.94,
            f"({chr(96 + index)}) {MODE_LABELS[mode]}",
            transform=ax.transAxes,
            fontsize=12.5,
            fontweight="bold",
            color="#111827",
        )
        ax.text2D(
            0.02,
            0.86,
            MODE_NOTES[mode],
            transform=ax.transAxes,
            fontsize=8.8,
            color="#374151",
        )

    fig.subplots_adjust(left=0.005, right=0.995, bottom=0.02, top=0.995, wspace=0.01)
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    png = FIG_DIR / "canopy_geometry_models_closeup.png"
    pdf = FIG_DIR / "canopy_geometry_models_closeup.pdf"
    fig.savefig(png, bbox_inches="tight")
    fig.savefig(pdf, bbox_inches="tight")
    plt.close(fig)
    return png, pdf


def main() -> None:
    scene_png, scene_pdf = plot_scene(DEFAULT_LAYOUT_ID)
    closeup_png, closeup_pdf = plot_closeup(DEFAULT_LAYOUT_ID)
    print(f"Wrote scene figure to: {scene_png}")
    print(f"Wrote scene PDF to: {scene_pdf}")
    print(f"Wrote close-up figure to: {closeup_png}")
    print(f"Wrote close-up PDF to: {closeup_pdf}")


if __name__ == "__main__":
    main()
