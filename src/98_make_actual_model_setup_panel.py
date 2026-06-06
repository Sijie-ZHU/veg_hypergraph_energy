"""Create an actual-model setup panel for the method framework figure.

This panel uses the study's parsed IDF geometry and generated candidate-site
CSV instead of a fully abstract vector icon. It is designed to replace the left
part of panel a in the overview framework figure.
"""

from __future__ import annotations

import csv
import importlib.util
import re
import sys
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Polygon as PolygonPatch
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
from PIL import Image, ImageChops


PROJECT_ROOT = Path(__file__).resolve().parents[1]
FIG_DIR = PROJECT_ROOT / "outputs" / "figures"
GEOM_SCRIPT = PROJECT_ROOT / "src" / "04_visualize_prototype.py"
CANDIDATES_CSV = PROJECT_ROOT / "data" / "processed" / "candidate_positions.csv"

COL = {
    "blue": "#0284C7",
    "dark_blue": "#075985",
    "south": "#1F78B4",
    "east": "#2CA02C",
    "west": "#D62728",
    "north": "#7B61A8",
    "corner": "#C47A25",
    "gray": "#5F666A",
    "light_gray": "#EDF2F3",
}


def apply_style() -> None:
    mpl.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "DejaVu Sans", "Liberation Sans"],
            "svg.fonttype": "none",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "figure.facecolor": "white",
            "savefig.facecolor": "white",
            "font.size": 8.8,
        }
    )


def strip_svg_clipping(svg_path: Path) -> None:
    text = svg_path.read_text(encoding="utf-8")
    text = re.sub(r"\s*<clipPath\b.*?</clipPath>\s*", "\n", text, flags=re.DOTALL)
    text = re.sub(r'\sclip-path="url\([^"]+\)"', "", text)
    text = re.sub(r"\sclip-path='url\([^']+\)'", "", text)
    text = re.sub(r"clip-path:\s*url\([^)]+\);?", "", text)
    svg_path.write_text(text, encoding="utf-8")


def save_figure(fig: plt.Figure, stem: str) -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    base = FIG_DIR / stem
    for artist in fig.findobj():
        if hasattr(artist, "set_clip_on"):
            try:
                artist.set_clip_on(False)
            except Exception:
                pass
        if hasattr(artist, "set_clip_path"):
            try:
                artist.set_clip_path(None)
            except Exception:
                pass
    fig.savefig(base.with_suffix(".png"), dpi=450, bbox_inches=None, pad_inches=0)
    fig.savefig(base.with_suffix(".pdf"), bbox_inches=None, pad_inches=0)
    fig.savefig(base.with_suffix(".svg"), bbox_inches=None, pad_inches=0)
    strip_svg_clipping(base.with_suffix(".svg"))


def crop_white_margins(src: Path, dst: Path, padding: int = 12) -> None:
    image = Image.open(src).convert("RGBA")
    bg = Image.new("RGBA", image.size, (255, 255, 255, 255))
    diff = ImageChops.difference(image, bg)
    bbox = diff.getbbox()
    if bbox is None:
        image.save(dst)
        return
    left, upper, right, lower = bbox
    left = max(0, left - padding)
    upper = max(0, upper - padding)
    right = min(image.size[0], right + padding)
    lower = min(image.size[1], lower + padding)
    image.crop((left, upper, right, lower)).save(dst)


def load_geom_module():
    spec = importlib.util.spec_from_file_location("prototype_geom", GEOM_SCRIPT)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot import {GEOM_SCRIPT}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def load_candidates() -> list[dict[str, str]]:
    with CANDIDATES_CSV.open("r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def draw_actual_3d(ax, geom, building_surfaces, fenestration_surfaces, show_title: bool = True) -> None:
    exterior = geom.exterior_surfaces(building_surfaces)
    surface_by_name = {surface.name: surface for surface in building_surfaces}
    x_min, x_max, y_min, y_max, z_min, z_max = geom.bounds(exterior)

    color_by_type = {
        "Wall": "#DCE7EC",
        "Roof": "#C7D0D6",
        "Floor": "#E9ECEF",
    }
    for surface_type, color in color_by_type.items():
        polys = [s.vertices for s in exterior if s.surface_type == surface_type and len(s.vertices) >= 3]
        if not polys:
            continue
        collection = Poly3DCollection(
            polys,
            facecolors=color,
            edgecolors="#3D3D3D",
            linewidths=0.36,
            alpha=1.0,
            zsort="min",
        )
        collection.set_zorder(1)
        ax.add_collection3d(collection)

    windows = []
    visible_window_orientations = {"South", "East"}
    for surface in fenestration_surfaces:
        if surface.surface_type.lower() != "window":
            continue
        parent = surface_by_name.get(surface.parent)
        if parent is None:
            continue
        if geom.surface_orientation_from_name(parent.name) not in visible_window_orientations:
            continue
        windows.append(geom.offset_window_for_view(surface, parent))
    if windows:
        window_collection = Poly3DCollection(
            windows,
            facecolors=COL["blue"],
            edgecolors=COL["dark_blue"],
            linewidths=0.42,
            alpha=1.0,
            zsort="min",
        )
        window_collection.set_zorder(8)
        ax.add_collection3d(window_collection)

    top_zone_surfaces = [
        s for s in geom.thermal_zone_floor_surfaces(building_surfaces)
        if geom.floor_label(s.zone) == "Top floor"
    ]
    colors = geom.zone_colors()
    roof_zone_polys = []
    roof_zone_colors = []
    for surface in top_zone_surfaces:
        roof_zone_polys.append([(x, y, z_max + 0.035) for x, y, _ in surface.vertices])
        roof_zone_colors.append(colors[geom.zone_category(surface.zone)])
    if roof_zone_polys:
        ax.add_collection3d(
            Poly3DCollection(
                roof_zone_polys,
                facecolors=roof_zone_colors,
                edgecolors="#333333",
                linewidths=0.55,
                alpha=0.95,
                zorder=6,
            )
        )
        for surface in top_zone_surfaces:
            cx = sum(x for x, _, _ in surface.vertices) / len(surface.vertices)
            cy = sum(y for _, y, _ in surface.vertices) / len(surface.vertices)
            ax.text(
                cx,
                cy,
                z_max + 0.40,
                geom.zone_short_label(surface.zone),
                ha="center",
                va="center",
                fontsize=8.6,
                color="#111111",
                zorder=20,
                bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.88, "pad": 0.8},
            )

    ax.view_init(elev=25, azim=-55)
    ax.set_xlim(x_min - 3.5, x_max + 7.5)
    ax.set_ylim(y_min - 4.5, y_max + 5.0)
    ax.set_zlim(z_min, z_max + 1.25)
    ax.set_box_aspect((x_max - x_min + 11.0, y_max - y_min + 9.5, z_max - z_min + 1.25))
    ax.set_axis_off()
    if show_title:
        ax.text2D(
            0.03,
            0.96,
            "Actual 3D geometry and roof-zone map",
            transform=ax.transAxes,
            fontsize=8.6,
            fontweight="bold",
            color="#111111",
        )


def window_segments_for_plan(geom, building_surfaces, fenestration_surfaces) -> list[tuple[tuple[float, float], tuple[float, float]]]:
    parents = {s.name: s for s in building_surfaces}
    segments = set()
    for window in fenestration_surfaces:
        if window.surface_type.lower() != "window":
            continue
        parent = parents.get(window.parent)
        if parent is None:
            continue
        orientation = geom.surface_orientation_from_name(parent.name)
        if orientation is None:
            continue
        xs = [v[0] for v in window.vertices]
        ys = [v[1] for v in window.vertices]
        if orientation in {"South", "North"}:
            y = min(ys) if orientation == "South" else max(ys)
            p0 = (round(min(xs), 2), round(y, 2))
            p1 = (round(max(xs), 2), round(y, 2))
        else:
            x = max(xs) if orientation == "East" else min(xs)
            p0 = (round(x, 2), round(min(ys), 2))
            p1 = (round(x, 2), round(max(ys), 2))
        segments.add((p0, p1))
    return sorted(segments)


def draw_actual_plan(
    ax,
    geom,
    building_surfaces,
    fenestration_surfaces,
    candidates,
    show_title: bool = True,
    show_count: bool = True,
) -> None:
    bottom_surfaces = [
        s for s in geom.thermal_zone_floor_surfaces(building_surfaces)
        if geom.floor_label(s.zone) == "Bottom floor"
    ]
    colors = geom.zone_colors()
    for surface in bottom_surfaces:
        pts = [(x, y) for x, y, _ in surface.vertices]
        ax.add_patch(
            PolygonPatch(
                pts,
                closed=True,
                facecolor=colors[geom.zone_category(surface.zone)],
                edgecolor="#4B4B4B",
                linewidth=0.8,
                alpha=0.55,
                zorder=2,
            )
        )
        cx = sum(x for x, _ in pts) / len(pts)
        cy = sum(y for _, y in pts) / len(pts)
        ax.text(
            cx,
            cy,
            geom.zone_paper_label(surface.zone).replace(" perimeter", ""),
            fontsize=7.2,
            ha="center",
            va="center",
            color="#111111",
            bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.78, "pad": 0.5},
            zorder=5,
        )

    for (x0, y0), (x1, y1) in window_segments_for_plan(geom, building_surfaces, fenestration_surfaces):
        ax.plot([x0, x1], [y0, y1], color=COL["blue"], linewidth=2.2, solid_capstyle="round", zorder=7)

    marker_by_facade = {
        "South": ("o", COL["south"]),
        "East": ("s", COL["east"]),
        "West": ("^", COL["west"]),
        "North": ("D", COL["north"]),
        "Corner": ("P", COL["corner"]),
    }
    for facade, (marker, color) in marker_by_facade.items():
        group = []
        for row in candidates:
            if row.get("position_type") == "Corner":
                row_group = "Corner"
            else:
                row_group = row.get("facade", "")
            if row_group == facade:
                group.append(row)
        if not group:
            continue
        ax.scatter(
            [float(r["x"]) for r in group],
            [float(r["y"]) for r in group],
            s=22 if facade != "Corner" else 28,
            marker=marker,
            color=color,
            edgecolor="white",
            linewidth=0.45,
            label=facade,
            zorder=8,
        )

    exterior = geom.exterior_surfaces(building_surfaces)
    x_min, x_max, y_min, y_max, *_ = geom.bounds(exterior)
    ax.set_xlim(x_min - 14, x_max + 14)
    ax.set_ylim(y_min - 12, y_max + 15)
    ax.set_aspect("equal", adjustable="box")
    ax.axis("off")
    if show_title:
        ax.text(
            x_min - 13,
            y_max + 14.3,
            "Ground-floor zones and candidate tree sites",
            fontsize=8.6,
            fontweight="bold",
            ha="left",
            va="bottom",
            color="#111111",
        )
    # Scale bar.
    sx, sy = x_min - 10, y_min - 8.2
    ax.plot([sx, sx + 10], [sy, sy], color="#111111", lw=1.2)
    ax.plot([sx, sx], [sy - 0.6, sy + 0.6], color="#111111", lw=1.0)
    ax.plot([sx + 10, sx + 10], [sy - 0.6, sy + 0.6], color="#111111", lw=1.0)
    ax.text(sx + 5, sy - 1.1, "10 m", fontsize=7.2, ha="center", va="bottom")
    if show_count:
        ax.text(
            x_max + 12.0,
            y_max + 12.0,
            "68 candidate sites\n15 conditioned zones",
            fontsize=7.2,
            ha="right",
            va="bottom",
            color="#333333",
        )


def make_panel() -> None:
    apply_style()
    geom = load_geom_module()
    objects = geom.parse_idf(geom.IDF_PATH)
    building_surfaces, fenestration_surfaces = geom.parse_surfaces(objects)
    candidates = load_candidates()

    fig = plt.figure(figsize=(9.0, 4.35), dpi=260)
    ax3d = fig.add_axes([0.00, 0.02, 0.52, 0.94], projection="3d", computed_zorder=False)
    axplan = fig.add_axes([0.50, 0.10, 0.49, 0.82])
    draw_actual_3d(ax3d, geom, building_surfaces, fenestration_surfaces)
    draw_actual_plan(axplan, geom, building_surfaces, fenestration_surfaces, candidates)

    legend_handles = [
        Line2D([0], [0], marker="o", color="none", markerfacecolor=COL["south"], markeredgecolor="white", markersize=5, label="South"),
        Line2D([0], [0], marker="s", color="none", markerfacecolor=COL["east"], markeredgecolor="white", markersize=5, label="East"),
        Line2D([0], [0], marker="^", color="none", markerfacecolor=COL["west"], markeredgecolor="white", markersize=5, label="West"),
        Line2D([0], [0], marker="D", color="none", markerfacecolor=COL["north"], markeredgecolor="white", markersize=5, label="North"),
        Line2D([0], [0], marker="P", color="none", markerfacecolor=COL["corner"], markeredgecolor="white", markersize=5, label="Corner"),
    ]
    fig.legend(
        handles=legend_handles,
        loc="lower center",
        bbox_to_anchor=(0.745, 0.005),
        ncol=5,
        frameon=False,
        fontsize=7.0,
        columnspacing=0.9,
        handletextpad=0.25,
    )
    save_figure(fig, "actual_model_setup_panel_a_left")
    plt.close(fig)

    compact = plt.figure(figsize=(8.2, 4.35), dpi=260)
    ax3d_c = compact.add_axes([0.00, 0.01, 0.48, 0.98], projection="3d", computed_zorder=False)
    axplan_c = compact.add_axes([0.45, 0.02, 0.55, 0.96])
    draw_actual_3d(ax3d_c, geom, building_surfaces, fenestration_surfaces, show_title=False)
    draw_actual_plan(
        axplan_c,
        geom,
        building_surfaces,
        fenestration_surfaces,
        candidates,
        show_title=False,
        show_count=False,
    )
    save_figure(compact, "actual_model_setup_panel_a_left_compact")
    plt.close(compact)
    crop_white_margins(
        FIG_DIR / "actual_model_setup_panel_a_left_compact.png",
        FIG_DIR / "actual_model_setup_panel_a_left_compact_cropped.png",
        padding=16,
    )


if __name__ == "__main__":
    make_panel()
    print("Saved actual panel-a setup figure to", FIG_DIR)
