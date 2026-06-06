"""Draw compact vector schematics for the vegetation-layout paper.

Outputs
-------
1. overall_method_framework_overview.*:
   A high-level three-stage workflow for the manuscript methods overview.
2. compact_hypergraph_feature_construction.*:
   A lighter hypergraph-method figure for the dedicated hypergraph section.
"""

from __future__ import annotations

import math
import re
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Polygon, Rectangle
from matplotlib.path import Path as MplPath
from matplotlib.patches import PathPatch


PROJECT_ROOT = Path(__file__).resolve().parents[1]
FIG_DIR = PROJECT_ROOT / "outputs" / "figures"
ACTUAL_SETUP_PANEL = FIG_DIR / "actual_model_setup_panel_a_left_compact_cropped.png"

COL = {
    "navy": "#0D3B66",
    "blue": "#5BA6D6",
    "dark_blue": "#1D5F8D",
    "teal": "#1D7A78",
    "green": "#65A84A",
    "pale_green": "#DDEFD8",
    "orange": "#D47A27",
    "gold": "#E5B64F",
    "purple": "#7451A6",
    "pale_purple": "#E8DFF4",
    "red": "#B84A43",
    "gray": "#6C7378",
    "mid_gray": "#C9D1D5",
    "light_gray": "#EEF2F3",
    "very_light": "#F8FAFA",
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
            "font.size": 9.0,
        }
    )


def strip_svg_clipping(svg_path: Path) -> None:
    text = svg_path.read_text(encoding="utf-8")
    text = re.sub(r"\s*<clipPath\b.*?</clipPath>\s*", "\n", text, flags=re.DOTALL)
    text = re.sub(r'\sclip-path="url\([^"]+\)"', "", text)
    text = re.sub(r"\sclip-path='url\([^']+\)'", "", text)
    text = re.sub(r"clip-path:\s*url\([^)]+\);?", "", text)
    svg_path.write_text(text, encoding="utf-8")


def save_figure(fig: plt.Figure, stem: str, dpi: int = 450) -> None:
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
    fig.savefig(base.with_suffix(".svg"), bbox_inches=None, pad_inches=0)
    strip_svg_clipping(base.with_suffix(".svg"))
    fig.savefig(base.with_suffix(".pdf"), bbox_inches=None, pad_inches=0)
    fig.savefig(base.with_suffix(".png"), dpi=dpi, bbox_inches=None, pad_inches=0)


def add_text(
    ax,
    x: float,
    y: float,
    s: str,
    size: float = 9,
    weight: str = "normal",
    color: str = "#111111",
    ha: str = "left",
    va: str = "center",
    rotation: float = 0,
    **kwargs,
):
    return ax.text(
        x,
        y,
        s,
        fontsize=size,
        fontweight=weight,
        color=color,
        ha=ha,
        va=va,
        rotation=rotation,
        linespacing=1.05,
        **kwargs,
    )


def rounded_box(
    ax,
    x: float,
    y: float,
    w: float,
    h: float,
    fc: str = "white",
    ec: str = COL["navy"],
    lw: float = 1.1,
    radius: float = 8,
    alpha: float = 1.0,
    z: int = 1,
):
    patch = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle=f"round,pad=0.015,rounding_size={radius}",
        facecolor=fc,
        edgecolor=ec,
        linewidth=lw,
        alpha=alpha,
        zorder=z,
    )
    ax.add_patch(patch)
    return patch


def arrow(ax, start, end, color=COL["navy"], lw=2.0, ms=16, z=20):
    ax.add_patch(
        FancyArrowPatch(
            start,
            end,
            arrowstyle="-|>",
            mutation_scale=ms,
            linewidth=lw,
            color=color,
            shrinkA=0,
            shrinkB=0,
            zorder=z,
        )
    )


def panel_box(ax, x, y, w, h, letter, title, color):
    rounded_box(ax, x, y, w, h, fc="white", ec=color, lw=1.35, radius=9, z=0)
    rounded_box(ax, x, y, 42, 42, fc=color, ec=color, lw=0, radius=7, z=5)
    add_text(ax, x + 21, y + 22, letter, size=18, weight="bold", color="white", ha="center", zorder=10)
    add_text(ax, x + 62, y + 24, title, size=13.2, weight="bold", color=color)


def candidate(ax, x, y, selected=False, r=4.2, fc=None):
    if fc is None:
        fc = COL["green"] if selected else "white"
    ec = COL["green"] if selected else "#81878A"
    ax.add_patch(Circle((x, y), r, facecolor=fc, edgecolor=ec, lw=0.9, zorder=7))


def tree_icon(ax, x, y, s=1.0, color="#A9D39E", edge="#347D43"):
    ax.plot([x, x], [y + 14 * s, y + 42 * s], color="#80522E", lw=2 * s, zorder=6)
    ax.add_patch(Circle((x, y + 8 * s), 16 * s, facecolor=color, edgecolor=edge, lw=1.0, zorder=7))
    ax.add_patch(Circle((x - 8 * s, y + 15 * s), 12 * s, facecolor=color, edgecolor=edge, lw=0.8, zorder=7))
    ax.add_patch(Circle((x + 9 * s, y + 16 * s), 12 * s, facecolor=color, edgecolor=edge, lw=0.8, zorder=7))


def building_icon(ax, x, y, s=1.0, show_candidates=True):
    front = np.array([[0, 58], [116, 124], [116, 235], [0, 170]]) * s + [x, y]
    side = np.array([[116, 124], [260, 64], [260, 174], [116, 235]]) * s + [x, y]
    top = np.array([[0, 58], [132, 0], [260, 64], [116, 124]]) * s + [x, y]
    ax.add_patch(Polygon(front, closed=True, fc="#E8EFF1", ec="#222222", lw=1.0, zorder=4))
    ax.add_patch(Polygon(side, closed=True, fc="#DDE8EA", ec="#222222", lw=1.0, zorder=4))
    ax.add_patch(Polygon(top, closed=True, fc="#F4F4F4", ec="#222222", lw=1.0, zorder=5))
    for floor in range(3):
        yy = y + (92 + floor * 33) * s
        for i in range(6):
            xx = x + (16 + i * 16) * s
            ax.add_patch(Rectangle((xx, yy), 8 * s, 22 * s, fc=COL["blue"], ec=COL["dark_blue"], lw=0.45, zorder=6))
        for i in range(6):
            xx = x + (134 + i * 20) * s
            ax.add_patch(
                Polygon(
                    np.array([[xx, yy + 4 * s], [xx + 9 * s, yy], [xx + 9 * s, yy + 22 * s], [xx, yy + 26 * s]]),
                    closed=True,
                    fc=COL["blue"],
                    ec=COL["dark_blue"],
                    lw=0.45,
                    zorder=6,
                )
            )
    # Roof equipment.
    ax.add_patch(Polygon(np.array([[128, 28], [150, 20], [168, 30], [145, 40]]) * s + [x, y], closed=True, fc="#C9D1D5", ec="#777", lw=0.5, zorder=6))
    if show_candidates:
        for i in range(9):
            candidate(ax, x - 38 * s + i * 20 * s, y + 220 * s + i * 2.2 * s, selected=i in (3, 5), r=4.0 * s)
        for i in range(8):
            candidate(ax, x + 86 * s + i * 23 * s, y + 246 * s - i * 6 * s, selected=i in (3, 6), r=4.0 * s)
        for i in range(7):
            candidate(ax, x + 278 * s + i * 8 * s, y + 92 * s + i * 22 * s, selected=i in (2, 5), r=4.0 * s)
        for i in range(6):
            candidate(ax, x - 40 * s + i * 19 * s, y + 164 * s - i * 16 * s, selected=False, r=4.0 * s)


def building_icon_detailed(ax, x, y, s=1.0):
    """A denser isometric office icon for the framework overview panel."""
    top = np.array([[0, 70], [170, 0], [320, 72], [140, 150]]) * s + [x, y]
    front = np.array([[0, 70], [140, 150], [140, 300], [0, 218]]) * s + [x, y]
    right = np.array([[140, 150], [320, 72], [320, 222], [140, 300]]) * s + [x, y]
    ax.add_patch(Polygon(front, closed=True, facecolor="#E8EFF1", edgecolor="#222222", lw=1.15, zorder=3))
    ax.add_patch(Polygon(right, closed=True, facecolor="#D9E5E8", edgecolor="#222222", lw=1.15, zorder=3))
    ax.add_patch(Polygon(top, closed=True, facecolor="#F3F3F3", edgecolor="#222222", lw=1.15, zorder=4))
    ax.add_patch(Polygon(np.array([[145, 45], [172, 35], [195, 47], [166, 60]]) * s + [x, y], closed=True, facecolor="#BCC5C8", edgecolor="#777", lw=0.7, zorder=5))
    ax.add_patch(Polygon(np.array([[145, 45], [166, 60], [166, 78], [145, 63]]) * s + [x, y], closed=True, facecolor="#AEB8BB", edgecolor="#777", lw=0.7, zorder=5))
    ax.add_patch(Polygon(np.array([[166, 60], [195, 47], [195, 65], [166, 78]]) * s + [x, y], closed=True, facecolor="#C8D0D2", edgecolor="#777", lw=0.7, zorder=5))
    for floor in range(3):
        yy = y + (102 + floor * 45) * s
        for i in range(7):
            xx = x + (20 + i * 16) * s
            ax.add_patch(Rectangle((xx, yy), 8 * s, 30 * s, facecolor=COL["blue"], edgecolor=COL["dark_blue"], lw=0.5, zorder=6))
        for i in range(6):
            xx = x + (160 + i * 24) * s
            ax.add_patch(
                Polygon(
                    np.array([[xx, yy + 8 * s], [xx + 10 * s, yy + 3 * s], [xx + 10 * s, yy + 33 * s], [xx, yy + 38 * s]]),
                    closed=True,
                    facecolor=COL["blue"],
                    edgecolor=COL["dark_blue"],
                    lw=0.5,
                    zorder=6,
                )
            )
    for i in range(9):
        candidate(ax, x - 42 * s + i * 18 * s, y + 330 * s - i * 2 * s, selected=i in (2, 4), r=4.3 * s)
    for i in range(9):
        candidate(ax, x + 100 * s + i * 25 * s, y + 342 * s - i * 12 * s, selected=i in (4, 6), r=4.3 * s)
    for i in range(7):
        candidate(ax, x + 330 * s + i * 11 * s, y + 105 * s + i * 22 * s, selected=i in (1, 4), r=4.3 * s)
    for i in range(7):
        candidate(ax, x - 50 * s + i * 18 * s, y + 265 * s - i * 15 * s, selected=False, r=4.3 * s)
    add_text(ax, x - 50 * s, y + 118 * s, "N", size=7.0)
    arrow(ax, (x - 43 * s, y + 145 * s), (x - 70 * s, y + 118 * s), color="black", lw=1.1, ms=9)
    add_text(ax, x - 74 * s, y + 250 * s, "West\nfacade", size=6.4, ha="right")
    add_text(ax, x + 312 * s, y + 115 * s, "North\nfacade", size=6.4)
    add_text(ax, x - 52 * s, y + 335 * s, "South\nfacade", size=6.4, ha="right")
    add_text(ax, x + 340 * s, y + 300 * s, "East\nfacade", size=6.4)


def zone_summary(ax, x, y, w=156, h=158):
    rounded_box(ax, x, y, w, h, fc="white", ec="#444444", lw=0.9, radius=5)
    add_text(ax, x + w / 2, y + 17, "15 conditioned zones", size=8.4, weight="bold", ha="center")
    add_text(ax, x + w / 2, y + 34, "3 floors x (4 perimeter + 1 core)", size=6.6, color=COL["gray"], ha="center")
    gx, gy = x + 18, y + 53
    floor_h, floor_w = 26, 120
    labels = ["F1", "F2", "F3"]
    for f in range(3):
        yy = gy + f * 30
        ax.add_patch(Rectangle((gx, yy), floor_w, floor_h, fc="#F8FAFA", ec="#777777", lw=0.7))
        for k in range(4):
            ax.add_patch(Rectangle((gx + k * 22, yy), 22, floor_h, fc="#D7EDF8", ec="#777777", lw=0.55))
        ax.add_patch(Rectangle((gx + 91, yy), 29, floor_h, fc="#F7E9D2", ec="#777777", lw=0.55))
        add_text(ax, gx - 8, yy + floor_h / 2, labels[f], size=6.7, ha="right", color=COL["gray"])
    add_text(ax, x + w / 2, y + h - 20, "12 perimeter zones + 3 core zones", size=7.0, color="#333333", ha="center")


def layout_thumb(ax, x, y, title, n, selected_idx, color=COL["green"]):
    add_text(ax, x + 50, y, title, size=9.2, weight="bold", color=color, ha="center")
    add_text(ax, x + 50, y + 18, f"N = {n}", size=8.2, color=color, ha="center")
    ax.add_patch(Rectangle((x + 32, y + 52), 36, 54, fc="#F2F2F2", ec="#555555", lw=0.8, zorder=5))
    pts = []
    for i in range(6):
        pts.append((x + 12 + i * 16, y + 38))
        pts.append((x + 12 + i * 16, y + 120))
    for i in range(4):
        pts.append((x + 10, y + 50 + i * 18))
        pts.append((x + 90, y + 50 + i * 18))
    for idx, (px, py) in enumerate(pts):
        candidate(ax, px, py, selected=idx in selected_idx, r=3.6, fc=color if idx in selected_idx else "white")


def ray_trace_icon(ax, x, y, w=388, h=170):
    # Sun.
    ax.add_patch(Circle((x + 42, y + 34), 18, fc="#F9C44D", ec=COL["orange"], lw=1.2, zorder=6))
    for a in np.linspace(0, 2 * math.pi, 12, endpoint=False):
        ax.plot([x + 42 + 25 * math.cos(a), x + 42 + 35 * math.cos(a)], [y + 34 + 25 * math.sin(a), y + 34 + 35 * math.sin(a)], color=COL["orange"], lw=1.0, zorder=6)
    # Facade.
    ax.add_patch(Polygon(np.array([[78, 72], [150, 42], [150, 136], [78, 162]]) + [x, y], closed=True, fc="#E8EFF1", ec="#333333", lw=0.9, zorder=3))
    for i in range(3):
        ax.add_patch(Polygon(np.array([[94, 84 + i * 28], [134, 70 + i * 28], [134, 88 + i * 28], [94, 103 + i * 28]]) + [x, y], closed=True, fc=COL["blue"], ec=COL["dark_blue"], lw=0.5, zorder=4))
    # Trees and rays.
    tree_x = [198, 250, 302]
    for tx in tree_x:
        tree_icon(ax, x + tx, y + 106, s=0.86)
    for end in [(x + 112, y + 93), (x + 118, y + 121), (x + 125, y + 150)]:
        ax.plot([x + 42, end[0]], [y + 34, end[1]], color=COL["orange"], lw=1.15, ls=(0, (4, 3)), zorder=2)
    for tx in tree_x:
        ax.plot([x + 42, x + tx], [y + 34, y + 106], color=COL["orange"], lw=1.0, ls=(0, (4, 3)), zorder=2)
        ax.plot([x + tx, x + 340], [y + 106, y + 118], color=COL["orange"], lw=1.0, ls=(0, (4, 3)), zorder=2)
    ax.add_patch(Circle((x + 340, y + 118), 3.6, fc="#C53A2B", ec="none", zorder=9))
    for i, lab in enumerate(["one tree\nn = 1", "two trees\nn = 2", "multiple trees\nn >= 3"]):
        add_text(ax, x + 200 + i * 52, y + 42, lab, size=6.0, ha="center")
    # Sample grid.
    rounded_box(ax, x + 314, y + 42, 78, 120, fc="white", ec="#555555", lw=0.8, radius=5)
    add_text(ax, x + 353, y + 58, "Window sample\npoints", size=6.8, ha="center")
    for i in range(4):
        for j in range(4):
            ax.add_patch(Circle((x + 332 + i * 14, y + 84 + j * 16), 2.1, fc=COL["navy"], ec="none", zorder=7))
    rounded_box(ax, x + 112, y + h - 28, 254, 28, fc="white", ec="#333333", lw=0.8, radius=6)
    add_text(ax, x + 239, y + h - 14, "Blocked fraction = 1 - tau^n", size=9.2, weight="bold", ha="center")


def feature_card(ax, x, y, title, color, icon="matrix"):
    rounded_box(ax, x, y, 126, 128, fc="white", ec="#555555", lw=0.8, radius=8)
    add_text(ax, x + 63, y + 20, title, size=8.5, ha="center", color=color, weight="bold")
    if icon == "building":
        building_icon(ax, x + 32, y + 45, s=0.25, show_candidates=False)
    elif icon == "trees":
        for i, sc in enumerate([0.55, 0.72, 0.9]):
            tree_icon(ax, x + 45 + i * 22, y + 76, s=sc)
    else:
        cols = [color, "#EAF0F2"]
        for r in range(3):
            for c in range(5):
                ax.add_patch(Rectangle((x + 25 + c * 13, y + 55 + r * 13), 13, 13, fc=cols[(r + c) % 2], ec="white", lw=0.4))
        ax.add_patch(Rectangle((x + 25, y + 55), 65, 39, fc="none", ec="#777777", lw=0.6))
    for i in range(7):
        ax.add_patch(Rectangle((x + 18 + i * 13, y + 106), 12, 13, fc=mpl.colors.to_rgba(color, 0.28 + 0.06 * (i % 2)), ec="white", lw=0.35))


def hypergraph_mini(ax, x, y, w=560, h=186):
    cols = [
        ("Trees", COL["green"], "circle"),
        ("Windows/\nfacades", COL["dark_blue"], "square"),
        ("Zones", COL["purple"], "diamond"),
        ("Time groups", COL["orange"], "circle"),
    ]
    node_labels = [
        ["tree_1", "tree_2", "tree_i", "..."],
        ["window_j", "facade_k", "window_s", "..."],
        ["zone_m", "zone_p", "core", "..."],
        ["annual", "cooling", "peak", "heating"],
    ]
    xs = [x + 60, x + 194, x + 338, x + 480]
    selected = []
    for i, (title, color, shape) in enumerate(cols):
        rounded_box(ax, xs[i] - 42, y + 28, 96, 126, fc="white", ec=color, lw=0.9, radius=7)
        add_text(ax, xs[i] + 6, y + 16, title, size=8.2, weight="bold", color=color, ha="center")
        for j in range(4):
            yy = y + 52 + j * 30
            if shape == "square":
                ax.add_patch(Rectangle((xs[i] - 8, yy - 8), 16, 16, fc=color if j == 2 else "#DCEBF4", ec=color, lw=0.9, zorder=8))
            elif shape == "diamond":
                d = np.array([[xs[i], yy - 10], [xs[i] + 10, yy], [xs[i], yy + 10], [xs[i] - 10, yy]])
                ax.add_patch(Polygon(d, closed=True, fc=color if j == 2 else COL["pale_purple"], ec=color, lw=0.9, zorder=8))
            else:
                ax.add_patch(Circle((xs[i], yy), 8.5, fc=color if j == 2 else "white", ec=color, lw=1.0, zorder=8))
            add_text(ax, xs[i] + 17, yy, node_labels[i][j], size=5.8, color="#333333")
            if j == 2:
                selected.append((xs[i], yy))
    for p0, p1 in zip(selected[:-1], selected[1:]):
        ax.add_patch(
            FancyArrowPatch(
                p0,
                p1,
                arrowstyle="-",
                connectionstyle="arc3,rad=0.08",
                lw=3.0,
                color=COL["dark_blue"],
                alpha=0.36,
                zorder=4,
            )
        )
        ax.add_patch(
            FancyArrowPatch(
                p0,
                p1,
                arrowstyle="-",
                connectionstyle="arc3,rad=0.08",
                lw=1.0,
                color=COL["dark_blue"],
                alpha=0.9,
                zorder=4,
            )
        )
    rounded_box(ax, x + 30, y + h - 32, w - 60, 28, fc="white", ec=COL["dark_blue"], lw=0.8, radius=6)
    add_text(ax, x + w / 2, y + h - 18, "One hyperedge connects tree, window/facade, zone and time", size=8.6, ha="center", color=COL["navy"])


def matrix_icon(ax, x, y, w=120, h=108, groups=None):
    if groups is None:
        groups = [COL["green"], COL["blue"], COL["purple"], COL["teal"]]
    ncols, nrows = 10, 7
    cw, ch = w / ncols, h / nrows
    for c in range(ncols):
        group = groups[min(len(groups) - 1, c // 3)]
        for r in range(nrows):
            ax.add_patch(Rectangle((x + c * cw, y + r * ch), cw, ch, fc=mpl.colors.to_rgba(group, 0.25 + 0.08 * ((r + c) % 2)), ec="white", lw=0.35))
    ax.add_patch(Rectangle((x, y), w, h, fc="none", ec="#555555", lw=0.8))


def model_icon(ax, x, y):
    rounded_box(ax, x, y, 112, 86, fc="white", ec="#555555", lw=0.8, radius=8)
    add_text(ax, x + 56, y + 18, "LightGBM", size=9.2, weight="bold", ha="center")
    tri = [
        (COL["red"], [(x + 38, y + 32), (x + 74, y + 32), (x + 38, y + 62)]),
        (COL["blue"], [(x + 38, y + 62), (x + 74, y + 32), (x + 74, y + 48)]),
        (COL["green"], [(x + 38, y + 62), (x + 74, y + 48), (x + 74, y + 68)]),
        (COL["gold"], [(x + 38, y + 62), (x + 74, y + 68), (x + 38, y + 74)]),
    ]
    for color, pts in tri:
        ax.add_patch(Polygon(pts, closed=True, fc=color, ec="none"))


def outputs_icon(ax, x, y):
    labels = [
        ("Annual cooling", COL["dark_blue"]),
        ("Annual heating", COL["orange"]),
        ("Total HVAC", COL["green"]),
        ("Peak cooling", COL["purple"]),
    ]
    add_text(ax, x + 92, y - 12, "Predicted outputs", size=9.0, ha="center")
    for i, (lab, color) in enumerate(labels):
        rounded_box(ax, x, y + i * 35, 184, 26, fc=mpl.colors.to_rgba(color, 0.08), ec=color, lw=0.9, radius=6)
        add_text(ax, x + 92, y + i * 35 + 13, lab, size=8.2, ha="center")


def pareto_icon(ax, x, y):
    ax.plot([x, x, x + 110], [y + 100, y, y + 100], color="#111111", lw=1.0)
    pts = np.array([[18, 72], [34, 55], [52, 42], [72, 32], [96, 24]]) + [x, y]
    ax.plot(pts[:, 0], pts[:, 1], color=COL["navy"], lw=1.5)
    for px, py in pts:
        ax.add_patch(Circle((px, py), 4.2, fc=COL["navy"], ec="white", lw=0.5))
    for px, py in np.array([[24, 88], [48, 78], [72, 62], [92, 51]]) + [x, y]:
        ax.add_patch(Circle((px, py), 3.5, fc="#A8AEB2", ec="white", lw=0.4))
    add_text(ax, x + 58, y - 14, "Pareto\nscreening", size=8.5, ha="center")


def paper_icon(ax, x, y):
    ax.add_patch(Rectangle((x, y), 90, 106, fc="white", ec="#777777", lw=0.9))
    ax.add_patch(Polygon([(x + 66, y), (x + 90, y + 24), (x + 66, y + 24)], fc="#EFEFEF", ec="#777777", lw=0.8))
    for i in range(3):
        ax.add_patch(Rectangle((x + 22 + i * 22, y + 52), 14, 14, fc=COL["pale_green"], ec=COL["green"], lw=0.8))
    add_text(ax, x + 45, y - 14, "Select\nrepresentative", size=8.5, ha="center")


def energyplus_icon(ax, x, y):
    add_text(ax, x + 54, y + 48, "E+", size=35, weight="bold", color=COL["red"], ha="center")
    ax.add_patch(Circle((x + 54, y + 48), 45, fc="none", ec=COL["green"], lw=2.0))
    add_text(ax, x + 54, y - 14, "EnergyPlus\nre-simulation", size=8.5, ha="center")


def optimal_icon(ax, x, y):
    rounded_box(ax, x, y, 132, 110, fc="#F7FBF7", ec=COL["green"], lw=1.0, radius=8)
    ax.add_patch(Circle((x + 42, y + 42), 27, fc="none", ec=COL["green"], lw=2.2))
    ax.plot([x + 29, x + 39, x + 58], [y + 43, y + 55, y + 28], color=COL["green"], lw=3)
    building_icon(ax, x + 68, y + 42, s=0.22, show_candidates=False)
    tree_icon(ax, x + 102, y + 78, s=0.45)
    add_text(ax, x + 66, y - 14, "Optimal vegetation\nlayouts", size=8.5, weight="bold", color=COL["green"], ha="center")


def draw_overall_framework() -> plt.Figure:
    apply_style()
    W, H = 1700, 1220
    fig = plt.figure(figsize=(W / 100, H / 100))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, W)
    ax.set_ylim(H, 0)
    ax.axis("off")

    add_text(ax, W / 2, 36, "Dynamic hypergraph framework for vegetation-layout optimization around buildings", size=22, weight="bold", ha="center")

    # Panel a.
    panel_box(ax, 14, 68, W - 28, 430, "a", "Building setup, example layouts and annual-smoothed ray tracing", COL["navy"])
    actual_panel_used = ACTUAL_SETUP_PANEL.exists()
    if ACTUAL_SETUP_PANEL.exists():
        img = plt.imread(ACTUAL_SETUP_PANEL)
        ax.imshow(img, extent=(36, 656, 462, 106), origin="upper", zorder=2)
    else:
        building_icon_detailed(ax, 112, 130, s=0.78)
        zone_summary(ax, 430, 148, w=188, h=164)
    ax.plot([666, 666], [92, 470], color=COL["mid_gray"], lw=1.2)
    ax.plot([1210, 1210], [92, 470], color=COL["mid_gray"], lw=1.2)
    # Fallback legend only applies to the hand-drawn schematic.
    if not actual_panel_used:
        rounded_box(ax, 58, 420, 326, 46, fc="white", ec="#555555", lw=0.7, radius=6)
        candidate(ax, 86, 443, selected=True, r=6)
        add_text(ax, 106, 443, "Selected layout site", size=8.4)
        candidate(ax, 242, 443, selected=False, r=6)
        add_text(ax, 262, 443, "Candidate site", size=8.4)

    arrow(ax, (674, 278), (705, 278), color=COL["navy"], lw=3.0, ms=24)
    layout_thumb(ax, 710, 143, "Sparse", 4, {4, 7, 12, 17}, color=COL["teal"])
    layout_thumb(ax, 865, 143, "Balanced", 12, {1, 3, 5, 8, 10, 12, 13, 15, 16, 18, 20, 21}, color=COL["navy"])
    layout_thumb(ax, 1020, 143, "Corner-enhanced", 16, {0, 1, 5, 6, 8, 9, 10, 12, 13, 16, 17, 18, 19, 20, 21, 22}, color=COL["orange"])
    add_text(ax, 892, 115, "Example vegetation layouts", size=11.2, weight="bold", color=COL["navy"], ha="center")

    arrow(ax, (1168, 278), (1212, 278), color=COL["navy"], lw=3.0, ms=24)
    add_text(ax, 1410, 112, "Annual-smoothed ray tracing", size=11.2, weight="bold", color=COL["navy"], ha="center")
    ray_trace_icon(ax, 1218, 140, w=390, h=238)

    # Panel b.
    panel_box(ax, 14, 518, W - 28, 330, "b", "Dynamic hypergraph representation and feature construction", COL["teal"])
    hypergraph_mini(ax, 55, 574, w=620, h=230)
    arrow(ax, (735, 682), (805, 682), color="#8B8B8B", lw=3.0, ms=25)
    add_text(ax, 1135, 584, "Feature aggregation", size=11.5, weight="bold", color=COL["teal"], ha="center")
    feature_card(ax, 892, 618, "Whole-building\nsolar blocking", COL["green"], icon="building")
    feature_card(ax, 1062, 618, "Facade/window\nsolar blocking", COL["dark_blue"], icon="matrix")
    feature_card(ax, 1232, 618, "Zone-linked\nsolar blocking", COL["purple"], icon="matrix")
    feature_card(ax, 1402, 618, "Layout geometry\ndescriptors", COL["teal"], icon="trees")

    # Panel c.
    panel_box(ax, 14, 868, W - 28, 330, "c", "Surrogate modeling and optimization", COL["purple"])
    add_text(ax, 86, 938, "M7 feature matrix", size=9.4, color="#222222")
    matrix_icon(ax, 58, 966, w=158, h=120)
    arrow(ax, (250, 1028), (310, 1028), color="#777777", lw=3.0, ms=22)
    model_icon(ax, 330, 984)
    arrow(ax, (462, 1028), (522, 1028), color="#777777", lw=3.0, ms=22)
    outputs_icon(ax, 540, 970)
    arrow(ax, (754, 1028), (812, 1028), color="#777777", lw=3.0, ms=22)
    pareto_icon(ax, 830, 980)
    arrow(ax, (965, 1028), (1025, 1028), color="#777777", lw=3.0, ms=22)
    paper_icon(ax, 1045, 982)
    arrow(ax, (1165, 1028), (1228, 1028), color="#777777", lw=3.0, ms=22)
    energyplus_icon(ax, 1248, 986)
    arrow(ax, (1366, 1028), (1428, 1028), color="#777777", lw=3.0, ms=22)
    optimal_icon(ax, 1458, 982)

    return fig


def tensor_stack(ax, x, y):
    colors = ["#DDEFD8", "#CFE3F2", "#E8DFF4", "#F7E5C8"]
    for layer, color in enumerate(colors):
        dx, dy = layer * 12, -layer * 8
        ax.add_patch(Rectangle((x + dx, y + dy), 92, 72, fc=color, ec=COL["gray"], lw=0.7, zorder=3 + layer))
        for r in range(4):
            for c in range(6):
                alpha = 0.55 + 0.18 * ((r + c + layer) % 2)
                ax.add_patch(Rectangle((x + dx + c * 15, y + dy + r * 17), 15, 17, fc=mpl.colors.to_rgba(color, alpha), ec="white", lw=0.35, zorder=4 + layer))


def draw_compact_hypergraph() -> plt.Figure:
    apply_style()
    W, H = 1550, 760
    fig = plt.figure(figsize=(W / 100, H / 100))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, W)
    ax.set_ylim(H, 0)
    ax.axis("off")

    add_text(ax, W / 2, 38, "Dynamic hypergraph feature construction", size=21, weight="bold", ha="center")
    add_text(ax, W / 2, 68, "Ray-traced tree-window/facade-zone-time weights are summarized into interpretable surrogate features.", size=10, color=COL["gray"], ha="center")

    rounded_box(ax, 34, 112, 610, 426, fc="#FBFDFD", ec=COL["teal"], lw=1.25, radius=10)
    add_text(ax, 58, 140, "High-order interaction graph", size=13, weight="bold", color=COL["teal"])
    hypergraph_mini(ax, 70, 170, w=545, h=230)
    rounded_box(ax, 82, 430, 500, 64, fc="#FFFDF7", ec=COL["orange"], lw=0.9, radius=7)
    add_text(ax, 104, 452, "Hyperedge weight", size=9.4, weight="bold", color=COL["orange"])
    add_text(ax, 104, 476, "w_ijmg = ray-traced solar blocking for one tree-window/facade-zone-time relation", size=8.0, color="#222222")

    arrow(ax, (644, 320), (714, 320), color=COL["navy"], lw=3.0, ms=24)

    rounded_box(ax, 714, 112, 352, 426, fc="#FBFCFD", ec=COL["navy"], lw=1.25, radius=10)
    add_text(ax, 738, 140, "Weight tensor", size=13, weight="bold", color=COL["navy"])
    add_text(ax, 738, 166, "W[tree, window/facade, zone, time]", size=9.5, color="#222222")
    tensor_stack(ax, 810, 220)
    rounded_box(ax, 758, 400, 260, 54, fc="white", ec=COL["orange"], lw=0.9, radius=7)
    add_text(ax, 888, 421, "Blocked fraction = 1 - tau^n", size=9.4, weight="bold", ha="center")
    add_text(ax, 888, 443, "n = intersected tree canopies", size=7.8, color=COL["gray"], ha="center")

    arrow(ax, (1066, 320), (1128, 320), color=COL["navy"], lw=3.0, ms=24)

    rounded_box(ax, 1128, 112, 338, 426, fc="#FBFDFD", ec=COL["teal"], lw=1.25, radius=10)
    add_text(ax, 1152, 140, "Feature aggregation", size=13, weight="bold", color=COL["teal"])
    agg = [
        ("Whole-building", COL["green"], "sum over all shaded windows"),
        ("Facade/window", COL["dark_blue"], "facade x time group"),
        ("Zone-linked", COL["purple"], "zone x time group"),
        ("Layout descriptors", COL["teal"], "tree count, centroid, entropy"),
    ]
    for i, (title, color, note) in enumerate(agg):
        yy = 178 + i * 78
        rounded_box(ax, 1162, yy, 270, 55, fc="white", ec=color, lw=1.0, radius=7)
        add_text(ax, 1180, yy + 18, title, size=9.2, weight="bold", color=color)
        add_text(ax, 1180, yy + 38, note, size=7.6, color="#333333")
        for k in range(7):
            ax.add_patch(Rectangle((1364 + k * 8, yy + 18), 7, 22, fc=mpl.colors.to_rgba(color, 0.22 + 0.07 * (k % 2)), ec="white", lw=0.3))

    # Final feature vector at bottom.
    rounded_box(ax, 250, 600, 900, 92, fc="white", ec=COL["navy"], lw=1.1, radius=9)
    add_text(ax, 284, 626, "Surrogate feature matrix", size=12.5, weight="bold", color=COL["navy"])
    add_text(ax, 284, 652, "X = [building shading | facade/window shading | zone-linked shading | layout descriptors]", size=8.8)
    x0, y0 = 310, 670
    specs = [(COL["green"], 10), (COL["blue"], 26), (COL["purple"], 24), (COL["teal"], 14)]
    cur = x0
    for color, n in specs:
        for i in range(n):
            ax.add_patch(Rectangle((cur, y0), 10, 20, fc=mpl.colors.to_rgba(color, 0.22 + 0.08 * (i % 2)), ec="white", lw=0.25))
            cur += 10
    ax.add_patch(Rectangle((x0, y0), cur - x0, 20, fc="none", ec="#777777", lw=0.7))
    path = MplPath([(1297, 538), (1297, 592), (980, 592), (980, 600)], [MplPath.MOVETO, MplPath.CURVE3, MplPath.CURVE3, MplPath.LINETO])
    ax.add_patch(PathPatch(path, fc="none", ec=COL["teal"], lw=2.0, alpha=0.65))
    arrow(ax, (980, 592), (980, 600), color=COL["teal"], lw=2.0, ms=16)

    return fig


def main() -> None:
    fig1 = draw_overall_framework()
    save_figure(fig1, "overall_method_framework_overview")
    plt.close(fig1)

    fig2 = draw_compact_hypergraph()
    save_figure(fig2, "compact_hypergraph_feature_construction")
    plt.close(fig2)

    print("Saved method overview and compact hypergraph figures to", FIG_DIR)


if __name__ == "__main__":
    main()
