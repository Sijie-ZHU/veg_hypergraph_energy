"""Draw a vector framework diagram for the vegetation-layout study.

The output is a fully redrawn schematic version of the raster reference figure:
all panels, labels, arrows, icons, matrices and formulas are matplotlib vector
objects/text, exported to SVG/PDF/TIFF/PNG.
"""

from __future__ import annotations

import math
import re
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import (
    Arc,
    Circle,
    Ellipse,
    FancyArrowPatch,
    FancyBboxPatch,
    Polygon,
    Rectangle,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]
FIG_DIR = PROJECT_ROOT / "outputs" / "figures"

W, H = 1491, 1055

COL = {
    "navy": "#0D3B66",
    "blue": "#5BA6D6",
    "dark_blue": "#1D5F8D",
    "teal": "#1D7A78",
    "green": "#65A84A",
    "light_green": "#DDEFD8",
    "orange": "#D47A27",
    "gold": "#F0B23C",
    "red": "#B83B2D",
    "purple": "#7451A6",
    "pale_purple": "#E7DDF3",
    "gray": "#777777",
    "light_gray": "#EEF2F3",
    "mid_gray": "#C9D1D5",
    "panel": "#FFFFFF",
}


def apply_style() -> None:
    mpl.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "DejaVu Sans", "Liberation Sans"],
            "svg.fonttype": "none",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "font.size": 8.2,
            "figure.facecolor": "white",
            "savefig.facecolor": "white",
            "axes.linewidth": 0.8,
        }
    )


def save_figure(fig: plt.Figure, stem: str) -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    base = FIG_DIR / stem
    fig.savefig(base.with_suffix(".svg"), bbox_inches="tight", pad_inches=0.02)
    fig.savefig(base.with_suffix(".pdf"), bbox_inches="tight", pad_inches=0.02)
    fig.savefig(base.with_suffix(".png"), dpi=450, bbox_inches="tight", pad_inches=0.02)
    fig.savefig(base.with_suffix(".tiff"), dpi=600, bbox_inches="tight", pad_inches=0.02)


def strip_svg_clipping(svg_path: Path) -> None:
    """Remove matplotlib clip-path wrappers that become clipping masks in AI."""
    text = svg_path.read_text(encoding="utf-8")
    text = re.sub(r"\s*<clipPath\b.*?</clipPath>\s*", "\n", text, flags=re.DOTALL)
    text = re.sub(r'\sclip-path="url\([^"]+\)"', "", text)
    text = re.sub(r"\sclip-path='url\([^']+\)'", "", text)
    text = re.sub(r"clip-path:\s*url\([^)]+\);?", "", text)
    svg_path.write_text(text, encoding="utf-8")


def save_ai_friendly_figure(fig: plt.Figure, stem: str) -> None:
    """Export a canvas-fixed SVG/PDF with clipping disabled for Illustrator."""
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

    # Keep a fixed canvas. bbox_inches='tight' often creates extra clipping groups
    # that Illustrator imports as nested clipping masks.
    fig.savefig(base.with_suffix(".svg"), bbox_inches=None, pad_inches=0)
    strip_svg_clipping(base.with_suffix(".svg"))
    fig.savefig(base.with_suffix(".pdf"), bbox_inches=None, pad_inches=0)
    fig.savefig(base.with_suffix(".png"), dpi=300, bbox_inches=None, pad_inches=0)


def add_text(
    ax,
    x,
    y,
    text,
    size=8,
    weight="normal",
    color="#111111",
    ha="left",
    va="center",
    rotation=0,
    **kwargs,
):
    return ax.text(
        x,
        y,
        text,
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
    x,
    y,
    w,
    h,
    fc="white",
    ec=None,
    lw=1.2,
    radius=6,
    alpha=1.0,
    z=1,
):
    patch = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle=f"round,pad=0.012,rounding_size={radius}",
        linewidth=lw,
        edgecolor=ec or COL["navy"],
        facecolor=fc,
        alpha=alpha,
        zorder=z,
    )
    ax.add_patch(patch)
    return patch


def add_panel(ax, x, y, w, h, letter, title, title_color=None):
    rounded_box(ax, x, y, w, h, fc="white", ec=COL["navy"], lw=1.35, radius=6, z=0)
    ax.add_patch(Rectangle((x, y), 38, 38, facecolor=COL["navy"], edgecolor=COL["navy"], zorder=3))
    add_text(ax, x + 19, y + 19, letter, size=20, weight="bold", color="white", ha="center")
    add_text(
        ax,
        x + 54,
        y + 21,
        title,
        size=10.0,
        weight="bold",
        color=title_color or COL["navy"],
        va="center",
    )


def arrow(ax, start, end, color=COL["navy"], lw=2.4, mutation_scale=18, style="-|>"):
    ax.add_patch(
        FancyArrowPatch(
            start,
            end,
            arrowstyle=style,
            mutation_scale=mutation_scale,
            linewidth=lw,
            color=color,
            shrinkA=0,
            shrinkB=0,
            zorder=10,
        )
    )


def small_candidate(ax, x, y, selected=False, r=4.5):
    fc = COL["green"] if selected else "white"
    ec = COL["green"] if selected else "#8B8B8B"
    ax.add_patch(Circle((x, y), r, facecolor=fc, edgecolor=ec, linewidth=1.0, zorder=4))


def draw_tree_icon(ax, x, y, scale=1.0, canopy="#6FB36B", edge="#2E7D44", z=5):
    ax.plot([x, x], [y + 18 * scale, y + 42 * scale], color="#7B4A2A", lw=2.0 * scale, zorder=z)
    ax.add_patch(Circle((x, y + 14 * scale), 18 * scale, facecolor=canopy, edgecolor=edge, lw=1.0, alpha=0.88, zorder=z))
    ax.add_patch(Circle((x - 10 * scale, y + 20 * scale), 14 * scale, facecolor=canopy, edgecolor=edge, lw=0.8, alpha=0.82, zorder=z))
    ax.add_patch(Circle((x + 11 * scale, y + 20 * scale), 14 * scale, facecolor=canopy, edgecolor=edge, lw=0.8, alpha=0.82, zorder=z))
    ax.add_patch(Ellipse((x, y + 44 * scale), 42 * scale, 12 * scale, facecolor="#C9D8B9", edgecolor="none", alpha=0.45, zorder=z - 1))


def draw_simple_building(ax, x, y, s=1.0):
    # Isometric block: top, front, right.
    top = np.array([[0, 70], [170, 0], [320, 72], [140, 150]]) * s + [x, y]
    front = np.array([[0, 70], [140, 150], [140, 300], [0, 218]]) * s + [x, y]
    right = np.array([[140, 150], [320, 72], [320, 222], [140, 300]]) * s + [x, y]
    ax.add_patch(Polygon(front, closed=True, facecolor="#E8EFF1", edgecolor="#222222", lw=1.2, zorder=3))
    ax.add_patch(Polygon(right, closed=True, facecolor="#D9E5E8", edgecolor="#222222", lw=1.2, zorder=3))
    ax.add_patch(Polygon(top, closed=True, facecolor="#F2F2F2", edgecolor="#222222", lw=1.2, zorder=4))
    # Roof equipment.
    ax.add_patch(Polygon(np.array([[145, 45], [172, 35], [195, 47], [166, 60]]) * s + [x, y], closed=True, facecolor="#BCC5C8", edgecolor="#777", lw=0.7, zorder=5))
    ax.add_patch(Polygon(np.array([[145, 45], [166, 60], [166, 78], [145, 63]]) * s + [x, y], closed=True, facecolor="#AEB8BB", edgecolor="#777", lw=0.7, zorder=5))
    ax.add_patch(Polygon(np.array([[166, 60], [195, 47], [195, 65], [166, 78]]) * s + [x, y], closed=True, facecolor="#C8D0D2", edgecolor="#777", lw=0.7, zorder=5))
    # Windows on front and side.
    for floor in range(3):
        yy = y + (102 + floor * 45) * s
        for i in range(7):
            xx = x + (20 + i * 16) * s
            ax.add_patch(Rectangle((xx, yy), 8 * s, 30 * s, facecolor=COL["blue"], edgecolor=COL["dark_blue"], lw=0.5, zorder=6))
        for i in range(6):
            xx = x + (160 + i * 24) * s
            ax.add_patch(Polygon(np.array([[xx, yy + 8 * s], [xx + 10 * s, yy + 3 * s], [xx + 10 * s, yy + 33 * s], [xx, yy + 38 * s]]), closed=True, facecolor=COL["blue"], edgecolor=COL["dark_blue"], lw=0.5, zorder=6))
    # Candidate points around building.
    base = np.array([[0, 238], [140, 318], [320, 240], [320, 222], [140, 300], [0, 218]]) * s + [x, y]
    for i in range(9):
        small_candidate(ax, x - 42 * s + i * 18 * s, y + 330 * s - i * 2 * s, selected=i in (2, 4), r=4.4 * s)
    for i in range(9):
        small_candidate(ax, x + 100 * s + i * 25 * s, y + 342 * s - i * 12 * s, selected=i in (4, 6), r=4.4 * s)
    for i in range(7):
        small_candidate(ax, x + 330 * s + i * 11 * s, y + 105 * s + i * 22 * s, selected=i in (1, 4), r=4.4 * s)
    for i in range(7):
        small_candidate(ax, x - 50 * s + i * 18 * s, y + 265 * s - i * 15 * s, selected=False, r=4.4 * s)
    add_text(ax, x - 50 * s, y + 118 * s, "N", size=7.0)
    arrow(ax, (x - 43 * s, y + 145 * s), (x - 70 * s, y + 118 * s), color="black", lw=1.2, mutation_scale=10)
    add_text(ax, x - 74 * s, y + 250 * s, "West\nfacade", size=6.5, ha="right")
    add_text(ax, x + 312 * s, y + 115 * s, "North\nfacade", size=6.5)
    add_text(ax, x - 52 * s, y + 335 * s, "South\nfacade", size=6.5, ha="right")
    add_text(ax, x + 340 * s, y + 300 * s, "East\nfacade", size=6.5)


def draw_zone_inset(ax, x, y, w=142, h=154):
    rounded_box(ax, x, y, w, h, fc="white", ec="#303030", lw=0.8, radius=4)
    add_text(ax, x + w / 2, y + 15, "15 conditioned thermal zones", size=6.8, weight="bold", ha="center")
    add_text(ax, x + w / 2, y + 29, "3 floors × (4 perimeter + 1 core)", size=5.7, ha="center", color="#444444")
    gx, gy = x + 20, y + 43
    floor_w, floor_h = 100, 26
    gap = 8
    perim_fc = "#D7EDF8"
    core_fc = "#F5E7D6"
    for floor in range(3):
        yy = gy + floor * (floor_h + gap)
        ax.add_patch(Rectangle((gx, yy), floor_w, floor_h, facecolor="#F7FAFB", edgecolor="#333", lw=0.7))
        ax.add_patch(Rectangle((gx, yy), floor_w, 5, facecolor=perim_fc, edgecolor="#333", lw=0.5))
        ax.add_patch(Rectangle((gx, yy + floor_h - 5), floor_w, 5, facecolor=perim_fc, edgecolor="#333", lw=0.5))
        ax.add_patch(Rectangle((gx, yy), 7, floor_h, facecolor=perim_fc, edgecolor="#333", lw=0.5))
        ax.add_patch(Rectangle((gx + floor_w - 7, yy), 7, floor_h, facecolor=perim_fc, edgecolor="#333", lw=0.5))
        ax.add_patch(Rectangle((gx + 30, yy + 7), 40, 12, facecolor=core_fc, edgecolor="#333", lw=0.5))
        add_text(ax, gx - 7, yy + floor_h / 2, f"F{floor + 1}", size=5.6, ha="right")
        add_text(ax, gx + floor_w / 2, yy + floor_h / 2, "Core", size=5.4, weight="bold", ha="center")
    ax.add_patch(Rectangle((x + 18, y + h - 30), 13, 8, facecolor=perim_fc, edgecolor="#333", lw=0.6))
    add_text(ax, x + 36, y + h - 26, "Perimeter zones (12)", size=6.1)
    ax.add_patch(Rectangle((x + 18, y + h - 15), 13, 8, facecolor=core_fc, edgecolor="#333", lw=0.6))
    add_text(ax, x + 36, y + h - 11, "Core zones (3)", size=6.1)


def draw_layout_thumb(ax, cx, cy, selected_ids, title, color, n):
    add_text(ax, cx, cy - 42, title, size=7.8, weight="bold", color=color, ha="center")
    add_text(ax, cx, cy - 24, f"($N$ = {n})", size=7.8, color=color, ha="center")
    ax.add_patch(Rectangle((cx - 35, cy + 14), 70, 70, facecolor="#F2F2F2", edgecolor="#777", lw=0.8))
    ax.add_patch(Rectangle((cx - 7, cy + 42), 14, 14, facecolor="#DADADA", edgecolor="#777", lw=0.5))
    pts = []
    for i in range(8):
        pts.append((cx - 44 + i * 13, cy + 2))
        pts.append((cx - 44 + i * 13, cy + 96))
    for i in range(5):
        pts.append((cx - 47, cy + 18 + i * 15))
        pts.append((cx + 47, cy + 18 + i * 15))
    for j, (px, py) in enumerate(pts):
        small_candidate(ax, px, py, selected=j in selected_ids, r=3.3)


def panel_a(ax, x, y, w, h):
    add_panel(ax, x, y, w, h, "A", "Building model and candidate tree positions")
    draw_simple_building(ax, x + 88, y + 94, s=0.72)
    # Window callout.
    ax.plot([x + 214, x + 350], [y + 150, y + 68], color="#111", lw=0.8, ls="--")
    ax.plot([x + 230, x + 360], [y + 156, y + 75], color="#111", lw=0.8, ls="--")
    add_text(ax, x + 350, y + 72, "discrete\nwindows", size=6.8, weight="bold", ha="center")
    draw_zone_inset(ax, x + w - 146, y + 44, 132, 154)
    rounded_box(ax, x + w - 146, y + 292, 132, 116, fc="white", ec=COL["navy"], lw=0.9, radius=5)
    add_text(ax, x + w - 80, y + 316, "Binary layout vector", size=7.4, weight="bold", ha="center", color=COL["navy"])
    add_text(ax, x + w - 80, y + 356, r"$z_i \in \{0,1\}$", size=11, ha="center")
    add_text(ax, x + w - 80, y + 386, "$N$ = 4, 8, 12, 16\n(number of trees)", size=8.2, ha="center")
    rounded_box(ax, x + 23, y + h - 78, 245, 39, fc="white", ec="#999", lw=0.8, radius=5)
    small_candidate(ax, x + 37, y + h - 58, True, 5)
    add_text(ax, x + 50, y + h - 58, "selected (example)", size=6.6)
    small_candidate(ax, x + 176, y + h - 58, False, 5)
    add_text(ax, x + 189, y + h - 58, "candidate", size=6.6)


def panel_b(ax, x, y, w, h):
    add_panel(ax, x, y, w, h, "B", "Parameterized vegetation layouts")
    add_text(ax, x + w / 2, y + 52, "One layout is sampled from the candidate pool", size=8.0, ha="center")
    draw_layout_thumb(ax, x + 80, y + 125, {2, 9, 16, 24}, "Sparse layout", COL["teal"], 4)
    draw_layout_thumb(ax, x + 205, y + 125, set(range(2, 22, 2)), "Balanced layout", COL["navy"], 12)
    draw_layout_thumb(ax, x + 330, y + 125, {0, 1, 4, 5, 7, 11, 14, 17, 19, 20, 23, 25, 27, 29, 30, 31}, "Corner-enhanced\nlayout", COL["orange"], 16)
    ax.plot([x + 20, x + w - 20], [y + 260, y + 260], color="#666", lw=0.8, ls="--")
    # Orientation pattern.
    add_text(ax, x + 96, y + 282, "Orientation\npattern", size=7.4, weight="bold", color=COL["teal"], ha="center")
    cx, cy = x + 96, y + 338
    ax.add_patch(Circle((cx, cy), 28, facecolor="none", edgecolor="#777", lw=0.8, ls="--"))
    ax.plot([cx - 30, cx + 30], [cy, cy], color="#777", lw=0.7, ls="--")
    ax.plot([cx, cx], [cy - 30, cy + 30], color="#777", lw=0.7, ls="--")
    for lab, dx, dy in [("N", 0, -38), ("S", 0, 40), ("W", -39, 0), ("E", 39, 0)]:
        add_text(ax, cx + dx, cy + dy, lab, size=6.5, ha="center")
    # Distance rings.
    add_text(ax, x + 205, y + 282, "Distance\npattern", size=7.4, weight="bold", color=COL["teal"], ha="center")
    cx, cy = x + 205, y + 338
    for r in [10, 20, 30]:
        ax.add_patch(Circle((cx, cy), r, facecolor="none", edgecolor="#777", lw=0.7, ls="--"))
    ax.add_patch(Circle((cx, cy), 3, facecolor="#333", edgecolor="none"))
    # Tree counts.
    add_text(ax, x + 320, y + 282, "Tree-count\nlevel", size=7.4, weight="bold", color=COL["teal"], ha="center")
    for i, n in enumerate([4, 8, 12, 16]):
        draw_tree_icon(ax, x + 270 + i * 34, y + 335 - i * 6, scale=0.32 + i * 0.05)
        add_text(ax, x + 270 + i * 34, y + 389, str(n), size=6.3, ha="center")
    ax.annotate("", xy=(x + 386, y + 382), xytext=(x + 255, y + 382), arrowprops={"arrowstyle": "->", "lw": 0.8})
    add_text(ax, x + 394, y + 382, "$N$", size=7.0, va="center")
    rounded_box(ax, x + 18, y + h - 55, w - 36, 34, fc="white", ec="#777", lw=0.8, radius=5)
    add_text(ax, x + w / 2, y + h - 38, "1 baseline + 41 typical layouts + 576 stratified random layouts", size=7.5, ha="center")


def panel_c(ax, x, y, w, h):
    add_panel(ax, x, y, w, h, "C", "Annual-smoothed ray tracing")
    # Sun and rays.
    sx, sy = x + 64, y + 52
    ax.add_patch(Circle((sx, sy), 14, facecolor="#FDBA24", edgecolor="#C26A00", lw=1.0))
    for a in np.linspace(0, 2 * np.pi, 12, endpoint=False):
        ax.plot([sx + 19 * np.cos(a), sx + 28 * np.cos(a)], [sy + 19 * np.sin(a), sy + 28 * np.sin(a)], color="#E87A00", lw=0.8)
    # Building facade and trees.
    bx, by = x + 30, y + 135
    ax.add_patch(Polygon([[bx, by + 140], [bx + 185, by + 185], [bx + 185, by + 65], [bx, by + 20]], closed=True, facecolor="#DCE6E9", edgecolor="#333", lw=1.0))
    for i in range(5):
        ax.add_patch(Polygon([[bx + 20 + i * 30, by + 50 + i * 7], [bx + 34 + i * 30, by + 53 + i * 7], [bx + 34 + i * 30, by + 136 + i * 7], [bx + 20 + i * 30, by + 133 + i * 7]], closed=True, facecolor=COL["blue"], edgecolor=COL["dark_blue"], lw=0.4))
    tree_positions = [(x + 226, y + 185), (x + 304, y + 180), (x + 380, y + 185), (x + 415, y + 192)]
    for tx, ty in tree_positions:
        draw_tree_icon(ax, tx, ty, scale=0.68, z=6)
    for tx, ty in tree_positions:
        ax.plot([sx + 5, tx], [sy + 20, ty + 5], color="#F59E0B", lw=0.9, ls="--")
        ax.plot([tx, x + 447], [ty + 10, y + 160], color="#F59E0B", lw=0.9, ls="--")
    ax.add_patch(Circle((x + 447, y + 160), 3.8, facecolor="#C00000", edgecolor="none", zorder=9))
    for i, txt in enumerate(["One tree\n($n$ = 1)", "Two trees\n($n$ = 2)", "Multiple trees\n($n > 3$)", "Ray to window\nsample point"]):
        add_text(ax, x + 185 + i * 72, y + 78, txt, size=6.4, ha="center")
    # Window samples.
    rounded_box(ax, x + w - 138, y + 92, 116, 160, fc="white", ec="#777", lw=0.9, radius=6)
    add_text(ax, x + w - 80, y + 116, "Window sample\npoints on a facade", size=6.7, ha="center")
    ax.add_patch(Rectangle((x + w - 114, y + 142), 70, 78, facecolor="#E8F2FA", edgecolor="#777", lw=0.7))
    for i in range(5):
        for j in range(5):
            ax.add_patch(Circle((x + w - 101 + i * 12, y + 156 + j * 13), 2.0, facecolor=COL["dark_blue"], edgecolor="none"))
    add_text(ax, x + w - 35, y + 178, "...", size=9)
    add_text(ax, x + w - 80, y + 234, "...", size=8, ha="center")
    # Concept boxes.
    rounded_box(ax, x + 16, y + 276, 122, 53, fc="white", ec="#777", lw=0.9, radius=5)
    ax.plot([x + 44, x + 96], [y + 312, y + 292], color="#111", lw=1.0)
    ax.add_patch(Circle((x + 45, y + 312), 3, fc="#C00000", ec="none"))
    arrow(ax, (x + 94, y + 293), (x + 116, y + 283), color="#111", lw=0.8, mutation_scale=8)
    add_text(ax, x + 72, y + 286, "reverse ray tracing\nfrom window\nsample points", size=5.7, ha="center")
    rounded_box(ax, x + 158, y + 276, 126, 53, fc="white", ec="#777", lw=0.9, radius=5)
    for dx, dy in [(22, 25), (36, 18), (38, 34), (52, 26)]:
        ax.add_patch(Circle((x + 158 + dx, y + 276 + dy), 13, fc=COL["light_green"], ec=COL["green"], lw=0.8))
    add_text(ax, x + 250, y + 300, "overlap-aware\nmulti-tree\nshading", size=5.7, ha="center")
    rounded_box(ax, x + 312, y + 276, 116, 53, fc="white", ec="#777", lw=0.9, radius=5)
    for i, tau in enumerate([0.15, 0.35, 0.60]):
        draw_tree_icon(ax, x + 334 + i * 26, y + 306, scale=0.25, canopy=["#5FAE63", "#9BCB7A", "#D4C39B"][i])
    add_text(ax, x + 395, y + 300, "seasonal canopy\ntransmittance", size=5.7, ha="center")
    rounded_box(ax, x + 16, y + 344, 250, 49, fc="white", ec=COL["navy"], lw=1.0, radius=5)
    add_text(ax, x + 141, y + 367, r"Blocked fraction = $1-\tau^n$", size=11, ha="center")
    add_text(ax, x + 141, y + 386, r"($n$: number of intersected tree canopies)", size=6.4, ha="center")
    rounded_box(ax, x + 287, y + 344, 190, 49, fc="white", ec=COL["navy"], lw=1.0, radius=5)
    add_text(ax, x + 383, y + 357, "Seasonal canopy transmittance ($\\tau$)", size=6.5, weight="bold", color=COL["navy"], ha="center")
    add_text(ax, x + 310, y + 370, r"Summer:       $\tau$ = 0.15", size=6.2, color="#14823B")
    add_text(ax, x + 310, y + 381, r"Spring/Autumn: $\tau$ = 0.35", size=6.2, color=COL["orange"])
    add_text(ax, x + 310, y + 392, r"Winter:       $\tau$ = 0.60", size=6.2, color=COL["dark_blue"])
    rounded_box(ax, x + 16, y + h - 51, w - 32, 35, fc="white", ec=COL["navy"], lw=1.0, radius=5)
    add_text(
        ax,
        x + w / 2,
        y + h - 33,
        r"Solar blocking = $\sum_t$ (Beam$_t$ $\times$ Area$_w$ $\times$ SHGC $\times$ Blocked$_t$ $\times$ Hours$_t$)",
        size=7.5,
        ha="center",
    )


def panel_d(ax, x, y, w, h):
    add_panel(ax, x, y, w, h, "D", "Dynamic hypergraph construction")
    rounded_box(ax, x + 30, y + 42, 320, 42, fc="#FFF7E6", ec="#B58B36", lw=0.8, radius=5)
    add_text(ax, x + 190, y + 63, r"$e=\{$ tree$_i$, window$_j$ / facade$_k$, zone$_m$, time$_g$ $\}$", size=10.5, ha="center")
    rounded_box(ax, x + w - 145, y + 16, 130, 70, fc="white", ec="#777", lw=0.8, radius=5)
    ax.add_patch(Circle((x + w - 128, y + 37), 5, fc="white", ec="#555", lw=1.0))
    add_text(ax, x + w - 116, y + 37, "hyperedge\n(connects four node types)", size=5.7)
    ax.add_patch(Rectangle((x + w - 134, y + 58), 15, 7, fc="#DDEAFE", ec="#4779C3", lw=0.7, alpha=0.65))
    add_text(ax, x + w - 116, y + 62, "hyperedge weight =\nray-traced solar blocking", size=5.7)
    col_x = [x + 24, x + 130, x + 285, x + 390]
    col_w = [82, 140, 90, 145]
    titles = [
        ("Trees ($tree_i$)", COL["green"]),
        ("Windows / Facades\n($window_j$ / $facade_k$)", COL["dark_blue"]),
        ("Zones ($zone_m$)", COL["purple"]),
        ("Time groups ($time_g$)", COL["orange"]),
    ]
    for (tx, tw), (title, c) in zip(zip(col_x, col_w), titles):
        rounded_box(ax, tx, y + 120, tw, 270, fc="white", ec=c, lw=1.0, radius=5)
        add_text(ax, tx + tw / 2, y + 138, title, size=7.8, weight="bold", color=c, ha="center")
    tree_nodes = []
    for i, ty in enumerate([178, 222, 266, 332]):
        ax.add_patch(Circle((col_x[0] + 18, y + ty), 8, fc=COL["light_green"], ec=COL["green"], lw=1.0))
        label = f"tree$_{{{i + 1}}}$" if i < 3 else r"tree$_{N_T}$"
        add_text(ax, col_x[0] + 34, y + ty, label, size=6.4)
        tree_nodes.append((col_x[0] + 18, y + ty))
    add_text(ax, col_x[0] + 18, y + 302, r"$\vdots\quad\vdots$", size=11, ha="center")
    win_nodes = []
    for i, ty in enumerate([178, 222, 266, 310, 354]):
        ax.add_patch(Rectangle((col_x[1] + 16, y + ty - 5), 10, 10, fc="#3B5E9E", ec="none"))
        facade = ["E", "E", "S", "S", "N"][i]
        add_text(ax, col_x[1] + 36, y + ty, f"window$_{{{i+1}}}$ ({facade})", size=6.4)
        win_nodes.append((col_x[1] + 21, y + ty))
    add_text(ax, col_x[1] + 20, y + 286, r"$\vdots$", size=10, ha="center")
    zone_nodes = []
    for i, ty in enumerate([178, 222, 266, 354]):
        ax.add_patch(Polygon([[col_x[2] + 18, y + ty - 9], [col_x[2] + 27, y + ty], [col_x[2] + 18, y + ty + 9], [col_x[2] + 9, y + ty]], closed=True, fc=COL["pale_purple"], ec=COL["purple"], lw=1.0))
        add_text(ax, col_x[2] + 36, y + ty, f"zone$_{{{[1,2,7,15][i]}}}$" + (" (core)" if i == 3 else " (perimeter)" if i == 2 else ""), size=6.2)
        zone_nodes.append((col_x[2] + 18, y + ty))
    add_text(ax, col_x[2] + 18, y + 309, r"$\vdots$", size=10, ha="center")
    for i, (name, ty) in enumerate(
        [
            ("cooling_occupied_solar", 170),
            ("heating_occupied_solar", 205),
            ("transition_occupied_solar", 240),
            ("annual_occupied_solar", 275),
            ("peak_cooling_top5", 310),
            ("heating_solar_south_top30", 345),
        ],
        start=1,
    ):
        hx, hy = col_x[3] + 18, y + ty
        ax.add_patch(Polygon([[hx, hy - 10], [hx + 10, hy - 4], [hx + 10, hy + 7], [hx, hy + 13], [hx - 10, hy + 7], [hx - 10, hy - 4]], closed=True, fc="#FFF0DE", ec=COL["orange"], lw=1.0))
        add_text(ax, hx, hy + 1, str(i), size=6.2, color=COL["orange"], weight="bold", ha="center")
        add_text(ax, hx + 20, hy + 1, name, size=5.5)
    # Hyperedges.
    for tn in tree_nodes:
        for wn in win_nodes[:4]:
            ax.plot([tn[0], wn[0]], [tn[1], wn[1]], color="#9AA4AF", lw=0.6, ls="--", alpha=0.7)
    ax.add_patch(Rectangle((x + 34, y + 254), 255, 34, fc="#4C8DCE", ec="#1C5EA3", lw=1.0, alpha=0.15, zorder=2))
    ax.plot([tree_nodes[2][0], win_nodes[2][0], zone_nodes[2][0], col_x[3] + 18], [tree_nodes[2][1], win_nodes[2][1], zone_nodes[2][1], y + 275], color="#1C5EA3", lw=1.4, alpha=0.9)
    rounded_box(ax, x + 36, y + h - 85, w - 74, 45, fc="white", ec="#777", lw=0.8, radius=5)
    add_text(ax, x + w / 2, y + h - 62, "High-order representation of tree-window/facade-zone-time interactions", size=8.0, style="italic", ha="center")


def draw_matrix(ax, x, y, cols, rows, cell=11, colors=None, label=None):
    if colors is None:
        colors = ["#D8F0D4", "#BEE2C4", "#9DCCAF", "#E8EDF4"]
    for r in range(rows):
        for c in range(cols):
            ax.add_patch(Rectangle((x + c * cell, y + r * cell), cell, cell, fc=colors[(r + c) % len(colors)], ec="#6A7B80", lw=0.35))
    if label:
        add_text(ax, x + cols * cell / 2, y + rows * cell + 14, label, size=6.2, ha="center", style="italic")


def panel_e(ax, x, y, w, h):
    add_panel(ax, x, y, w, h, "E", "Feature aggregation for surrogate learning", title_color=COL["teal"])
    rounded_box(ax, x + 16, y + 46, 265, 270, fc="white", ec=COL["teal"], lw=1.0, radius=6)
    add_text(ax, x + 148, y + 63, "From hypergraph: aggregated solar-blocking indices", size=6.9, color=COL["teal"], weight="bold", ha="center")
    for i, (yy, title, lab, rows, color0) in enumerate(
        [
            (85, "Whole-building solar-blocking indices", r"annual_smooth_building_*", 1, "#D8F0D4"),
            (168, "Facade-window solar-blocking indices", r"annual_smooth_facade_*", 3, "#DDEAFE"),
            (250, "Zone-linked solar-blocking indices", r"annual_smooth_zone_*", 3, "#E9DDF5"),
        ]
    ):
        add_text(ax, x + 32, y + yy, title, size=6.6, color=COL["navy"], weight="bold")
        for c in range(6):
            add_text(ax, x + 62 + c * 28, y + yy + 18, str(c + 1), size=5.8, ha="center")
        draw_matrix(ax, x + 44, y + yy + 30, 6, rows, cell=22, colors=[color0, "#F5F8F9"], label=lab)
        add_text(ax, x + 235, y + yy + 44, ["(1 × 6)", "($K$ × 6)", "($M$ × 6)"][i], size=6.0, ha="center")
    rounded_box(ax, x + 295, y + 46, 92, 270, fc="#F3FBFA", ec=COL["teal"], lw=1.0, radius=6)
    add_text(ax, x + 341, y + 66, "Geometry-enhanced\nlayout descriptors", size=6.8, weight="bold", color=COL["teal"], ha="center")
    descriptors = ["Tree count ($N$)", "Orientation pattern (entropy)", "Near / far distribution", "Centroid ($x,y$)", "Spatial spread (std. dist.)", "Facade entropy", "Mean nearest-neighbor spacing"]
    for i, d in enumerate(descriptors):
        rounded_box(ax, x + 307, y + 92 + i * 27, 68, 18, fc="white", ec="#A9BFC0", lw=0.7, radius=3)
        add_text(ax, x + 341, y + 101 + i * 27, d, size=4.9, ha="center")
    add_text(ax, x + 341, y + 300, "($p$ features)", size=5.8, ha="center", color=COL["teal"])
    # Aggregated M7 features.
    arrow(ax, (x + 145, y + 316), (x + 145, y + 342), color=COL["teal"], lw=1.4, mutation_scale=13)
    arrow(ax, (x + 341, y + 316), (x + 300, y + 342), color=COL["teal"], lw=1.4, mutation_scale=13)
    rounded_box(ax, x + 40, y + 350, w - 80, 86, fc="white", ec=COL["teal"], lw=1.0, radius=6)
    add_text(ax, x + w / 2, y + 371, "M7 input features  (5040 layouts × $F$ features)", size=7.0, weight="bold", color=COL["navy"], ha="center")
    add_text(ax, x + 66, y + 395, "Building indices\n(6)", size=5.5, ha="center")
    draw_matrix(ax, x + 42, y + 408, 6, 2, cell=10, colors=["#CDECCB", "#9CCFAD"])
    add_text(ax, x + 120, y + 418, "...", size=10, ha="center")
    add_text(ax, x + 175, y + 395, "Facade indices\n($K$ × 6)", size=5.5, ha="center")
    draw_matrix(ax, x + 132, y + 408, 9, 2, cell=9, colors=["#DDEAFE", "#B8D3F2"])
    add_text(ax, x + 230, y + 418, "...", size=10, ha="center")
    add_text(ax, x + 285, y + 395, "Zone indices\n($M$ × 6)", size=5.5, ha="center")
    draw_matrix(ax, x + 240, y + 408, 9, 2, cell=9, colors=["#E9DDF5", "#C6AFE6"])
    add_text(ax, x + 338, y + 418, "...", size=10, ha="center")
    add_text(ax, x + 377, y + 395, "Geometry features\n($p$)", size=5.5, ha="center")
    draw_matrix(ax, x + 354, y + 408, 6, 2, cell=10, colors=["#E1F4EF", "#C6E4DD"])
    add_text(ax, x + w / 2, y + h - 26, r"$F = 6 + (K \times 6) + (M \times 6) + p$", size=7.6, ha="center")


def panel_f(ax, x, y, w, h):
    add_panel(ax, x, y, w, h, "F", "Surrogate modeling and optimization", title_color=COL["teal"])
    rounded_box(ax, x + 24, y + 54, 112, 170, fc="white", ec="#777", lw=0.9, radius=6)
    add_text(ax, x + 80, y + 78, "M7 input features\n(5040 layouts × $F$)", size=6.3, ha="center")
    draw_matrix(ax, x + 47, y + 106, 7, 8, cell=9.6, colors=["#C8E8CF", "#B8D8F0", "#D8BDE6", "#EEE7F7"])
    arrow(ax, (x + 148, y + 136), (x + 190, y + 136), color="#777", lw=2.0)
    rounded_box(ax, x + 200, y + 64, 116, 145, fc="#F8FBFC", ec="#333", lw=1.0, radius=8)
    add_text(ax, x + 258, y + 100, "LightGBM model", size=8.0, weight="bold", color=COL["navy"], ha="center")
    # Abstract LightGBM-like mark.
    ax.add_patch(Polygon([[x + 238, y + 136], [x + 272, y + 136], [x + 238, y + 170]], closed=True, fc="#F44336", ec="none"))
    ax.add_patch(Polygon([[x + 238, y + 170], [x + 272, y + 136], [x + 272, y + 155], [x + 238, y + 189]], closed=True, fc="#FFC928", ec="none"))
    ax.add_patch(Polygon([[x + 238, y + 189], [x + 272, y + 155], [x + 272, y + 177], [x + 238, y + 207]], closed=True, fc="#19A974", ec="none"))
    add_text(ax, x + 258, y + 194, "LightGBM", size=11, ha="center")
    arrow(ax, (x + 326, y + 136), (x + 360, y + 136), color="#777", lw=2.0)
    rounded_box(ax, x + 370, y + 44, 84, 195, fc="white", ec=COL["navy"], lw=1.0, radius=7)
    add_text(ax, x + 412, y + 69, "Predicted outputs\n(for each layout)", size=5.9, ha="center", color=COL["navy"], weight="bold")
    outs = [("Annual cooling\n(kWh)", "#EAF2FF", COL["dark_blue"]), ("Annual heating\n(kWh)", "#FFF1E5", COL["orange"]), ("Annual total HVAC\n(kWh)", "#EAF7E6", COL["green"]), ("Peak cooling\n(kW)", "#F0EAFE", COL["purple"])]
    for i, (txt, fc, ec) in enumerate(outs):
        rounded_box(ax, x + 382, y + 94 + i * 33, 60, 24, fc=fc, ec=ec, lw=0.9, radius=3)
        add_text(ax, x + 412, y + 106 + i * 33, txt, size=5.1, ha="center", color=ec)
    # Optimization flow.
    y2 = y + 275
    flow = [
        ("Predict\n5040\ncandidate layouts", "screen"),
        ("Pareto\nscreening\n($multi$-$objective$)", "scatter"),
        ("Select\nrepresentative\nlayouts", "check"),
        ("EnergyPlus\nannual\nre-simulation", "eplus"),
    ]
    x0s = [x + 24, x + 141, x + 260, x + 377]
    for i, (txt, kind) in enumerate(flow):
        rounded_box(ax, x0s[i], y2, 90, 90, fc="white", ec="#6A7B80", lw=0.9, radius=6)
        add_text(ax, x0s[i] + 45, y2 + 64, txt, size=5.9, ha="center")
        if kind == "screen":
            ax.add_patch(Rectangle((x0s[i] + 23, y2 + 14), 34, 25, fc="#E8F3FF", ec="#4E79A7", lw=0.8))
            ax.plot([x0s[i] + 28, x0s[i] + 50], [y2 + 32, y2 + 20], color="#4E79A7", lw=1.0)
            ax.plot([x0s[i] + 31, x0s[i] + 55], [y2 + 41, y2 + 41], color="#555", lw=1.0)
        elif kind == "scatter":
            rng = np.random.default_rng(0)
            pts = rng.normal(size=(18, 2))
            for px, py in pts:
                ax.add_patch(Circle((x0s[i] + 45 + px * 12, y2 + 28 + py * 11), 2, fc=COL["dark_blue"], ec="none", alpha=0.75))
        elif kind == "check":
            ax.add_patch(Rectangle((x0s[i] + 27, y2 + 16), 28, 34, fc="#F5F5F5", ec="#333", lw=0.8))
            for j in range(3):
                ax.plot([x0s[i] + 33, x0s[i] + 50], [y2 + 24 + j * 9, y2 + 24 + j * 9], color="#555", lw=0.8)
                ax.plot([x0s[i] + 29, x0s[i] + 31], [y2 + 24 + j * 9, y2 + 27 + j * 9], color="#111", lw=0.8)
        else:
            add_text(ax, x0s[i] + 45, y2 + 34, "e+", size=24, weight="bold", color="#357ABD", ha="center")
            ax.add_patch(Arc((x0s[i] + 59, y2 + 31), 31, 27, theta1=210, theta2=520, color="#D43F3A", lw=2.5))
            arrow(ax, (x0s[i] + 72, y2 + 18), (x0s[i] + 77, y2 + 30), color="#D43F3A", lw=1.8, mutation_scale=9)
        if i < len(flow) - 1:
            arrow(ax, (x0s[i] + 94, y2 + 45), (x0s[i + 1] - 8, y2 + 45), color="#333", lw=1.4, mutation_scale=12)
    ax.plot([x + 450, y + 44], [y + 239, y2 - 12], alpha=0)  # keep layout stable
    arrow(ax, (x + 412, y + 239), (x + 70, y2 - 8), color="#111", lw=1.0, mutation_scale=10, style="-|>")
    rounded_box(ax, x + 18, y + h - 80, w - 36, 58, fc="#F7FFF5", ec=COL["green"], lw=1.0, radius=7)
    ax.add_patch(Circle((x + 75, y + h - 51), 16, fc="white", ec=COL["green"], lw=2.2))
    ax.plot([x + 67, x + 74, x + 86], [y + h - 51, y + h - 42, y + h - 61], color=COL["green"], lw=2.2)
    add_text(ax, x + 255, y + h - 51, "Fast multi-objective vegetation-layout optimization", size=8.4, weight="bold", color="#2F7C3D", style="italic", ha="center")


def make_figure() -> None:
    apply_style()
    fig = plt.figure(figsize=(15.0, 10.6), dpi=300)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, W)
    ax.set_ylim(H, 0)
    ax.axis("off")
    add_text(
        ax,
        W / 2,
        20,
        "Dynamic hypergraph framework for vegetation-layout optimization around buildings",
        size=20,
        weight="bold",
        ha="center",
    )

    panels = {
        "A": (18, 39, 514, 447),
        "B": (546, 39, 398, 447),
        "C": (957, 39, 515, 447),
        "D": (18, 505, 548, 510),
        "E": (579, 505, 412, 510),
        "F": (1004, 505, 468, 510),
    }
    panel_a(ax, *panels["A"])
    panel_b(ax, *panels["B"])
    panel_c(ax, *panels["C"])
    panel_d(ax, *panels["D"])
    panel_e(ax, *panels["E"])
    panel_f(ax, *panels["F"])

    arrow(ax, (532, 257), (548, 257), color=COL["navy"], lw=3.0, mutation_scale=22)
    arrow(ax, (944, 257), (962, 257), color=COL["navy"], lw=3.0, mutation_scale=22)
    arrow(ax, (566, 760), (580, 760), color=COL["navy"], lw=3.0, mutation_scale=22)
    arrow(ax, (991, 760), (1006, 760), color=COL["teal"], lw=3.0, mutation_scale=22)
    arrow(ax, (1474, 257), (1487, 257), color="#9B9B9B", lw=5.0, mutation_scale=23)

    save_figure(fig, "dynamic_hypergraph_framework_vector")
    save_ai_friendly_figure(fig, "dynamic_hypergraph_framework_vector_ai_friendly")
    plt.close(fig)


if __name__ == "__main__":
    make_figure()
    print("Wrote vector framework diagram to", FIG_DIR)
