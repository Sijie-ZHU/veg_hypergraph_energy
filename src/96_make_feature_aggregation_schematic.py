"""Draw a focused feature-aggregation schematic for the dynamic hypergraph model.

The figure explains how ray-traced tree-window/facade-zone-time hyperedge
weights are aggregated into the final surrogate-model feature matrix.
"""

from __future__ import annotations

import re
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import (
    Circle,
    FancyArrowPatch,
    FancyBboxPatch,
    PathPatch,
    Polygon,
    Rectangle,
)
from matplotlib.path import Path as MplPath


PROJECT_ROOT = Path(__file__).resolve().parents[1]
FIG_DIR = PROJECT_ROOT / "outputs" / "figures"

W, H = 1800, 760

COL = {
    "navy": "#0D3B66",
    "blue": "#5BA6D6",
    "dark_blue": "#1D5F8D",
    "teal": "#1D7A78",
    "green": "#65A84A",
    "light_green": "#DDEFD8",
    "orange": "#D47A27",
    "gold": "#E4B04A",
    "purple": "#7451A6",
    "pale_purple": "#E8DFF4",
    "gray": "#6C7378",
    "mid_gray": "#C9D1D5",
    "light_gray": "#EEF2F3",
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
            "font.size": 10,
            "figure.facecolor": "white",
            "savefig.facecolor": "white",
            "axes.linewidth": 0.8,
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

    fig.savefig(base.with_suffix(".svg"), bbox_inches=None, pad_inches=0)
    strip_svg_clipping(base.with_suffix(".svg"))
    fig.savefig(base.with_suffix(".pdf"), bbox_inches=None, pad_inches=0)
    fig.savefig(base.with_suffix(".png"), dpi=450, bbox_inches=None, pad_inches=0)


def text(
    ax,
    x: float,
    y: float,
    s: str,
    size: float = 10,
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
    lw: float = 1.2,
    radius: float = 10,
    alpha: float = 1,
    z: int = 1,
):
    patch = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle=f"round,pad=0.018,rounding_size={radius}",
        facecolor=fc,
        edgecolor=ec,
        linewidth=lw,
        alpha=alpha,
        zorder=z,
    )
    ax.add_patch(patch)
    return patch


def arrow(ax, start, end, color=COL["navy"], lw=2.2, ms=18, z=20):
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


def curved_arrow(ax, start, end, color=COL["dark_blue"], lw=2.0, rad=0.18, alpha=0.45):
    ax.add_patch(
        FancyArrowPatch(
            start,
            end,
            arrowstyle="-",
            connectionstyle=f"arc3,rad={rad}",
            linewidth=lw,
            color=color,
            alpha=alpha,
            zorder=7,
        )
    )


def draw_node(ax, x, y, label, kind="tree", selected=False):
    if kind == "tree":
        fc = COL["green"] if selected else "#DDEFD8"
        ec = "#2E7D44"
        ax.add_patch(Circle((x, y), 10, facecolor=fc, edgecolor=ec, lw=1.2, zorder=8))
    elif kind == "window":
        fc = COL["dark_blue"] if selected else "#D7E8F4"
        ec = COL["dark_blue"]
        ax.add_patch(Rectangle((x - 8, y - 8), 16, 16, facecolor=fc, edgecolor=ec, lw=1.2, zorder=8))
    elif kind == "zone":
        fc = COL["purple"] if selected else COL["pale_purple"]
        ec = COL["purple"]
        diamond = np.array([[x, y - 11], [x + 11, y], [x, y + 11], [x - 11, y]])
        ax.add_patch(Polygon(diamond, closed=True, facecolor=fc, edgecolor=ec, lw=1.2, zorder=8))
    else:
        fc = COL["orange"] if selected else "#F8E2C8"
        ec = COL["orange"]
        ax.add_patch(Circle((x, y), 10, facecolor=fc, edgecolor=ec, lw=1.2, zorder=8))
    text(ax, x + 19, y, label, size=8.6, color="#222222")


def draw_hypergraph(ax, x, y, w, h):
    rounded_box(ax, x, y, w, h, fc="#FBFDFD", ec=COL["teal"], lw=1.3, radius=12)
    text(ax, x + 18, y + 22, "Ray-traced dynamic hyperedges", size=13, weight="bold", color=COL["teal"])
    text(ax, x + 18, y + 45, "Each hyperedge links one tree, one window/facade, one affected zone and one time group.", size=8.4, color=COL["gray"])

    cols = [
        ("Trees", "tree", ["tree_1", "tree_2", "tree_i", "..."], COL["green"]),
        ("Windows / facades", "window", ["window_j", "facade_k", "window_s", "..."], COL["dark_blue"]),
        ("Thermal zones", "zone", ["zone_m", "zone_p", "core", "..."], COL["purple"]),
        ("Time groups", "time", ["cooling", "heating", "peak", "..."], COL["orange"]),
    ]
    col_x = [x + 66, x + 200, x + 344, x + 476]
    selected_idx = [2, 0, 0, 2]
    selected_points = []
    for ci, (title, kind, labels, color) in enumerate(cols):
        cx = col_x[ci]
        text(ax, cx - 26, y + 80, title, size=9.1, weight="bold", color=color)
        rounded_box(ax, cx - 42, y + 101, 112, 174, fc="white", ec=color, lw=0.9, radius=9, alpha=0.96)
        for ri, lab in enumerate(labels):
            yy = y + 128 + ri * 40
            sel = ri == selected_idx[ci]
            draw_node(ax, cx, yy, lab, kind=kind, selected=sel)
            if sel:
                selected_points.append((cx, yy))

    # High-order hyperedge shown as a blue ribbon through the selected nodes.
    for p0, p1, rad in zip(selected_points[:-1], selected_points[1:], [0.06, -0.08, 0.08]):
        curved_arrow(ax, p0, p1, color=COL["dark_blue"], lw=4.2, rad=rad, alpha=0.34)
        curved_arrow(ax, p0, p1, color=COL["dark_blue"], lw=1.4, rad=rad, alpha=0.88)

    rounded_box(ax, x + 32, y + 302, w - 64, 42, fc="white", ec=COL["dark_blue"], lw=1.0, radius=8)
    text(ax, x + 48, y + 323, "e = {tree_i, window_j/facade_k, zone_m, time_g}", size=10.2, color=COL["navy"])
    text(ax, x + w - 154, y + 323, "weight: w_ijmg", size=10.2, color=COL["orange"], weight="bold")


def draw_tensor(ax, x, y, w, h):
    rounded_box(ax, x, y, w, h, fc="#FBFCFD", ec=COL["navy"], lw=1.3, radius=12)
    text(ax, x + 18, y + 22, "Hyperedge-weight tensor", size=13, weight="bold", color=COL["navy"])
    text(ax, x + 18, y + 47, "W[tree, window/facade, zone, time]", size=10, color="#222222")
    text(ax, x + 18, y + 68, "entries are ray-traced solar-blocking weights", size=8.6, color=COL["gray"])

    # Stacked matrix icon.
    base_x, base_y = x + 72, y + 120
    nrows, ncols, cell = 5, 7, 15
    colors = ["#DDEFD8", "#CFE3F2", "#E8DFF4", "#F7E5C8"]
    for layer in range(4):
        dx, dy = layer * 12, -layer * 10
        ax.add_patch(Rectangle((base_x + dx, base_y + dy), ncols * cell, nrows * cell, facecolor=colors[layer], edgecolor=COL["gray"], lw=0.8, zorder=4 + layer))
        for r in range(nrows):
            for c in range(ncols):
                fc = mpl.colors.to_rgba(colors[layer])
                shade = 0.86 + 0.11 * ((r + c + layer) % 3)
                rect_fc = tuple(np.clip([fc[0] * shade, fc[1] * shade, fc[2] * shade, 1], 0, 1))
                ax.add_patch(Rectangle((base_x + dx + c * cell, base_y + dy + r * cell), cell, cell, facecolor=rect_fc, edgecolor="white", lw=0.45, zorder=5 + layer))
    text(ax, base_x + 68, base_y + 104, "time slices", size=8.4, ha="center", color=COL["gray"])

    rounded_box(ax, x + 46, y + h - 94, w - 92, 64, fc="white", ec=COL["orange"], lw=1.0, radius=8)
    text(ax, x + 62, y + h - 72, "Blocked fraction = 1 - tau^n", size=10.5, weight="bold", color="#222222")
    text(ax, x + 62, y + h - 49, "n = intersected tree canopies", size=8.4, color=COL["gray"])


def draw_mini_matrix(ax, x, y, w, h, colors):
    rows, cols = 3, 8
    cw, ch = w / cols, h / rows
    for r in range(rows):
        for c in range(cols):
            col = colors[(r + c) % len(colors)]
            ax.add_patch(Rectangle((x + c * cw, y + r * ch), cw, ch, facecolor=col, edgecolor="white", lw=0.6, zorder=5))
    ax.add_patch(Rectangle((x, y), w, h, facecolor="none", edgecolor=COL["gray"], lw=0.8, zorder=6))


def aggregation_card(ax, x, y, w, h, title, formula, note, color, matrix_colors):
    rounded_box(ax, x, y, w, h, fc="white", ec=color, lw=1.2, radius=10)
    text(ax, x + 16, y + 22, title, size=10.5, weight="bold", color=color)
    rounded_box(ax, x + 16, y + 48, w - 32, 40, fc="#F7FAFA", ec=COL["mid_gray"], lw=0.8, radius=6)
    text(ax, x + 28, y + 68, formula, size=8.4, color="#222222")
    draw_mini_matrix(ax, x + 32, y + 103, w - 64, 42, matrix_colors)
    text(ax, x + 16, y + h - 22, note, size=7.5, color=COL["gray"])


def draw_aggregation(ax, x, y, w, h):
    rounded_box(ax, x, y, w, h, fc="#FBFDFD", ec=COL["teal"], lw=1.3, radius=12)
    text(ax, x + 18, y + 22, "Aggregation paths for surrogate learning", size=13, weight="bold", color=COL["teal"])
    text(ax, x + 18, y + 47, "The same hyperedge tensor is summarized at complementary physical scales.", size=8.6, color=COL["gray"])

    card_w, card_h = 214, 190
    aggregation_card(
        ax,
        x + 22,
        y + 82,
        card_w,
        card_h,
        "Whole-building indices",
        "sum over trees, windows and zones",
        "overall solar-blocking magnitude",
        COL["green"],
        ["#CDE8C6", "#A9D39E", "#EAF5E6"],
    )
    aggregation_card(
        ax,
        x + 260,
        y + 82,
        card_w,
        card_h,
        "Facade/window indices",
        "group by facade x time group",
        "where and when windows are shaded",
        COL["dark_blue"],
        ["#CFE3F2", "#8BC1DE", "#E9F3F8"],
    )
    aggregation_card(
        ax,
        x + 498,
        y + 82,
        card_w,
        card_h,
        "Zone-linked indices",
        "group by affected zone x time group",
        "delivery path to thermal zones",
        COL["purple"],
        ["#E8DFF4", "#C8B5DF", "#F4EEF8"],
    )

    rounded_box(ax, x + 74, y + 292, w - 148, 80, fc="#FFFDF7", ec=COL["orange"], lw=1.0, radius=8)
    text(ax, x + 94, y + 314, "Time groups embedded in each shading index:", size=9.0, weight="bold", color=COL["orange"])
    text(
        ax,
        x + 94,
        y + 342,
        "annual occupied, cooling occupied, heating occupied, transition occupied,\npeak-cooling top 5%, winter south-solar top 30%",
        size=8.2,
        color="#333333",
    )


def draw_layout_descriptors(ax, x, y, w, h):
    rounded_box(ax, x, y, w, h, fc="#FBFDFD", ec=COL["teal"], lw=1.2, radius=12)
    text(ax, x + 18, y + 22, "Layout geometry descriptors", size=12.5, weight="bold", color=COL["teal"])

    labels = [
        "tree count",
        "orientation distribution",
        "near/far layer",
        "corner positions",
        "centroid and spread",
        "facade entropy",
        "nearest-neighbor spacing",
    ]
    x0 = x + 20
    y0 = y + 54
    for i, lab in enumerate(labels):
        bx = x0 + (i % 4) * 155
        by = y0 + (i // 4) * 42
        rounded_box(ax, bx, by, 138, 28, fc="white", ec=COL["mid_gray"], lw=0.8, radius=6)
        text(ax, bx + 10, by + 14, lab, size=8.4, color="#222222")

    # Small tree-row icon.
    for i, (tx, sc) in enumerate([(w - 135, 0.55), (w - 100, 0.75), (w - 55, 1.0)]):
        px = x + tx
        py = y + h - 42
        ax.plot([px, px], [py - 26 * sc, py], color="#80522E", lw=1.4, zorder=5)
        ax.add_patch(Circle((px, py - 36 * sc), 18 * sc, facecolor="#A9D39E", edgecolor="#347D43", lw=1.0, zorder=6))


def draw_feature_vector(ax, x, y, w, h):
    rounded_box(ax, x, y, w, h, fc="white", ec=COL["navy"], lw=1.2, radius=12)
    text(ax, x + 18, y + 24, "Surrogate feature matrix", size=13, weight="bold", color=COL["navy"])
    text(ax, x + 18, y + 48, "X = [building | facade/window | zone-linked | layout descriptors]", size=9.4, color="#222222")

    group_specs = [
        ("building", 8, ["#CDE8C6", "#A9D39E"]),
        ("facade/window", 18, ["#CFE3F2", "#8BC1DE"]),
        ("zone-linked", 18, ["#E8DFF4", "#C8B5DF"]),
        ("layout", 11, ["#D5ECEA", "#A6D3CE"]),
    ]
    vx, vy = x + 28, y + 78
    total_cells = sum(n for _, n, _ in group_specs)
    cell_w = (w - 56) / total_cells
    cur = vx
    for label, n, cols in group_specs:
        start = cur
        for i in range(n):
            ax.add_patch(Rectangle((cur, vy), cell_w, 42, facecolor=cols[i % 2], edgecolor="white", lw=0.5, zorder=5))
            cur += cell_w
        ax.add_patch(Rectangle((start, vy), cell_w * n, 42, facecolor="none", edgecolor=COL["gray"], lw=0.6, zorder=6))
        text(ax, start + cell_w * n / 2, vy + 57, label, size=7.4, ha="center", color=COL["gray"])

    rounded_box(ax, x + w - 260, y + 143, 232, 58, fc="#F7FAFA", ec=COL["teal"], lw=1.0, radius=8)
    text(ax, x + w - 244, y + 162, "LightGBM surrogate", size=10, weight="bold", color=COL["teal"])
    text(ax, x + w - 244, y + 185, "predicts four energy-performance outputs", size=7.8, color="#333333")


def draw_schematic() -> plt.Figure:
    apply_style()
    fig = plt.figure(figsize=(W / 100, H / 100))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, W)
    ax.set_ylim(H, 0)
    ax.axis("off")

    text(
        ax,
        W / 2,
        36,
        "Feature aggregation from ray-traced dynamic hypergraph weights",
        size=22,
        weight="bold",
        color="#111111",
        ha="center",
    )
    text(
        ax,
        W / 2,
        67,
        "Hyperedge weights are first computed at tree-window/facade-zone-time level, then summarized into physically interpretable feature blocks.",
        size=10.5,
        color=COL["gray"],
        ha="center",
    )

    draw_hypergraph(ax, 28, 105, 590, 375)
    draw_tensor(ax, 660, 105, 300, 375)
    draw_aggregation(ax, 1000, 105, 772, 375)
    draw_layout_descriptors(ax, 28, 530, 700, 178)
    draw_feature_vector(ax, 780, 530, 992, 178)

    arrow(ax, (618, 292), (660, 292), color=COL["navy"], lw=3.0, ms=24)
    arrow(ax, (960, 292), (1000, 292), color=COL["navy"], lw=3.0, ms=24)
    arrow(ax, (728, 619), (780, 619), color=COL["teal"], lw=3.0, ms=24)

    # Tensor to feature-vector aggregation route.
    path = MplPath(
        [(810, 480), (810, 508), (1126, 508), (1126, 530)],
        [MplPath.MOVETO, MplPath.CURVE3, MplPath.CURVE3, MplPath.LINETO],
    )
    ax.add_patch(PathPatch(path, facecolor="none", edgecolor=COL["navy"], lw=2.0, alpha=0.65, zorder=4))
    arrow(ax, (1126, 508), (1126, 530), color=COL["navy"], lw=2.0, ms=15)

    return fig


def main() -> None:
    fig = draw_schematic()
    save_figure(fig, "feature_aggregation_hypergraph_schematic")
    plt.close(fig)
    print("Saved feature aggregation schematic to", FIG_DIR)


if __name__ == "__main__":
    main()
