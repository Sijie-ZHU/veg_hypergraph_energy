"""Visualize a 12-face faceted ellipsoid tree canopy.

Outputs:
- outputs/figures/tree_canopy_12_faces_demo.png
- outputs/figures/tree_canopy_12_faces_demo.pdf
"""

from __future__ import annotations

import math
from pathlib import Path

import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d.art3d import Poly3DCollection


PROJECT_ROOT = Path(__file__).resolve().parents[1]
FIG_DIR = PROJECT_ROOT / "outputs" / "figures"

TREE_HEIGHT_M = 9.0
CROWN_BOTTOM_M = 2.5
CROWN_DIAMETER_M = 6.0
AZIMUTH_SEGMENTS = 6
POLAR_ANGLES = [0.0, math.pi / 2.0, math.pi]


def canopy_ring_points(polar_angle: float) -> list[tuple[float, float, float]]:
    horizontal_radius = CROWN_DIAMETER_M / 2.0
    vertical_radius = (TREE_HEIGHT_M - CROWN_BOTTOM_M) / 2.0
    center_z = (TREE_HEIGHT_M + CROWN_BOTTOM_M) / 2.0
    ring_radius = horizontal_radius * math.sin(polar_angle)
    z = center_z + vertical_radius * math.cos(polar_angle)
    points = []
    for i in range(AZIMUTH_SEGMENTS):
        azimuth = 2.0 * math.pi * i / AZIMUTH_SEGMENTS
        points.append((ring_radius * math.cos(azimuth), ring_radius * math.sin(azimuth), z))
    return points


def canopy_faces() -> list[list[tuple[float, float, float]]]:
    top_ring, middle_ring, bottom_ring = [canopy_ring_points(angle) for angle in POLAR_ANGLES]
    faces = []
    for i in range(AZIMUTH_SEGMENTS):
        j = (i + 1) % AZIMUTH_SEGMENTS
        faces.append([top_ring[i], middle_ring[i], middle_ring[j]])
        faces.append([middle_ring[i], bottom_ring[j], bottom_ring[i]])
    return faces


def set_equal_3d_axes(ax) -> None:
    ax.set_xlim(-3.6, 3.6)
    ax.set_ylim(-3.6, 3.6)
    ax.set_zlim(2.0, 9.4)
    ax.set_box_aspect((7.2, 7.2, 7.4))


def draw_canopy_3d(ax, faces: list[list[tuple[float, float, float]]], title: str, alpha: float = 0.62) -> None:
    collection = Poly3DCollection(
        faces,
        facecolors="#51a36d",
        edgecolors="#12412a",
        linewidths=0.8,
        alpha=alpha,
    )
    ax.add_collection3d(collection)
    ax.plot([0, 0], [0, 0], [0, CROWN_BOTTOM_M], color="#7c4a2d", linewidth=2.0)
    set_equal_3d_axes(ax)
    ax.view_init(elev=24, azim=-48)
    ax.set_title(title, fontsize=13, fontweight="bold", pad=8)
    ax.set_xlabel("x (m)", labelpad=5)
    ax.set_ylabel("y (m)", labelpad=5)
    ax.set_zlabel("z (m)", labelpad=5)
    ax.tick_params(labelsize=9, pad=1)


def draw_front_view(ax, faces: list[list[tuple[float, float, float]]]) -> None:
    for face in faces:
        xs = [p[0] for p in face] + [face[0][0]]
        zs = [p[2] for p in face] + [face[0][2]]
        ax.fill(xs, zs, facecolor="#75b985", edgecolor="#12412a", linewidth=0.75, alpha=0.72)
    ax.plot([0, 0], [0, CROWN_BOTTOM_M], color="#7c4a2d", linewidth=2.0)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlim(-3.6, 3.6)
    ax.set_ylim(0, 9.5)
    ax.set_title("Front elevation", fontsize=13, fontweight="bold")
    ax.set_xlabel("width (m)")
    ax.set_ylabel("height (m)")
    ax.tick_params(labelsize=9)
    ax.grid(True, color="#d9dee3", linewidth=0.55)


def draw_top_view(ax) -> None:
    middle_ring = canopy_ring_points(math.pi / 2.0)
    xs = [p[0] for p in middle_ring] + [middle_ring[0][0]]
    ys = [p[1] for p in middle_ring] + [middle_ring[0][1]]
    ax.plot(xs, ys, color="#12412a", linewidth=1.25)
    for x, y, _ in middle_ring:
        ax.plot([0, x], [0, y], color="#12412a", linewidth=0.7, alpha=0.75)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlim(-3.6, 3.6)
    ax.set_ylim(-3.6, 3.6)
    ax.set_title("Top view: 6 azimuth segments", fontsize=13, fontweight="bold")
    ax.set_xlabel("x (m)")
    ax.set_ylabel("y (m)")
    ax.tick_params(labelsize=9)
    ax.grid(True, color="#d9dee3", linewidth=0.55)


def visualize() -> tuple[Path, Path]:
    faces = canopy_faces()
    fig = plt.figure(figsize=(13.8, 8.4), dpi=300)
    grid = fig.add_gridspec(2, 3, width_ratios=[1.15, 1.0, 1.0], height_ratios=[1.0, 0.92])

    ax1 = fig.add_subplot(grid[:, 0], projection="3d")
    draw_canopy_3d(ax1, faces, "12-face faceted ellipsoid canopy")

    ax2 = fig.add_subplot(grid[0, 1:], projection="3d")
    draw_canopy_3d(ax2, faces, "Transparent view", alpha=0.22)

    ax3 = fig.add_subplot(grid[1, 1])
    draw_front_view(ax3, faces)

    ax4 = fig.add_subplot(grid[1, 2])
    draw_top_view(ax4)

    fig.suptitle(
        "Tree canopy geometry: 6 azimuth segments x 2 vertical bands = 12 faces",
        fontsize=15,
        fontweight="bold",
        y=0.975,
    )
    fig.text(
        0.035,
        0.035,
        "Parameters: height 9.0 m; crown bottom 2.5 m; maximum crown diameter 6.0 m.",
        fontsize=10.5,
        color="#1f2937",
    )
    fig.tight_layout(rect=(0.01, 0.055, 0.99, 0.95), h_pad=1.2, w_pad=1.4)
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    png = FIG_DIR / "tree_canopy_12_faces_demo.png"
    pdf = FIG_DIR / "tree_canopy_12_faces_demo.pdf"
    fig.savefig(png, bbox_inches="tight")
    fig.savefig(pdf, bbox_inches="tight")
    plt.close(fig)
    return png, pdf


def main() -> None:
    png, pdf = visualize()
    print(f"Wrote 12-face canopy PNG to: {png}")
    print(f"Wrote 12-face canopy PDF to: {pdf}")
    print(f"Face count: {len(canopy_faces())}")


if __name__ == "__main__":
    main()
