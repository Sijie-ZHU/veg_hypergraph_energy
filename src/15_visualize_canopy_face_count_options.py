"""Compare alternative low-face-count tree canopy geometries.

Outputs:
- outputs/figures/tree_canopy_face_count_options.png
- outputs/figures/tree_canopy_face_count_options.pdf
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d.art3d import Poly3DCollection


PROJECT_ROOT = Path(__file__).resolve().parents[1]
FIG_DIR = PROJECT_ROOT / "outputs" / "figures"

TREE_HEIGHT_M = 9.0
CROWN_BOTTOM_M = 2.5
CROWN_DIAMETER_M = 6.0


@dataclass(frozen=True)
class CanopyOption:
    label: str
    azimuth_segments: int
    polar_angles: list[float]
    note: str


OPTIONS = [
    CanopyOption("14 faces", 7, [0.0, math.pi / 2.0, math.pi], "7 azimuth x 2 bands"),
    CanopyOption("16 faces", 8, [0.0, math.pi / 2.0, math.pi], "8 azimuth x 2 bands"),
    CanopyOption("18 faces", 6, [0.0, math.pi / 3.0, 2.0 * math.pi / 3.0, math.pi], "6 azimuth x 3 bands"),
]


def canopy_ring_points(option: CanopyOption, polar_angle: float) -> list[tuple[float, float, float]]:
    horizontal_radius = CROWN_DIAMETER_M / 2.0
    vertical_radius = (TREE_HEIGHT_M - CROWN_BOTTOM_M) / 2.0
    center_z = (TREE_HEIGHT_M + CROWN_BOTTOM_M) / 2.0
    max_discrete_sin = max(math.sin(angle) for angle in option.polar_angles)
    ring_radius = horizontal_radius * math.sin(polar_angle) / max_discrete_sin
    z = center_z + vertical_radius * math.cos(polar_angle)
    points = []
    for i in range(option.azimuth_segments):
        azimuth = 2.0 * math.pi * i / option.azimuth_segments
        points.append((ring_radius * math.cos(azimuth), ring_radius * math.sin(azimuth), z))
    return points


def canopy_faces(option: CanopyOption) -> list[list[tuple[float, float, float]]]:
    rings = [canopy_ring_points(option, angle) for angle in option.polar_angles]
    faces = []
    for ring_index in range(len(rings) - 1):
        upper = rings[ring_index]
        lower = rings[ring_index + 1]
        for i in range(option.azimuth_segments):
            j = (i + 1) % option.azimuth_segments
            if ring_index == 0:
                faces.append([upper[i], lower[i], lower[j]])
            elif ring_index == len(rings) - 2:
                faces.append([upper[i], upper[j], lower[j]])
            else:
                faces.append([upper[i], upper[j], lower[j], lower[i]])
    return faces


def set_equal_3d_axes(ax) -> None:
    ax.set_xlim(-3.6, 3.6)
    ax.set_ylim(-3.6, 3.6)
    ax.set_zlim(2.0, 9.4)
    ax.set_box_aspect((7.2, 7.2, 7.4))


def draw_canopy(ax, option: CanopyOption) -> None:
    faces = canopy_faces(option)
    collection = Poly3DCollection(
        faces,
        facecolors="#5bab73",
        edgecolors="#12412a",
        linewidths=0.8,
        alpha=0.66,
    )
    ax.add_collection3d(collection)
    ax.plot([0, 0], [0, 0], [0, CROWN_BOTTOM_M], color="#7c4a2d", linewidth=2.0)
    set_equal_3d_axes(ax)
    ax.view_init(elev=24, azim=-48)
    ax.set_title(f"{option.label}\n{option.note}", fontsize=14, fontweight="bold", pad=8)
    ax.set_xlabel("x (m)", labelpad=4)
    ax.set_ylabel("y (m)", labelpad=4)
    ax.set_zlabel("z (m)", labelpad=4)
    ax.tick_params(labelsize=9, pad=1)


def draw_front(ax, option: CanopyOption) -> None:
    faces = canopy_faces(option)
    for face in faces:
        xs = [p[0] for p in face] + [face[0][0]]
        zs = [p[2] for p in face] + [face[0][2]]
        ax.fill(xs, zs, facecolor="#8cc997", edgecolor="#12412a", linewidth=0.65, alpha=0.55)
    ax.plot([0, 0], [0, CROWN_BOTTOM_M], color="#7c4a2d", linewidth=1.7)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlim(-3.6, 3.6)
    ax.set_ylim(0, 9.5)
    ax.set_xlabel("width (m)")
    ax.set_ylabel("height (m)")
    ax.tick_params(labelsize=9)
    ax.grid(True, color="#d9dee3", linewidth=0.55)


def visualize() -> tuple[Path, Path]:
    fig = plt.figure(figsize=(14.8, 8.6), dpi=300)
    grid = fig.add_gridspec(2, len(OPTIONS), height_ratios=[1.08, 0.82])

    for col, option in enumerate(OPTIONS):
        ax_3d = fig.add_subplot(grid[0, col], projection="3d")
        draw_canopy(ax_3d, option)
        ax_front = fig.add_subplot(grid[1, col])
        draw_front(ax_front, option)

    fig.suptitle(
        "Low-face-count canopy geometry options",
        fontsize=17,
        fontweight="bold",
        y=0.985,
    )
    fig.text(
        0.035,
        0.03,
        "All options use height 9.0 m, crown bottom 2.5 m, and maximum crown diameter 6.0 m.",
        fontsize=10.5,
        color="#1f2937",
    )
    fig.tight_layout(rect=(0.015, 0.055, 0.99, 0.95), h_pad=1.2, w_pad=1.1)

    FIG_DIR.mkdir(parents=True, exist_ok=True)
    png = FIG_DIR / "tree_canopy_face_count_options.png"
    pdf = FIG_DIR / "tree_canopy_face_count_options.pdf"
    fig.savefig(png, bbox_inches="tight")
    fig.savefig(pdf, bbox_inches="tight")
    plt.close(fig)
    return png, pdf


def main() -> None:
    png, pdf = visualize()
    print(f"Wrote canopy comparison PNG to: {png}")
    print(f"Wrote canopy comparison PDF to: {pdf}")
    for option in OPTIONS:
        print(f"{option.label}: {len(canopy_faces(option))} faces")


if __name__ == "__main__":
    main()
