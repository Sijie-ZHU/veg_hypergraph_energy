"""Inspect the CoA Nanjing DeST-derived office prototype geometry.

This script is a lightweight feasibility audit for using the model as an
external complex-form demonstration case.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from pathlib import Path
import math

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.collections import LineCollection, PolyCollection


ROOT = Path(__file__).resolve().parents[2]
PROJECT_ROOT = Path(__file__).resolve().parents[1]
IDF_PATH = ROOT / "output" / "CoA_Nanjing_2015_from_DeST_room_outline_clean.idf"
OUT_FIG = PROJECT_ROOT / "outputs" / "figures" / "coa_complex_prototype_geometry_audit.png"
OUT_SUMMARY = PROJECT_ROOT / "outputs" / "tables" / "coa_complex_prototype_geometry_summary.csv"


def parse_idf(path: Path) -> dict[str, list[list[str]]]:
    text = path.read_text(encoding="utf-8", errors="ignore")
    lines = []
    for line in text.splitlines():
        if "!" in line:
            line = line.split("!", 1)[0]
        lines.append(line)
    clean = "\n".join(lines)
    objects: dict[str, list[list[str]]] = defaultdict(list)
    buf = ""
    for ch in clean:
        buf += ch
        if ch == ";":
            raw = buf.strip()
            buf = ""
            if not raw:
                continue
            parts = [part.strip() for part in raw[:-1].split(",")]
            if parts and parts[0]:
                objects[parts[0].lower()].append(parts[1:])
    return objects


def fnum(value: str) -> float:
    try:
        return float(value)
    except ValueError:
        return float("nan")


def poly_area_normal(vertices: list[np.ndarray]) -> tuple[float, np.ndarray]:
    normal = np.zeros(3)
    for idx, point in enumerate(vertices):
        nxt = vertices[(idx + 1) % len(vertices)]
        normal[0] += (point[1] - nxt[1]) * (point[2] + nxt[2])
        normal[1] += (point[2] - nxt[2]) * (point[0] + nxt[0])
        normal[2] += (point[0] - nxt[0]) * (point[1] + nxt[1])
    area = np.linalg.norm(normal) / 2
    if np.linalg.norm(normal) > 0:
        normal = normal / np.linalg.norm(normal)
    return area, normal


def orientation_from_normal(normal: np.ndarray) -> str:
    x, y = normal[0], normal[1]
    if abs(x) < 1e-6 and abs(y) < 1e-6:
        return "Horizontal"
    angle = (math.degrees(math.atan2(y, x)) + 360) % 360
    if 45 <= angle < 135:
        return "North"
    if 135 <= angle < 225:
        return "West"
    if 225 <= angle < 315:
        return "South"
    return "East"


def read_geometry(objects: dict[str, list[list[str]]]) -> tuple[list[dict], list[dict]]:
    surfaces = []
    for fields in objects["buildingsurface:detailed"]:
        if len(fields) < 11:
            continue
        try:
            n_vertices = int(float(fields[10]))
        except ValueError:
            continue
        coords = fields[11:]
        if len(coords) < 3 * n_vertices:
            continue
        vertices = [
            np.array([fnum(coords[3 * i]), fnum(coords[3 * i + 1]), fnum(coords[3 * i + 2])])
            for i in range(n_vertices)
        ]
        if any(np.isnan(vertex).any() for vertex in vertices):
            continue
        area, normal = poly_area_normal(vertices)
        surfaces.append(
            {
                "name": fields[0],
                "surface_type": fields[1],
                "construction": fields[2],
                "zone": fields[3],
                "outside": fields[5],
                "sun": fields[7],
                "vertices": vertices,
                "area": area,
                "normal": normal,
                "centroid": np.mean(vertices, axis=0),
            }
        )

    parent = {surface["name"]: surface for surface in surfaces}
    windows = []
    for fields in objects["fenestrationsurface:detailed"]:
        if len(fields) < 9:
            continue
        try:
            n_vertices = int(float(fields[8]))
        except ValueError:
            continue
        coords = fields[9:]
        if len(coords) < 3 * n_vertices:
            continue
        vertices = [
            np.array([fnum(coords[3 * i]), fnum(coords[3 * i + 1]), fnum(coords[3 * i + 2])])
            for i in range(n_vertices)
        ]
        if any(np.isnan(vertex).any() for vertex in vertices):
            continue
        area, normal = poly_area_normal(vertices)
        parent_surface = parent.get(fields[3])
        windows.append(
            {
                "name": fields[0],
                "parent": fields[3],
                "vertices": vertices,
                "area": area,
                "normal": normal,
                "centroid": np.mean(vertices, axis=0),
                "parent_surface": parent_surface,
            }
        )
    return surfaces, windows


def configure_style() -> None:
    mpl.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans", "sans-serif"],
            "pdf.fonttype": 42,
            "svg.fonttype": "none",
            "font.size": 8,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.linewidth": 0.8,
        }
    )


def make_figure(surfaces: list[dict], windows: list[dict]) -> None:
    configure_style()
    exterior_walls = [
        surface
        for surface in surfaces
        if surface["surface_type"].lower() == "wall" and surface["outside"].lower() == "outdoors"
    ]
    floors = [surface for surface in surfaces if surface["surface_type"].lower() == "floor"]
    roofs = [
        surface
        for surface in surfaces
        if surface["surface_type"].lower() in {"roof", "ceiling"} and surface["outside"].lower() == "outdoors"
    ]

    fig = plt.figure(figsize=(7.2, 4.4), dpi=300)
    gs = fig.add_gridspec(1, 2, width_ratios=[1.35, 1.0], wspace=0.26)
    ax_plan = fig.add_subplot(gs[0, 0])
    ax_bar = fig.add_subplot(gs[0, 1])

    floor_polys = []
    floor_colors = []
    levels = sorted({round(float(np.mean([v[2] for v in surface["vertices"]])), 2) for surface in floors})
    level_color = {level: color for level, color in zip(levels, ["#D7E8D3", "#B9DDB5", "#76B67A"])}
    for surface in floors:
        z = round(float(np.mean([v[2] for v in surface["vertices"]])), 2)
        floor_polys.append([(float(v[0]), float(v[1])) for v in surface["vertices"]])
        floor_colors.append(level_color.get(z, "#D7E8D3"))
    collection = PolyCollection(floor_polys, facecolors=floor_colors, edgecolors="#D0D0D0", linewidths=0.25, alpha=0.78)
    ax_plan.add_collection(collection)

    wall_segments = []
    for surface in exterior_walls:
        verts = surface["vertices"]
        xs = np.array([v[0] for v in verts])
        ys = np.array([v[1] for v in verts])
        zs = np.array([v[2] for v in verts])
        low = np.where(zs <= zs.min() + 1e-6)[0]
        if len(low) >= 2:
            p1 = verts[low[0]]
            p2 = verts[low[1]]
        else:
            p1 = verts[np.argmin(xs + ys)]
            p2 = verts[np.argmax(xs + ys)]
        wall_segments.append([(p1[0], p1[1]), (p2[0], p2[1])])
    ax_plan.add_collection(LineCollection(wall_segments, colors="#222222", linewidths=0.9))

    window_segments = []
    for window in windows:
        parent = window["parent_surface"]
        if parent is None or parent["outside"].lower() != "outdoors":
            continue
        verts = window["vertices"]
        xs = np.array([v[0] for v in verts])
        ys = np.array([v[1] for v in verts])
        zs = np.array([v[2] for v in verts])
        low = np.where(zs <= zs.min() + 1e-6)[0]
        if len(low) >= 2:
            p1 = verts[low[0]]
            p2 = verts[low[1]]
        else:
            p1 = verts[np.argmin(xs + ys)]
            p2 = verts[np.argmax(xs + ys)]
        window_segments.append([(p1[0], p1[1]), (p2[0], p2[1])])
    ax_plan.add_collection(LineCollection(window_segments, colors="#1087B8", linewidths=2.1))

    all_points = np.array([vertex for surface in surfaces for vertex in surface["vertices"]])
    x_min, y_min = all_points[:, :2].min(axis=0)
    x_max, y_max = all_points[:, :2].max(axis=0)
    pad = 4
    ax_plan.set_xlim(x_min - pad, x_max + pad)
    ax_plan.set_ylim(y_min - pad, y_max + pad)
    ax_plan.set_aspect("equal", adjustable="box")
    ax_plan.set_title("Plan geometry from room-outline IDF")
    ax_plan.set_xlabel("x coordinate (m)")
    ax_plan.set_ylabel("y coordinate (m)")
    ax_plan.grid(color="#EAEAEA", linewidth=0.45)
    ax_plan.text(-0.12, 1.04, "a", transform=ax_plan.transAxes, fontsize=12, fontweight="bold")

    for surface in exterior_walls:
        surface["orientation"] = orientation_from_normal(surface["normal"])
    for window in windows:
        parent = window["parent_surface"]
        window["orientation"] = parent.get("orientation", "Unknown") if parent is not None else orientation_from_normal(window["normal"])
    orientations = ["South", "East", "West", "North"]
    wall_area = np.array([sum(surface["area"] for surface in exterior_walls if surface["orientation"] == ori) for ori in orientations])
    window_area = np.array([sum(window["area"] for window in windows if window["orientation"] == ori) for ori in orientations])
    x = np.arange(len(orientations))
    ax_bar.bar(x - 0.18, wall_area, width=0.36, color="#B9DDB5", label="Exterior wall area")
    ax_bar.bar(x + 0.18, window_area, width=0.36, color="#1087B8", label="Window area")
    ax_bar.set_xticks(x)
    ax_bar.set_xticklabels(orientations)
    ax_bar.set_ylabel("Area (m$^2$)")
    ax_bar.set_title("Facade area audit")
    ax_bar.grid(axis="y", color="#EAEAEA", linewidth=0.45)
    ax_bar.legend(loc="upper right")
    ax_bar.text(-0.17, 1.04, "b", transform=ax_bar.transAxes, fontsize=12, fontweight="bold")

    fig.savefig(OUT_FIG, dpi=450, bbox_inches="tight")
    fig.savefig(OUT_FIG.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)


def write_summary(objects: dict[str, list[list[str]]], surfaces: list[dict], windows: list[dict]) -> None:
    points = np.array([vertex for surface in surfaces for vertex in surface["vertices"]])
    exterior_walls = [
        surface
        for surface in surfaces
        if surface["surface_type"].lower() == "wall" and surface["outside"].lower() == "outdoors"
    ]
    for surface in exterior_walls:
        surface["orientation"] = orientation_from_normal(surface["normal"])
    for window in windows:
        parent = window["parent_surface"]
        window["orientation"] = parent.get("orientation", "Unknown") if parent is not None else orientation_from_normal(window["normal"])
    rows = [
        {"metric": "zones", "value": len(objects["zone"])},
        {"metric": "building_surfaces", "value": len(objects["buildingsurface:detailed"])},
        {"metric": "fenestration_surfaces", "value": len(objects["fenestrationsurface:detailed"])},
        {"metric": "ideal_loads_systems", "value": len(objects["zonehvac:idealloadsairsystem"])},
        {"metric": "floor_span_x_m", "value": round(float(points[:, 0].max() - points[:, 0].min()), 3)},
        {"metric": "floor_span_y_m", "value": round(float(points[:, 1].max() - points[:, 1].min()), 3)},
        {"metric": "height_m", "value": round(float(points[:, 2].max() - points[:, 2].min()), 3)},
        {"metric": "exterior_wall_count", "value": len(exterior_walls)},
        {"metric": "exterior_wall_area_m2", "value": round(sum(surface["area"] for surface in exterior_walls), 3)},
        {"metric": "window_area_m2", "value": round(sum(window["area"] for window in windows), 3)},
    ]
    for ori in ["South", "East", "West", "North"]:
        rows.append({"metric": f"{ori.lower()}_wall_area_m2", "value": round(sum(s["area"] for s in exterior_walls if s["orientation"] == ori), 3)})
        rows.append({"metric": f"{ori.lower()}_window_area_m2", "value": round(sum(w["area"] for w in windows if w["orientation"] == ori), 3)})
    OUT_SUMMARY.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(OUT_SUMMARY, index=False, encoding="utf-8-sig")


def main() -> None:
    objects = parse_idf(IDF_PATH)
    surfaces, windows = read_geometry(objects)
    make_figure(surfaces, windows)
    write_summary(objects, surfaces, windows)
    print(OUT_FIG)
    print(OUT_SUMMARY)


if __name__ == "__main__":
    main()
