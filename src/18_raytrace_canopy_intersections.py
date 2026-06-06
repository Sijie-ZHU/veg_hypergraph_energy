"""External ray-tracing diagnostic for simplified tree-canopy models.

This script traces rays from sampled window points toward the sun and counts
intersections with tree-canopy polygons. It is a diagnostic only; it does not
try to reproduce EnergyPlus' full shadow overlap algorithm.

Outputs:
- outputs/tables/raytrace_canopy_intersections_L0016_peak.csv
- outputs/tables/raytrace_canopy_intersection_histogram_L0016_peak.csv
- outputs/figures/raytrace_canopy_intersections_L0016_peak.png
"""

from __future__ import annotations

import csv
import datetime as dt
import importlib.util
import math
import sys
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[1]
IDF_PATH = PROJECT_ROOT / "data" / "prototype" / "medium_office_base.idf"
CANDIDATES_CSV = PROJECT_ROOT / "data" / "processed" / "candidate_positions.csv"
LAYOUTS_CSV = PROJECT_ROOT / "data" / "processed" / "layout_samples.csv"
TABLE_DIR = PROJECT_ROOT / "outputs" / "tables"
FIG_DIR = PROJECT_ROOT / "outputs" / "figures"

LAYOUT_ID = "L0016"
LOCAL_TIME = dt.datetime(2017, 7, 31, 9, 30)
LATITUDE_DEG = 31.9316
LONGITUDE_DEG = 118.8996
UTC_OFFSET_HOURS = 8.0

MODES = ["single", "cross2", "face18"]
MODE_LABELS = {
    "single": "Single ellipse",
    "cross2": "Crossed ellipses",
    "face18": "18-face ellipsoid",
}
TARGET_SUMMER_TRANSMITTANCE = 0.15
SAMPLES_U = 5
SAMPLES_V = 5
EPS = 1.0e-7


def load_module(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot import module from {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


viz = load_module(PROJECT_ROOT / "src" / "04_visualize_prototype.py", "prototype_viz_raytrace")
compare = load_module(PROJECT_ROOT / "src" / "16_compare_tree_geometry_cases.py", "canopy_compare_raytrace")
trees = compare.trees


@dataclass(frozen=True)
class WindowSample:
    point: np.ndarray
    area_weight: float
    beam_weight: float
    orientation: str
    window_name: str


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


def solar_vector_enu(local_time: dt.datetime) -> tuple[np.ndarray, float, float]:
    """Return unit vector from receiver toward sun in ENU coordinates."""

    day_of_year = local_time.timetuple().tm_yday
    hour_decimal = local_time.hour + local_time.minute / 60.0 + local_time.second / 3600.0
    gamma = 2.0 * math.pi / 365.0 * (day_of_year - 1 + (hour_decimal - 12.0) / 24.0)
    equation_of_time = 229.18 * (
        0.000075
        + 0.001868 * math.cos(gamma)
        - 0.032077 * math.sin(gamma)
        - 0.014615 * math.cos(2.0 * gamma)
        - 0.040849 * math.sin(2.0 * gamma)
    )
    declination = (
        0.006918
        - 0.399912 * math.cos(gamma)
        + 0.070257 * math.sin(gamma)
        - 0.006758 * math.cos(2.0 * gamma)
        + 0.000907 * math.sin(2.0 * gamma)
        - 0.002697 * math.cos(3.0 * gamma)
        + 0.00148 * math.sin(3.0 * gamma)
    )
    time_offset = equation_of_time + 4.0 * LONGITUDE_DEG - 60.0 * UTC_OFFSET_HOURS
    true_solar_minutes = (hour_decimal * 60.0 + time_offset) % 1440.0
    hour_angle = math.radians(true_solar_minutes / 4.0 - 180.0)
    latitude = math.radians(LATITUDE_DEG)

    east = -math.cos(declination) * math.sin(hour_angle)
    north = math.cos(latitude) * math.sin(declination) - math.sin(latitude) * math.cos(declination) * math.cos(hour_angle)
    up = math.sin(latitude) * math.sin(declination) + math.cos(latitude) * math.cos(declination) * math.cos(hour_angle)
    vector = np.array([east, north, up], dtype=float)
    vector /= np.linalg.norm(vector)
    altitude = math.degrees(math.asin(vector[2]))
    azimuth = (math.degrees(math.atan2(vector[0], vector[1])) + 360.0) % 360.0
    return vector, altitude, azimuth


def orientation_normal(orientation: str) -> np.ndarray:
    normals = {
        "South": np.array([0.0, -1.0, 0.0]),
        "North": np.array([0.0, 1.0, 0.0]),
        "East": np.array([1.0, 0.0, 0.0]),
        "West": np.array([-1.0, 0.0, 0.0]),
    }
    return normals.get(orientation, np.array([0.0, 0.0, 0.0]))


def sample_window(surface: viz.Surface, parent: viz.Surface, sun_vector: np.ndarray) -> list[WindowSample]:
    orientation = viz.surface_orientation_from_name(parent.name)
    vertices = np.array(surface.vertices, dtype=float)
    x_min, y_min, z_min = vertices.min(axis=0)
    x_max, y_max, z_max = vertices.max(axis=0)
    area = surface.area
    normal = orientation_normal(orientation)
    incidence = max(0.0, float(np.dot(sun_vector, normal)))
    samples = []
    n_samples = SAMPLES_U * SAMPLES_V
    for i in range(SAMPLES_U):
        u = (i + 0.5) / SAMPLES_U
        for j in range(SAMPLES_V):
            v = (j + 0.5) / SAMPLES_V
            if orientation in {"South", "North"}:
                point = np.array([x_min + u * (x_max - x_min), y_min, z_min + v * (z_max - z_min)], dtype=float)
            elif orientation in {"East", "West"}:
                point = np.array([x_min, y_min + u * (y_max - y_min), z_min + v * (z_max - z_min)], dtype=float)
            else:
                point = (vertices[0] + vertices[1] + vertices[2] + vertices[3]) / 4.0
            samples.append(
                WindowSample(
                    point=point,
                    area_weight=area / n_samples,
                    beam_weight=area * incidence / n_samples,
                    orientation=orientation,
                    window_name=surface.name,
                )
            )
    return samples


def window_samples(sun_vector: np.ndarray) -> list[WindowSample]:
    objects = viz.parse_idf(IDF_PATH)
    building_surfaces, fenestration_surfaces = viz.parse_surfaces(objects)
    surface_by_name = {surface.name: surface for surface in building_surfaces}
    samples = []
    for window in fenestration_surfaces:
        if window.surface_type.lower() != "window":
            continue
        parent = surface_by_name.get(window.parent)
        if parent is None or parent.outside_boundary.strip().lower() != "outdoors":
            continue
        samples.extend(sample_window(window, parent, sun_vector))
    return samples


def triangulate(vertices: list[tuple[float, float, float]]) -> list[tuple[np.ndarray, np.ndarray, np.ndarray]]:
    points = [np.array(vertex, dtype=float) for vertex in vertices]
    return [(points[0], points[i], points[i + 1]) for i in range(1, len(points) - 1)]


def ray_triangle_intersection(origin: np.ndarray, direction: np.ndarray, tri: tuple[np.ndarray, np.ndarray, np.ndarray]) -> float | None:
    v0, v1, v2 = tri
    edge1 = v1 - v0
    edge2 = v2 - v0
    h = np.cross(direction, edge2)
    a = float(np.dot(edge1, h))
    if abs(a) < EPS:
        return None
    f = 1.0 / a
    s = origin - v0
    u = f * float(np.dot(s, h))
    if u < -EPS or u > 1.0 + EPS:
        return None
    q = np.cross(s, edge1)
    v = f * float(np.dot(direction, q))
    if v < -EPS or u + v > 1.0 + EPS:
        return None
    t = f * float(np.dot(edge2, q))
    if t <= EPS:
        return None
    return t


def unique_intersections(origin: np.ndarray, direction: np.ndarray, faces: list[list[tuple[float, float, float]]]) -> list[float]:
    distances = []
    for face in faces:
        hits = [
            t
            for triangle in triangulate(face)
            if (t := ray_triangle_intersection(origin, direction, triangle)) is not None
        ]
        if hits:
            distances.append(min(hits))
    distances.sort()
    unique = []
    for distance in distances:
        if not unique or abs(distance - unique[-1]) > 1.0e-4:
            unique.append(distance)
    return unique


def candidate_faces_by_tree(mode: str, candidates: list[trees.Candidate]) -> dict[str, list[list[tuple[float, float, float]]]]:
    return {candidate.position_id: compare.canopy_faces(mode, candidate) for candidate in candidates}


def trace_mode(mode: str, candidates: list[trees.Candidate], samples: list[WindowSample], sun_vector: np.ndarray) -> tuple[dict[str, object], list[dict[str, object]]]:
    faces_by_tree = candidate_faces_by_tree(mode, candidates)
    per_surface_tau = compare.per_face_transmittance(mode, TARGET_SUMMER_TRANSMITTANCE)
    area_total = sum(sample.area_weight for sample in samples)
    beam_total = sum(sample.beam_weight for sample in samples)
    area_shaded = 0.0
    beam_shaded = 0.0
    area_blocked = 0.0
    beam_blocked = 0.0
    weighted_intersections_area = 0.0
    weighted_intersections_beam = 0.0
    shaded_sample_count = 0
    sample_count = len(samples)
    hist = Counter()
    by_orientation: dict[str, dict[str, float]] = {}

    for sample in samples:
        intersection_count = 0
        effective_tau = 1.0
        hit_trees = 0
        for faces in faces_by_tree.values():
            hits = unique_intersections(sample.point, sun_vector, faces)
            if not hits:
                continue
            hit_trees += 1
            intersection_count += len(hits)
            effective_tau *= per_surface_tau ** len(hits)

        hist[intersection_count] += 1
        blocked = 1.0 - effective_tau
        orientation_stats = by_orientation.setdefault(
            sample.orientation,
            {"area_total": 0.0, "beam_total": 0.0, "area_blocked": 0.0, "beam_blocked": 0.0, "area_shaded": 0.0},
        )
        orientation_stats["area_total"] += sample.area_weight
        orientation_stats["beam_total"] += sample.beam_weight

        if intersection_count > 0:
            shaded_sample_count += 1
            area_shaded += sample.area_weight
            beam_shaded += sample.beam_weight
            orientation_stats["area_shaded"] += sample.area_weight
        area_blocked += sample.area_weight * blocked
        beam_blocked += sample.beam_weight * blocked
        orientation_stats["area_blocked"] += sample.area_weight * blocked
        orientation_stats["beam_blocked"] += sample.beam_weight * blocked
        weighted_intersections_area += sample.area_weight * intersection_count
        weighted_intersections_beam += sample.beam_weight * intersection_count

    row = {
        "layout_id": LAYOUT_ID,
        "mode": mode,
        "mode_label": MODE_LABELS[mode],
        "n_trees": len(candidates),
        "per_surface_tau_summer": per_surface_tau,
        "sample_count": sample_count,
        "shaded_sample_fraction": shaded_sample_count / sample_count,
        "area_shaded_fraction": area_shaded / area_total if area_total else 0.0,
        "beam_shaded_fraction": beam_shaded / beam_total if beam_total else 0.0,
        "area_weighted_blocked_fraction": area_blocked / area_total if area_total else 0.0,
        "beam_weighted_blocked_fraction": beam_blocked / beam_total if beam_total else 0.0,
        "mean_intersections_area_weighted": weighted_intersections_area / area_total if area_total else 0.0,
        "mean_intersections_beam_weighted": weighted_intersections_beam / beam_total if beam_total else 0.0,
        "mean_intersections_per_shaded_sample": (
            sum(k * v for k, v in hist.items()) / max(1, sum(v for k, v in hist.items() if k > 0))
        ),
    }
    for orientation, stats in by_orientation.items():
        key = orientation.lower()
        row[f"{key}_area_blocked_fraction"] = (
            stats["area_blocked"] / stats["area_total"] if stats["area_total"] else 0.0
        )
        row[f"{key}_beam_blocked_fraction"] = (
            stats["beam_blocked"] / stats["beam_total"] if stats["beam_total"] else 0.0
        )

    hist_rows = [
        {
            "layout_id": LAYOUT_ID,
            "mode": mode,
            "intersection_count": count,
            "sample_count": hist[count],
            "sample_fraction": hist[count] / sample_count,
        }
        for count in sorted(hist)
    ]
    return row, hist_rows


def write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = sorted({key for row in rows for key in row})
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def plot_summary(rows: list[dict[str, object]], hist_rows: list[dict[str, object]]) -> Path:
    labels = [MODE_LABELS[row["mode"]] for row in rows]
    x = np.arange(len(rows))
    colors = ["#7f8c8d", "#d9902f", "#1f78b4"]

    fig, axes = plt.subplots(1, 2, figsize=(10.2, 3.7), dpi=260)
    metrics = [
        ("beam_shaded_fraction", "Beam-shaded window fraction"),
        ("beam_weighted_blocked_fraction", "Beam-weighted blocked fraction"),
    ]
    width = 0.34
    for offset, (metric, label) in zip([-width / 2, width / 2], metrics):
        axes[0].bar(x + offset, [float(row[metric]) for row in rows], width, label=label, color=colors if offset < 0 else ["#b8bdc1", "#e6b568", "#6ca7cf"])
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(labels, rotation=15, ha="right")
    axes[0].set_ylabel("Fraction")
    axes[0].set_ylim(0, max(0.05, max(float(row["beam_weighted_blocked_fraction"]) for row in rows) * 1.25))
    axes[0].grid(axis="y", linestyle="--", linewidth=0.5, alpha=0.35)
    axes[0].legend(frameon=False, fontsize=8.2)

    for idx, mode in enumerate(MODES):
        sub = [row for row in hist_rows if row["mode"] == mode]
        axes[1].plot(
            [int(row["intersection_count"]) for row in sub],
            [float(row["sample_fraction"]) for row in sub],
            marker="o",
            linewidth=1.8,
            color=colors[idx],
            label=MODE_LABELS[mode],
        )
    axes[1].set_xlabel("Surface intersections per sample ray")
    axes[1].set_ylabel("Sample fraction")
    axes[1].grid(axis="y", linestyle="--", linewidth=0.5, alpha=0.35)
    axes[1].legend(frameon=False, fontsize=8.2)

    fig.suptitle(
        f"External ray-tracing diagnostic | {LAYOUT_ID} | {LOCAL_TIME:%Y-%m-%d %H:%M} local",
        fontsize=11.0,
        y=1.02,
    )
    fig.tight_layout()
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    output = FIG_DIR / f"raytrace_canopy_intersections_{LAYOUT_ID}_peak.png"
    fig.savefig(output, bbox_inches="tight")
    plt.close(fig)
    return output


def main() -> None:
    layout = selected_layout(LAYOUT_ID)
    candidates = selected_candidates(layout)
    sun_vector, altitude, azimuth = solar_vector_enu(LOCAL_TIME)
    samples = window_samples(sun_vector)
    rows = []
    hist_rows = []
    for mode in MODES:
        row, hist = trace_mode(mode, candidates, samples, sun_vector)
        row.update(
            {
                "layout_name": layout["layout_name"],
                "local_time": LOCAL_TIME.isoformat(sep=" "),
                "solar_altitude_deg": altitude,
                "solar_azimuth_deg_from_north": azimuth,
                "sun_vector_east": sun_vector[0],
                "sun_vector_north": sun_vector[1],
                "sun_vector_up": sun_vector[2],
            }
        )
        rows.append(row)
        hist_rows.extend(hist)

    summary_path = TABLE_DIR / f"raytrace_canopy_intersections_{LAYOUT_ID}_peak.csv"
    hist_path = TABLE_DIR / f"raytrace_canopy_intersection_histogram_{LAYOUT_ID}_peak.csv"
    write_csv(summary_path, rows)
    write_csv(hist_path, hist_rows)
    fig_path = plot_summary(rows, hist_rows)
    print(f"Layout: {LAYOUT_ID} | {layout['layout_name']} | trees={len(candidates)}")
    print(f"Local time: {LOCAL_TIME:%Y-%m-%d %H:%M}; solar altitude={altitude:.2f} deg; azimuth={azimuth:.2f} deg from north")
    for row in rows:
        print(
            f"{row['mode']}: beam_shaded={row['beam_shaded_fraction']:.4f}, "
            f"beam_blocked={row['beam_weighted_blocked_fraction']:.4f}, "
            f"mean_intersections_shaded={row['mean_intersections_per_shaded_sample']:.3f}"
        )
    print(f"Wrote summary to: {summary_path}")
    print(f"Wrote histogram to: {hist_path}")
    print(f"Wrote figure to: {fig_path}")


if __name__ == "__main__":
    main()
