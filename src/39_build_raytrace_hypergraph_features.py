"""Build non-overwriting ray-traced shading-potential features.

This script is an experimental branch. It does not replace the main dynamic
hypergraph files under data/hypergraph. Instead, it precomputes candidate-tree
to window-time ray-traced beam-blocking weights for the crossed-ellipse tree
model, then aggregates them to layout-level features.

Outputs:
- data/raytrace_hypergraph/raytrace_time_groups.csv
- data/raytrace_hypergraph/tree_window_time_raytrace_edges.csv
- data/raytrace_hypergraph/layout_raytrace_summary.csv
- outputs/reports/raytrace_hypergraph_feature_summary.md
"""

from __future__ import annotations

import csv
import datetime as dt
import importlib.util
import math
import sys
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
IDF_PATH = PROJECT_ROOT / "data" / "prototype" / "medium_office_base.idf"
CANDIDATES_CSV = PROJECT_ROOT / "data" / "processed" / "candidate_positions.csv"
LAYOUTS_CSV = PROJECT_ROOT / "data" / "processed" / "layout_samples.csv"
OUT_DIR = PROJECT_ROOT / "data" / "raytrace_hypergraph"
REPORT_DIR = PROJECT_ROOT / "outputs" / "reports"

LATITUDE_DEG = 31.9316
LONGITUDE_DEG = 118.8996
UTC_OFFSET_HOURS = 8.0
SAMPLES_U = 4
SAMPLES_V = 4
EPS = 1.0e-7
CANOPY_MODE = "cross2"

SHGC_BY_FACADE = {
    "South": 0.35,
    "East": 0.35,
    "West": 0.35,
    "North": 0.40,
}

TIME_GROUPS = [
    {
        "time_group": "cooling_daytime",
        "season": "cooling",
        "tree_transmittance": 0.15,
        "times": [
            dt.datetime(2017, 6, 21, 10, 0),
            dt.datetime(2017, 6, 21, 14, 0),
            dt.datetime(2017, 8, 15, 10, 0),
            dt.datetime(2017, 8, 15, 14, 0),
        ],
    },
    {
        "time_group": "summer_afternoon",
        "season": "cooling",
        "tree_transmittance": 0.15,
        "times": [
            dt.datetime(2017, 7, 31, 14, 0),
            dt.datetime(2017, 7, 31, 15, 0),
            dt.datetime(2017, 7, 31, 16, 0),
            dt.datetime(2017, 7, 31, 17, 0),
        ],
    },
    {
        "time_group": "peak_cooling_hours",
        "season": "cooling",
        "tree_transmittance": 0.15,
        "times": [
            dt.datetime(2017, 7, 31, 9, 0),
            dt.datetime(2017, 7, 31, 10, 0),
            dt.datetime(2017, 7, 31, 11, 0),
            dt.datetime(2017, 7, 31, 15, 0),
        ],
    },
    {
        "time_group": "heating_daytime",
        "season": "heating",
        "tree_transmittance": 0.60,
        "times": [
            dt.datetime(2017, 1, 15, 10, 0),
            dt.datetime(2017, 1, 15, 13, 0),
            dt.datetime(2017, 12, 15, 10, 0),
            dt.datetime(2017, 12, 15, 13, 0),
        ],
    },
    {
        "time_group": "winter_sunny_hours",
        "season": "heating",
        "tree_transmittance": 0.60,
        "times": [
            dt.datetime(2017, 1, 15, 11, 0),
            dt.datetime(2017, 1, 15, 12, 0),
            dt.datetime(2017, 12, 15, 11, 0),
            dt.datetime(2017, 12, 15, 12, 0),
        ],
    },
    {
        "time_group": "occupied_hours",
        "season": "annual",
        "tree_transmittance": 0.35,
        "times": [
            dt.datetime(2017, 3, 21, 10, 0),
            dt.datetime(2017, 3, 21, 14, 0),
            dt.datetime(2017, 6, 21, 10, 0),
            dt.datetime(2017, 6, 21, 14, 0),
            dt.datetime(2017, 9, 21, 10, 0),
            dt.datetime(2017, 9, 21, 14, 0),
            dt.datetime(2017, 12, 21, 11, 0),
        ],
    },
]


@dataclass(frozen=True)
class WindowSample:
    point: np.ndarray
    area_weight: float
    beam_weight: float
    facade: str
    zone: str
    floor: str
    window_name: str
    window_area_m2: float


def load_module(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot import module from {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


viz = load_module(PROJECT_ROOT / "src" / "04_visualize_prototype.py", "prototype_viz_raytrace_features")
compare = load_module(PROJECT_ROOT / "src" / "16_compare_tree_geometry_cases.py", "canopy_compare_raytrace_features")
trees = compare.trees


def read_csv_dicts(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames: list[str] = []
    seen: set[str] = set()
    for row in rows:
        for key in row:
            if key not in seen:
                seen.add(key)
                fieldnames.append(key)
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def safe_id(text: str) -> str:
    return "_".join("".join(char if char.isalnum() else "_" for char in text).strip("_").split("_"))


def floor_from_zone(zone: str) -> str:
    lowered = zone.lower()
    if "bot" in lowered or "bottom" in lowered:
        return "bottom"
    if "mid" in lowered:
        return "middle"
    if "top" in lowered:
        return "top"
    return "unknown"


def solar_vector_enu(local_time: dt.datetime) -> tuple[np.ndarray, float, float]:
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


def orientation_normal(facade: str) -> np.ndarray:
    return {
        "South": np.array([0.0, -1.0, 0.0]),
        "North": np.array([0.0, 1.0, 0.0]),
        "East": np.array([1.0, 0.0, 0.0]),
        "West": np.array([-1.0, 0.0, 0.0]),
    }.get(facade, np.array([0.0, 0.0, 0.0]))


def sample_window(surface: viz.Surface, parent: viz.Surface, sun_vector: np.ndarray) -> list[WindowSample]:
    facade = viz.surface_orientation_from_name(parent.name)
    vertices = np.array(surface.vertices, dtype=float)
    x_min, y_min, z_min = vertices.min(axis=0)
    x_max, y_max, z_max = vertices.max(axis=0)
    incidence = max(0.0, float(np.dot(sun_vector, orientation_normal(facade))))
    samples = []
    n_samples = SAMPLES_U * SAMPLES_V
    for i in range(SAMPLES_U):
        u = (i + 0.5) / SAMPLES_U
        for j in range(SAMPLES_V):
            v = (j + 0.5) / SAMPLES_V
            if facade in {"South", "North"}:
                point = np.array([x_min + u * (x_max - x_min), y_min, z_min + v * (z_max - z_min)], dtype=float)
            elif facade in {"East", "West"}:
                point = np.array([x_min, y_min + u * (y_max - y_min), z_min + v * (z_max - z_min)], dtype=float)
            else:
                point = vertices.mean(axis=0)
            samples.append(
                WindowSample(
                    point=point,
                    area_weight=surface.area / n_samples,
                    beam_weight=surface.area * incidence / n_samples,
                    facade=facade,
                    zone=parent.zone,
                    floor=floor_from_zone(parent.zone),
                    window_name=surface.name,
                    window_area_m2=surface.area,
                )
            )
    return samples


def window_samples_by_time(sun_vector: np.ndarray) -> list[WindowSample]:
    objects = viz.parse_idf(IDF_PATH)
    building_surfaces, fenestration_surfaces = viz.parse_surfaces(objects)
    surface_by_name = {surface.name: surface for surface in building_surfaces}
    samples: list[WindowSample] = []
    for window in fenestration_surfaces:
        if window.surface_type.lower() != "window":
            continue
        parent = surface_by_name.get(window.parent)
        if parent is None or parent.outside_boundary.strip().lower() != "outdoors":
            continue
        facade = viz.surface_orientation_from_name(parent.name)
        if facade not in SHGC_BY_FACADE:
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


def unique_intersections(origin: np.ndarray, direction: np.ndarray, face_triangles: list[list[tuple[np.ndarray, np.ndarray, np.ndarray]]]) -> int:
    distances = []
    for triangles in face_triangles:
        hits = [
            t
            for triangle in triangles
            if (t := ray_triangle_intersection(origin, direction, triangle)) is not None
        ]
        if hits:
            distances.append(min(hits))
    distances.sort()
    unique = []
    for distance in distances:
        if not unique or abs(distance - unique[-1]) > 1.0e-4:
            unique.append(distance)
    return len(unique)


def pretriangulated_faces(candidate: trees.Candidate) -> list[list[tuple[np.ndarray, np.ndarray, np.ndarray]]]:
    return [triangulate(face) for face in compare.canopy_faces(CANOPY_MODE, candidate)]


def crossed_ellipse_intersections(origin: np.ndarray, direction: np.ndarray, candidate: trees.Candidate) -> int:
    """Fast analytic ray test for the crossed two-ellipse canopy model."""
    horizontal_radius = compare.CROWN_DIAMETER_M / 2.0
    vertical_radius = (compare.TREE_HEIGHT_M - compare.CROWN_BOTTOM_M) / 2.0
    center_z = (compare.TREE_HEIGHT_M + compare.CROWN_BOTTOM_M) / 2.0

    hits: list[float] = []

    # East-west ellipse: vertical plane y = candidate.y, horizontal axis in x.
    if abs(direction[1]) > EPS:
        t = (candidate.y - origin[1]) / direction[1]
        if t > EPS:
            hit = origin + t * direction
            value = ((hit[0] - candidate.x) / horizontal_radius) ** 2 + ((hit[2] - center_z) / vertical_radius) ** 2
            if value <= 1.0 + 1.0e-8:
                hits.append(float(t))

    # North-south ellipse: vertical plane x = candidate.x, horizontal axis in y.
    if abs(direction[0]) > EPS:
        t = (candidate.x - origin[0]) / direction[0]
        if t > EPS:
            hit = origin + t * direction
            value = ((hit[1] - candidate.y) / horizontal_radius) ** 2 + ((hit[2] - center_z) / vertical_radius) ** 2
            if value <= 1.0 + 1.0e-8:
                hits.append(float(t))

    hits.sort()
    unique = []
    for distance in hits:
        if not unique or abs(distance - unique[-1]) > 1.0e-4:
            unique.append(distance)
    return len(unique)


def candidate_time_window_edges(candidates: list[trees.Candidate]) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    edge_index = 1
    for group in TIME_GROUPS:
        time_group = str(group["time_group"])
        tau = float(group["tree_transmittance"])
        per_surface_tau = compare.per_face_transmittance(CANOPY_MODE, tau)
        accumulator: dict[tuple[str, str], dict[str, object]] = {}
        active_times = 0
        for local_time in group["times"]:
            sun_vector, altitude, azimuth = solar_vector_enu(local_time)
            if altitude <= 0.0:
                continue
            active_times += 1
            samples = window_samples_by_time(sun_vector)
            for candidate in candidates:
                for sample in samples:
                    key = (candidate.position_id, sample.window_name)
                    item = accumulator.setdefault(
                        key,
                        {
                            "position_id": candidate.position_id,
                            "window_name": sample.window_name,
                            "facade": sample.facade,
                            "zone": sample.zone,
                            "floor": sample.floor,
                            "time_group": time_group,
                            "season": group["season"],
                            "tree_transmittance": tau,
                            "per_surface_tau": per_surface_tau,
                            "window_area_m2": sample.window_area_m2,
                            "beam_total": 0.0,
                            "beam_blocked": 0.0,
                            "area_total": 0.0,
                            "area_blocked": 0.0,
                            "sample_count": 0,
                            "hit_sample_count": 0,
                            "intersection_count": 0,
                        },
                    )
                    item["beam_total"] += sample.beam_weight
                    item["area_total"] += sample.area_weight
                    item["sample_count"] += 1
                    hits = crossed_ellipse_intersections(sample.point, sun_vector, candidate)
                    if hits <= 0:
                        continue
                    blocked = 1.0 - per_surface_tau**hits
                    item["beam_blocked"] += sample.beam_weight * blocked
                    item["area_blocked"] += sample.area_weight * blocked
                    item["hit_sample_count"] += 1
                    item["intersection_count"] += hits

        for item in accumulator.values():
            if active_times <= 0:
                continue
            facade = str(item["facade"])
            item["active_time_count"] = active_times
            item["beam_total"] = float(item["beam_total"]) / active_times
            item["beam_blocked"] = float(item["beam_blocked"]) / active_times
            item["area_total"] = float(item["area_total"]) / active_times
            item["area_blocked"] = float(item["area_blocked"]) / active_times
            item["raytrace_weight"] = item["beam_blocked"] * SHGC_BY_FACADE[facade]
            item["beam_blocked_fraction"] = item["beam_blocked"] / item["beam_total"] if item["beam_total"] else 0.0
            item["area_blocked_fraction"] = item["area_blocked"] / item["area_total"] if item["area_total"] else 0.0
            item["hit_sample_fraction"] = item["hit_sample_count"] / item["sample_count"] if item["sample_count"] else 0.0
            if item["raytrace_weight"] <= 1.0e-8:
                continue
            item["raytrace_edge_id"] = f"ray_twzt::{edge_index:07d}"
            rows.append(item)
            edge_index += 1
    return rows


def selected_position_ids(layout: pd.Series, position_ids: list[str]) -> list[str]:
    return [pid for pid in position_ids if int(layout.get(f"z_{pid}", 0)) == 1]


def layout_raytrace_summary(layouts: pd.DataFrame, candidates: list[trees.Candidate], edges: pd.DataFrame) -> pd.DataFrame:
    position_ids = [candidate.position_id for candidate in candidates]
    time_groups = sorted(edges["time_group"].dropna().unique())
    facades = ["South", "East", "West", "North"]
    zones = sorted(edges["zone"].dropna().unique())
    feature_columns = [
        "raytrace_hyperedge_count",
        "raytrace_total_weight",
        *[f"raytrace_weight_time_{group}" for group in time_groups],
        *[f"raytrace_weight_facade_{facade.lower()}" for facade in facades],
        *[f"raytrace_weight_zone_{safe_id(zone)}" for zone in zones],
    ]
    by_position = pd.DataFrame(0.0, index=position_ids, columns=feature_columns)
    by_position.loc[edges.groupby("position_id").size().index, "raytrace_hyperedge_count"] = edges.groupby("position_id").size()
    by_position.loc[edges.groupby("position_id")["raytrace_weight"].sum().index, "raytrace_total_weight"] = edges.groupby("position_id")["raytrace_weight"].sum()
    for group, sub in edges.groupby("time_group"):
        by_position.loc[sub.groupby("position_id")["raytrace_weight"].sum().index, f"raytrace_weight_time_{group}"] = sub.groupby("position_id")["raytrace_weight"].sum()
    for facade, sub in edges.groupby("facade"):
        by_position.loc[sub.groupby("position_id")["raytrace_weight"].sum().index, f"raytrace_weight_facade_{str(facade).lower()}"] = sub.groupby("position_id")["raytrace_weight"].sum()
    for zone, sub in edges.groupby("zone"):
        by_position.loc[sub.groupby("position_id")["raytrace_weight"].sum().index, f"raytrace_weight_zone_{safe_id(str(zone))}"] = sub.groupby("position_id")["raytrace_weight"].sum()

    z_matrix = layouts[[f"z_{pid}" for pid in position_ids]].to_numpy(dtype=float)
    values = z_matrix @ by_position.to_numpy(dtype=float)
    summary = pd.DataFrame(values, columns=feature_columns)
    summary["raytrace_hyperedge_count"] = summary["raytrace_hyperedge_count"].round().astype(int)
    return pd.concat(
        [
            layouts[["layout_id", "layout_name", "sample_type", "N_tree"]].reset_index(drop=True),
            summary.reset_index(drop=True),
        ],
        axis=1,
    )


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    candidates = trees.load_candidates(CANDIDATES_CSV)
    layouts = pd.read_csv(LAYOUTS_CSV)
    time_rows = [
        {
            "time_group": group["time_group"],
            "season": group["season"],
            "tree_transmittance": group["tree_transmittance"],
            "representative_times": ";".join(t.isoformat(sep=" ") for t in group["times"]),
            "time_count": len(group["times"]),
        }
        for group in TIME_GROUPS
    ]
    write_csv(OUT_DIR / "raytrace_time_groups.csv", time_rows)

    print("Tracing candidate tree-window-time rays...", flush=True)
    edges = candidate_time_window_edges(candidates)
    write_csv(OUT_DIR / "tree_window_time_raytrace_edges.csv", edges)
    edges_df = pd.DataFrame(edges)
    print(f"Raytrace candidate edges: {len(edges_df)}", flush=True)

    summary = layout_raytrace_summary(layouts, candidates, edges_df)
    summary.to_csv(OUT_DIR / "layout_raytrace_summary.csv", index=False, encoding="utf-8-sig")

    lines = [
        "# Raytrace hypergraph feature branch",
        "",
        "- This branch does not overwrite the main cumulative-geometric-potential hypergraph.",
        f"- Canopy model: {CANOPY_MODE}.",
        f"- Window sampling: {SAMPLES_U} x {SAMPLES_V} points per window per representative time.",
        f"- Candidate tree-window-time raytrace edges: {len(edges_df)}.",
        f"- Layout summaries: {len(summary)}.",
        "",
        "## Files",
        "",
        "- data/raytrace_hypergraph/raytrace_time_groups.csv",
        "- data/raytrace_hypergraph/tree_window_time_raytrace_edges.csv",
        "- data/raytrace_hypergraph/layout_raytrace_summary.csv",
    ]
    (REPORT_DIR / "raytrace_hypergraph_feature_summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Wrote raytrace summary to: {OUT_DIR / 'layout_raytrace_summary.csv'}")


if __name__ == "__main__":
    main()
