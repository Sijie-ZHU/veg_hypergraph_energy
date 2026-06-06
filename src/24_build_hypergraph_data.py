"""Build first-version dynamic hypergraph data for vegetation layouts.

This version constructs a physically interpretable *geometric potential*
hypergraph. It does not yet perform hourly ray tracing. The main edge weights
are cumulative proxy weights based on tree-window alignment, facade-facing
distance, vertical reach, window SHGC, time-group orientation importance, and
seasonal tree transmittance. An overlap-aware saturation weight is also written
as a sensitivity field, but it is not used as the main M7 surrogate input.

Outputs under data/hypergraph:
- hypergraph_nodes.csv
- hypergraph_static_edges.csv
- hypergraph_time_groups.csv
- window_facade_zone_mapping.csv
- tree_window_time_potential_edges.csv
- layout_tree_activation.csv
- layout_dynamic_hyperedges.csv
- layout_hyperedge_summary.csv
- hypergraph_metadata.json

Outputs under outputs/reports:
- hypergraph_data_construction_summary.md
"""

from __future__ import annotations

import csv
import importlib.util
import json
import math
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
IDF_PATH = PROJECT_ROOT / "data" / "prototype" / "medium_office_base.idf"
CANDIDATES_CSV = PROJECT_ROOT / "data" / "processed" / "candidate_positions.csv"
LAYOUTS_CSV = PROJECT_ROOT / "data" / "processed" / "layout_samples.csv"
RESULTS_CSV = PROJECT_ROOT / "outputs" / "tables" / "eplus_results_all_samples.csv"
HYPERGRAPH_DIR = PROJECT_ROOT / "data" / "hypergraph"
REPORT_DIR = PROJECT_ROOT / "outputs" / "reports"

TREE_HEIGHT_M = 9.0
CROWN_BOTTOM_M = 2.5
CROWN_DIAMETER_M = 6.0
CROWN_RADIUS_M = CROWN_DIAMETER_M / 2.0
CROWN_TOP_M = TREE_HEIGHT_M
CROWN_CENTER_Z_M = (TREE_HEIGHT_M + CROWN_BOTTOM_M) / 2.0

EDGE_WEIGHT_THRESHOLD = 0.0025

SHGC_BY_FACADE = {
    "South": 0.35,
    "East": 0.35,
    "West": 0.35,
    "North": 0.40,
}

TIME_GROUPS = [
    {
        "time_group_id": "cooling_daytime",
        "label": "Cooling season daytime",
        "season": "cooling",
        "tree_transmittance": 0.15,
        "orientation_factor": {"South": 0.70, "East": 0.55, "West": 0.70, "North": 0.05},
    },
    {
        "time_group_id": "summer_afternoon",
        "label": "Summer afternoon",
        "season": "cooling",
        "tree_transmittance": 0.15,
        "orientation_factor": {"South": 0.45, "East": 0.08, "West": 1.00, "North": 0.03},
    },
    {
        "time_group_id": "peak_cooling_hours",
        "label": "Peak cooling hours",
        "season": "cooling",
        "tree_transmittance": 0.15,
        "orientation_factor": {"South": 0.55, "East": 0.25, "West": 0.90, "North": 0.03},
    },
    {
        "time_group_id": "heating_daytime",
        "label": "Heating season daytime",
        "season": "heating",
        "tree_transmittance": 0.60,
        "orientation_factor": {"South": 1.00, "East": 0.45, "West": 0.45, "North": 0.05},
    },
    {
        "time_group_id": "winter_sunny_hours",
        "label": "Winter sunny hours",
        "season": "heating",
        "tree_transmittance": 0.60,
        "orientation_factor": {"South": 1.00, "East": 0.35, "West": 0.35, "North": 0.03},
    },
    {
        "time_group_id": "occupied_hours",
        "label": "Annual occupied hours",
        "season": "annual",
        "tree_transmittance": 0.35,
        "orientation_factor": {"South": 0.55, "East": 0.45, "West": 0.45, "North": 0.04},
    },
]


@dataclass(frozen=True)
class Candidate:
    position_id: str
    facade: str
    facade_primary: str
    adjacent_facades: str
    distance_layer: str
    x: float
    y: float
    z: float
    distance_to_facade: float
    corner_south_distance: float
    corner_north_distance: float
    corner_side_distance: float
    sequence_on_facade: int
    position_type: str
    corner_label: str
    influence_south: int
    influence_east: int
    influence_west: int
    influence_north: int


@dataclass(frozen=True)
class WindowRecord:
    window_id: str
    window_name: str
    parent_surface: str
    facade: str
    zone: str
    floor: str
    x_center: float
    y_center: float
    z_center: float
    z_min: float
    z_max: float
    u_min: float
    u_max: float
    u_center: float
    width_m: float
    height_m: float
    area_m2: float
    shgc: float


def load_module(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot import module from {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


viz = load_module(PROJECT_ROOT / "src" / "04_visualize_prototype.py", "prototype_viz_for_hypergraph")


def safe_id(text: str) -> str:
    allowed = []
    for char in text:
        if char.isalnum():
            allowed.append(char)
        else:
            allowed.append("_")
    return "_".join(part for part in "".join(allowed).strip("_").split("_") if part)


def read_csv_dicts(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def write_csv_dicts(path: Path, rows: list[dict[str, object]], fieldnames: list[str] | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if fieldnames is None:
        seen: set[str] = set()
        fieldnames = []
        for row in rows:
            for key in row:
                if key not in seen:
                    seen.add(key)
                    fieldnames.append(key)
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def to_float(value: str, default: float = 0.0) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def to_int(value: str, default: int = 0) -> int:
    try:
        return int(float(value))
    except (TypeError, ValueError):
        return default


def load_candidates() -> list[Candidate]:
    rows = read_csv_dicts(CANDIDATES_CSV)
    candidates = [
        Candidate(
            position_id=row["position_id"],
            facade=row["facade"],
            facade_primary=row.get("facade_primary", row["facade"]),
            adjacent_facades=row.get("adjacent_facades", row["facade"]),
            distance_layer=row["distance_layer"],
            x=to_float(row["x"]),
            y=to_float(row["y"]),
            z=to_float(row["z"]),
            distance_to_facade=to_float(row["distance_to_facade"]),
            corner_south_distance=to_float(row.get("corner_south_distance", "")),
            corner_north_distance=to_float(row.get("corner_north_distance", "")),
            corner_side_distance=to_float(row.get("corner_side_distance", "")),
            sequence_on_facade=to_int(row["sequence_on_facade"]),
            position_type=row["position_type"],
            corner_label=row.get("corner_label", ""),
            influence_south=to_int(row.get("influence_south", "0")),
            influence_east=to_int(row.get("influence_east", "0")),
            influence_west=to_int(row.get("influence_west", "0")),
            influence_north=to_int(row.get("influence_north", "0")),
        )
        for row in rows
    ]
    return candidates


def floor_from_zone(zone: str) -> str:
    lowered = zone.lower()
    if "bot" in lowered or "bottom" in lowered:
        return "bottom"
    if "mid" in lowered:
        return "middle"
    if "top" in lowered:
        return "top"
    return "unknown"


def projection_values(vertices: list[tuple[float, float, float]], facade: str) -> list[float]:
    if facade in {"South", "North"}:
        return [vertex[0] for vertex in vertices]
    return [vertex[1] for vertex in vertices]


def window_records() -> list[WindowRecord]:
    objects = viz.parse_idf(IDF_PATH)
    building_surfaces, fenestration_surfaces = viz.parse_surfaces(objects)
    parent_by_name = {surface.name: surface for surface in building_surfaces}
    windows = []
    for window in fenestration_surfaces:
        if window.surface_type.lower() != "window":
            continue
        parent = parent_by_name.get(window.parent)
        if parent is None:
            continue
        facade = viz.surface_orientation_from_name(parent.name)
        if facade not in {"South", "East", "West", "North"}:
            continue
        xs = [vertex[0] for vertex in window.vertices]
        ys = [vertex[1] for vertex in window.vertices]
        zs = [vertex[2] for vertex in window.vertices]
        us = projection_values(window.vertices, facade)
        width = max(us) - min(us)
        height = max(zs) - min(zs)
        windows.append(
            WindowRecord(
                window_id=f"window::{safe_id(window.name)}",
                window_name=window.name,
                parent_surface=parent.name,
                facade=facade,
                zone=parent.zone,
                floor=floor_from_zone(parent.zone),
                x_center=sum(xs) / len(xs),
                y_center=sum(ys) / len(ys),
                z_center=sum(zs) / len(zs),
                z_min=min(zs),
                z_max=max(zs),
                u_min=min(us),
                u_max=max(us),
                u_center=sum(us) / len(us),
                width_m=width,
                height_m=height,
                area_m2=window.area,
                shgc=SHGC_BY_FACADE[facade],
            )
        )
    return sorted(windows, key=lambda row: row.window_id)


def all_zone_names() -> list[str]:
    objects = viz.parse_idf(IDF_PATH)
    building_surfaces, _ = viz.parse_surfaces(objects)
    return sorted(
        {
            surface.zone
            for surface in building_surfaces
            if surface.zone and "plenum" not in surface.zone.lower()
        }
    )


def tree_node_id(position_id: str) -> str:
    return f"tree::{position_id}"


def facade_node_id(facade: str) -> str:
    return f"facade::{facade}"


def zone_node_id(zone: str) -> str:
    return f"zone::{safe_id(zone)}"


def time_node_id(time_group_id: str) -> str:
    return f"time::{time_group_id}"


def build_nodes(candidates: list[Candidate], windows: list[WindowRecord], zone_names: list[str]) -> list[dict[str, object]]:
    nodes: list[dict[str, object]] = []
    for candidate in candidates:
        nodes.append(
            {
                "node_id": tree_node_id(candidate.position_id),
                "node_type": "tree",
                "label": candidate.position_id,
                "position_id": candidate.position_id,
                "facade": candidate.facade,
                "facade_primary": candidate.facade_primary,
                "adjacent_facades": candidate.adjacent_facades,
                "distance_layer": candidate.distance_layer,
                "x": candidate.x,
                "y": candidate.y,
                "z": candidate.z,
                "distance_to_facade": candidate.distance_to_facade,
                "corner_south_distance": candidate.corner_south_distance,
                "corner_north_distance": candidate.corner_north_distance,
                "corner_side_distance": candidate.corner_side_distance,
                "tree_height_m": TREE_HEIGHT_M,
                "crown_bottom_m": CROWN_BOTTOM_M,
                "crown_diameter_m": CROWN_DIAMETER_M,
                "position_type": candidate.position_type,
                "corner_label": candidate.corner_label,
                "influence_south": candidate.influence_south,
                "influence_east": candidate.influence_east,
                "influence_west": candidate.influence_west,
                "influence_north": candidate.influence_north,
            }
        )
    for window in windows:
        nodes.append(
            {
                "node_id": window.window_id,
                "node_type": "window",
                "label": window.window_name,
                "window_name": window.window_name,
                "parent_surface": window.parent_surface,
                "facade": window.facade,
                "zone": window.zone,
                "floor": window.floor,
                "x": window.x_center,
                "y": window.y_center,
                "z": window.z_center,
                "area_m2": window.area_m2,
                "width_m": window.width_m,
                "height_m": window.height_m,
                "shgc": window.shgc,
            }
        )
    for facade in ["South", "East", "West", "North"]:
        nodes.append({"node_id": facade_node_id(facade), "node_type": "facade", "label": facade, "facade": facade})
    for zone in zone_names:
        nodes.append(
            {
                "node_id": zone_node_id(zone),
                "node_type": "zone",
                "label": zone,
                "zone": zone,
                "floor": floor_from_zone(zone),
                "zone_category": viz.zone_category(zone),
            }
        )
    for group in TIME_GROUPS:
        nodes.append(
            {
                "node_id": time_node_id(group["time_group_id"]),
                "node_type": "time_group",
                "label": group["label"],
                "time_group": group["time_group_id"],
                "season": group["season"],
                "tree_transmittance": group["tree_transmittance"],
            }
        )
    return nodes


def build_time_group_table() -> list[dict[str, object]]:
    rows = []
    for group in TIME_GROUPS:
        row = {
            "time_group_id": group["time_group_id"],
            "node_id": time_node_id(group["time_group_id"]),
            "label": group["label"],
            "season": group["season"],
            "tree_transmittance": group["tree_transmittance"],
        }
        for facade, factor in group["orientation_factor"].items():
            row[f"orientation_factor_{facade.lower()}"] = factor
        rows.append(row)
    return rows


def build_static_edges(windows: list[WindowRecord]) -> list[dict[str, object]]:
    edges = []
    for index, window in enumerate(windows, start=1):
        edges.append(
            {
                "static_edge_id": f"static_window_facade_zone::{index:04d}",
                "edge_type": "window_facade_zone",
                "window_node_id": window.window_id,
                "facade_node_id": facade_node_id(window.facade),
                "zone_node_id": zone_node_id(window.zone),
                "window_name": window.window_name,
                "facade": window.facade,
                "zone": window.zone,
                "area_m2": window.area_m2,
                "shgc": window.shgc,
            }
        )
    return edges


def build_window_mapping(windows: list[WindowRecord]) -> list[dict[str, object]]:
    return [
        {
            "window_node_id": window.window_id,
            "window_name": window.window_name,
            "parent_surface": window.parent_surface,
            "facade_node_id": facade_node_id(window.facade),
            "facade": window.facade,
            "zone_node_id": zone_node_id(window.zone),
            "zone": window.zone,
            "floor": window.floor,
            "x_center": window.x_center,
            "y_center": window.y_center,
            "z_center": window.z_center,
            "z_min": window.z_min,
            "z_max": window.z_max,
            "u_min": window.u_min,
            "u_max": window.u_max,
            "u_center": window.u_center,
            "width_m": window.width_m,
            "height_m": window.height_m,
            "area_m2": window.area_m2,
            "shgc": window.shgc,
        }
        for window in windows
    ]


def is_tree_in_front(candidate: Candidate, window: WindowRecord) -> bool:
    margin = 0.1
    if window.facade == "South":
        return candidate.y < window.y_center - margin
    if window.facade == "North":
        return candidate.y > window.y_center + margin
    if window.facade == "East":
        return candidate.x > window.x_center + margin
    if window.facade == "West":
        return candidate.x < window.x_center - margin
    return False


def facade_distance(candidate: Candidate, window: WindowRecord) -> float:
    if window.facade in {"South", "North"}:
        return abs(candidate.y - window.y_center)
    return abs(candidate.x - window.x_center)


def tree_u_coordinate(candidate: Candidate, facade: str) -> float:
    if facade in {"South", "North"}:
        return candidate.x
    return candidate.y


def lateral_alignment(candidate: Candidate, window: WindowRecord) -> tuple[float, float]:
    tree_u = tree_u_coordinate(candidate, window.facade)
    raw_offset = abs(tree_u - window.u_center)
    lateral_gap = max(0.0, raw_offset - (window.width_m / 2.0 + CROWN_RADIUS_M))
    alignment = math.exp(-((lateral_gap / 3.0) ** 2))
    return alignment, raw_offset


def vertical_factors(window: WindowRecord) -> tuple[float, float]:
    overlap = max(0.0, min(window.z_max, CROWN_TOP_M) - max(window.z_min, CROWN_BOTTOM_M))
    overlap_fraction = overlap / max(window.height_m, 1e-9)
    if window.z_center <= CROWN_TOP_M:
        reach = 1.0
    else:
        reach = math.exp(-(((window.z_center - CROWN_TOP_M) / 2.5) ** 2))
    return overlap_fraction, reach


def distance_factor(distance_m: float) -> float:
    return 1.0 / (1.0 + (distance_m / 10.0) ** 2)


def tree_window_geometry(candidate: Candidate, window: WindowRecord) -> dict[str, float] | None:
    if not is_tree_in_front(candidate, window):
        return None
    alignment, raw_offset = lateral_alignment(candidate, window)
    perpendicular = facade_distance(candidate, window)
    dist_factor = distance_factor(perpendicular)
    overlap_fraction, vertical_reach = vertical_factors(window)
    geometric_factor = alignment * dist_factor * vertical_reach
    if geometric_factor <= 0.001:
        return None
    return {
        "raw_lateral_offset_m": raw_offset,
        "perpendicular_distance_m": perpendicular,
        "lateral_alignment": alignment,
        "distance_factor": dist_factor,
        "vertical_overlap_fraction": overlap_fraction,
        "vertical_reach_factor": vertical_reach,
        "geometric_factor": geometric_factor,
    }


def build_potential_edges(candidates: list[Candidate], windows: list[WindowRecord]) -> list[dict[str, object]]:
    rows = []
    edge_index = 1
    for candidate in candidates:
        for window in windows:
            geom = tree_window_geometry(candidate, window)
            if geom is None:
                continue
            for group in TIME_GROUPS:
                orientation_factor = group["orientation_factor"][window.facade]
                tau = float(group["tree_transmittance"])
                weight = window.area_m2 * geom["geometric_factor"] * orientation_factor * (1.0 - tau) * window.shgc
                if weight < EDGE_WEIGHT_THRESHOLD:
                    continue
                rows.append(
                    {
                        "potential_edge_id": f"potential_twzt::{edge_index:07d}",
                        "edge_type": "tree_window_zone_time_potential",
                        "tree_node_id": tree_node_id(candidate.position_id),
                        "window_node_id": window.window_id,
                        "facade_node_id": facade_node_id(window.facade),
                        "zone_node_id": zone_node_id(window.zone),
                        "time_node_id": time_node_id(group["time_group_id"]),
                        "position_id": candidate.position_id,
                        "candidate_facade": candidate.facade,
                        "candidate_adjacent_facades": candidate.adjacent_facades,
                        "candidate_position_type": candidate.position_type,
                        "candidate_corner_label": candidate.corner_label,
                        "candidate_influence_south": candidate.influence_south,
                        "candidate_influence_east": candidate.influence_east,
                        "candidate_influence_west": candidate.influence_west,
                        "candidate_influence_north": candidate.influence_north,
                        "window_name": window.window_name,
                        "facade": window.facade,
                        "zone": window.zone,
                        "floor": window.floor,
                        "time_group": group["time_group_id"],
                        "season": group["season"],
                        "tree_transmittance": tau,
                        "one_minus_tau": 1.0 - tau,
                        "orientation_time_factor": orientation_factor,
                        "shgc": window.shgc,
                        "window_area_m2": window.area_m2,
                        "weight": weight,
                        **geom,
                    }
                )
                edge_index += 1
    return rows


def selected_position_ids(layout: dict[str, str], candidates: list[Candidate]) -> list[str]:
    selected = []
    for candidate in candidates:
        if str(layout.get(f"z_{candidate.position_id}", "0")).strip() == "1":
            selected.append(candidate.position_id)
    return selected


def build_activation_table(layouts: list[dict[str, str]], candidates: list[Candidate]) -> list[dict[str, object]]:
    rows = []
    for layout in layouts:
        selected = set(selected_position_ids(layout, candidates))
        for candidate in candidates:
            if candidate.position_id not in selected:
                continue
            rows.append(
                {
                    "layout_id": layout["layout_id"],
                    "layout_name": layout["layout_name"],
                    "sample_type": layout["sample_type"],
                    "N_tree": layout["N_tree"],
                    "tree_node_id": tree_node_id(candidate.position_id),
                    "position_id": candidate.position_id,
                    "facade": candidate.facade,
                    "facade_primary": candidate.facade_primary,
                    "adjacent_facades": candidate.adjacent_facades,
                    "distance_layer": candidate.distance_layer,
                    "x": candidate.x,
                    "y": candidate.y,
                    "position_type": candidate.position_type,
                    "corner_label": candidate.corner_label,
                    "influence_south": candidate.influence_south,
                    "influence_east": candidate.influence_east,
                    "influence_west": candidate.influence_west,
                    "influence_north": candidate.influence_north,
                    "selected": 1,
                }
            )
    return rows


def build_dynamic_edges(layouts: list[dict[str, str]], candidates: list[Candidate], potential_edges: list[dict[str, object]]) -> list[dict[str, object]]:
    potential_by_position: dict[str, list[dict[str, object]]] = defaultdict(list)
    for edge in potential_edges:
        potential_by_position[str(edge["position_id"])].append(edge)

    rows = []
    edge_index = 1
    for layout in layouts:
        selected = selected_position_ids(layout, candidates)
        grouped_edges: dict[tuple[str, str], list[dict[str, object]]] = defaultdict(list)
        for position_id in selected:
            for edge in potential_by_position[position_id]:
                grouped_edges[(str(edge["window_name"]), str(edge["time_group"]))].append(edge)

        for edges in grouped_edges.values():
            raw_total = sum(float(edge["weight"]) for edge in edges)
            first = edges[0]
            cap = (
                float(first["window_area_m2"])
                * float(first["orientation_time_factor"])
                * float(first["one_minus_tau"])
                * float(first["shgc"])
            )
            unshaded_fraction = 1.0
            for edge in edges:
                geom = min(1.0, max(0.0, float(edge["geometric_factor"])))
                unshaded_fraction *= 1.0 - geom
            union_geometric_factor = 1.0 - unshaded_fraction
            union_total = cap * union_geometric_factor
            correction_factor = 1.0 if raw_total <= 0.0 else min(1.0, union_total / raw_total)

            for edge in edges:
                corrected_weight = float(edge["weight"]) * correction_factor
                dynamic = {
                    "layout_hyperedge_id": f"layout_twzt::{edge_index:09d}",
                    "layout_id": layout["layout_id"],
                    "layout_name": layout["layout_name"],
                    "sample_type": layout["sample_type"],
                    "N_tree": layout["N_tree"],
                    "orientation_pattern": layout.get("orientation_pattern", ""),
                    "distance_pattern": layout.get("distance_pattern", ""),
                }
                dynamic.update(edge)
                dynamic["raw_weight"] = edge["weight"]
                dynamic["overlap_corrected_weight"] = corrected_weight
                dynamic["same_window_time_tree_count"] = len(edges)
                dynamic["window_time_raw_weight"] = raw_total
                dynamic["window_time_union_weight"] = union_total
                dynamic["overlap_correction_factor"] = correction_factor
                dynamic["union_geometric_factor"] = union_geometric_factor
                rows.append(dynamic)
                edge_index += 1
    return rows


def build_layout_edge_summary(layouts: list[dict[str, str]], dynamic_edges: list[dict[str, object]]) -> list[dict[str, object]]:
    grouped: dict[str, list[dict[str, object]]] = defaultdict(list)
    for edge in dynamic_edges:
        grouped[str(edge["layout_id"])].append(edge)

    rows = []
    for layout in sorted(layouts, key=lambda row: row["layout_id"]):
        layout_id = layout["layout_id"]
        edges = grouped.get(layout_id, [])
        by_time = defaultdict(float)
        by_facade = defaultdict(float)
        by_zone = defaultdict(float)
        raw_total = 0.0
        corrected_total = 0.0
        for edge in edges:
            weight = float(edge["weight"])
            raw_total += weight
            corrected_total += float(edge.get("overlap_corrected_weight", edge["weight"]))
            by_time[str(edge["time_group"])] += weight
            by_facade[str(edge["facade"])] += weight
            by_zone[str(edge["zone"])] += weight
        base = {
            "layout_id": layout_id,
            "layout_name": layout["layout_name"],
            "sample_type": layout["sample_type"],
            "N_tree": layout["N_tree"],
            "hyperedge_count": len(edges),
            "total_weight": raw_total,
            "overlap_corrected_total_weight": corrected_total,
            "overlap_correction_ratio": 1.0 if raw_total <= 0.0 else corrected_total / raw_total,
        }
        for group in TIME_GROUPS:
            base[f"weight_time_{group['time_group_id']}"] = by_time[group["time_group_id"]]
        for facade in ["South", "East", "West", "North"]:
            base[f"weight_facade_{facade.lower()}"] = by_facade[facade]
        for zone, weight in sorted(by_zone.items()):
            base[f"weight_zone_{safe_id(zone)}"] = weight
        rows.append(base)
    return rows


def pearson(x: list[float], y: list[float]) -> float:
    pairs = [(a, b) for a, b in zip(x, y) if not math.isnan(a) and not math.isnan(b)]
    if len(pairs) < 3:
        return math.nan
    xs = [pair[0] for pair in pairs]
    ys = [pair[1] for pair in pairs]
    x_mean = sum(xs) / len(xs)
    y_mean = sum(ys) / len(ys)
    numerator = sum((a - x_mean) * (b - y_mean) for a, b in pairs)
    denominator_x = math.sqrt(sum((a - x_mean) ** 2 for a in xs))
    denominator_y = math.sqrt(sum((b - y_mean) ** 2 for b in ys))
    if denominator_x == 0 or denominator_y == 0:
        return math.nan
    return numerator / (denominator_x * denominator_y)


def compute_weight_energy_correlations(summary: list[dict[str, object]]) -> list[dict[str, object]]:
    nonbaseline = [row for row in summary if str(row["layout_id"]) != "L0000"]
    pairs = [
        ("total_weight", "annual_total_hvac_kwh_pct_change", "higher potential weight should reduce total HVAC"),
        ("weight_time_cooling_daytime", "annual_cooling_kwh_pct_change", "cooling-time weight vs annual cooling"),
        ("weight_time_peak_cooling_hours", "peak_cooling_kw_pct_change", "peak-time weight vs peak cooling"),
        ("weight_time_heating_daytime", "annual_heating_kwh_pct_change", "heating-time weight vs heating penalty"),
        ("weight_time_winter_sunny_hours", "annual_heating_kwh_pct_change", "winter-sunny weight vs heating penalty"),
        ("weight_facade_south", "annual_heating_kwh_pct_change", "south weight vs heating penalty"),
        ("weight_facade_west", "peak_cooling_kw_pct_change", "west weight vs peak cooling"),
    ]
    rows = []
    for weight_col, target_col, interpretation in pairs:
        weight_values = [to_float(str(row.get(weight_col, "")), math.nan) for row in nonbaseline]
        target_values = [to_float(str(row.get(target_col, "")), math.nan) for row in nonbaseline]
        rows.append(
            {
                "weight_feature": weight_col,
                "target_metric": target_col,
                "pearson_r": pearson(weight_values, target_values),
                "interpretation": interpretation,
            }
        )
    return rows


def enrich_summary_with_results(summary: list[dict[str, object]]) -> list[dict[str, object]]:
    if not RESULTS_CSV.exists():
        return summary
    results = {row["layout_id"]: row for row in read_csv_dicts(RESULTS_CSV)}
    result_cols = [
        "annual_cooling_kwh_pct_change",
        "annual_heating_kwh_pct_change",
        "annual_total_hvac_kwh_pct_change",
        "peak_cooling_kw_pct_change",
    ]
    for row in summary:
        result = results.get(str(row["layout_id"]), {})
        for col in result_cols:
            row[col] = result.get(col, "")
    return summary


def write_metadata(
    nodes: list[dict[str, object]],
    static_edges: list[dict[str, object]],
    potential_edges: list[dict[str, object]],
    activation: list[dict[str, object]],
    dynamic_edges: list[dict[str, object]],
    layouts: list[dict[str, str]],
    correlations: list[dict[str, object]],
) -> dict[str, object]:
    node_counts = Counter(str(row["node_type"]) for row in nodes)
    edge_counts_by_time = Counter(str(row["time_group"]) for row in dynamic_edges)
    edge_counts_by_facade = Counter(str(row["facade"]) for row in dynamic_edges)
    metadata = {
        "description": "First-version dynamic hypergraph data using cumulative geometric-potential tree-window-zone-time weights.",
        "source_idf_relative": str(IDF_PATH.relative_to(PROJECT_ROOT)),
        "layout_count": len(layouts),
        "node_count": len(nodes),
        "node_counts_by_type": dict(node_counts),
        "static_edge_count": len(static_edges),
        "tree_window_time_potential_edge_count": len(potential_edges),
        "layout_tree_activation_count": len(activation),
        "layout_dynamic_hyperedge_count": len(dynamic_edges),
        "dynamic_edge_counts_by_time_group": dict(edge_counts_by_time),
        "dynamic_edge_counts_by_facade": dict(edge_counts_by_facade),
        "weight_energy_correlations": correlations,
        "tree_model": {
            "height_m": TREE_HEIGHT_M,
            "crown_bottom_m": CROWN_BOTTOM_M,
            "crown_diameter_m": CROWN_DIAMETER_M,
            "energyplus_geometry": "crossed two vertical ellipse faces",
        },
        "overlap_sensitivity_weight": (
            "For active edges sharing the same layout, window, and time group, "
            "single-tree geometric factors g_i are combined as 1 - product(1 - g_i). "
            "The resulting saturation weight is written as overlap_corrected_weight "
            "and overlap_corrected_total_weight for sensitivity analysis only."
        ),
        "edge_weight_formula": (
            "weight = window_area_m2 * geometric_factor * orientation_time_factor "
            "* (1 - tree_transmittance) * SHGC"
        ),
        "overlap_sensitivity_formula": (
            "overlap_corrected_window_time_weight = window_area_m2 * orientation_time_factor "
            "* (1 - tree_transmittance) * SHGC * (1 - product_i(1 - geometric_factor_i))"
        ),
        "geometric_factor_formula": "lateral_alignment * distance_factor * vertical_reach_factor",
        "edge_weight_threshold": EDGE_WEIGHT_THRESHOLD,
        "time_groups": TIME_GROUPS,
    }
    (HYPERGRAPH_DIR / "hypergraph_metadata.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return metadata


def write_report(metadata: dict[str, object], summary: list[dict[str, object]]) -> None:
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    node_counts = metadata["node_counts_by_type"]
    top_weight = sorted(summary, key=lambda row: float(row["total_weight"]), reverse=True)[:5]
    correlations = metadata.get("weight_energy_correlations", [])
    lines = [
        "# Hypergraph Data Construction Summary",
        "",
        "## Scope",
        "",
        "- Version: cumulative geometric-potential dynamic hypergraph.",
        f"- Layouts: {metadata['layout_count']}",
        f"- Nodes: {metadata['node_count']} ({node_counts})",
        f"- Static window-facade-zone edges: {metadata['static_edge_count']}",
        f"- Candidate tree-window-time potential edges: {metadata['tree_window_time_potential_edge_count']}",
        f"- Active layout dynamic hyperedges: {metadata['layout_dynamic_hyperedge_count']}",
        "",
        "## Node Types",
        "",
        "- Tree nodes: candidate planting positions.",
        "- Window nodes: EnergyPlus fenestration surfaces, mapped to parent facade and thermal zone.",
        "- Facade nodes: South, East, West, North.",
        "- Zone nodes: perimeter and core thermal zones extracted from the IDF.",
        "- Time-group nodes: aggregated seasonal/diurnal groups used for dynamic hyperedges.",
        "",
        "## Dynamic Hyperedge Definition",
        "",
        "`{tree_i, window_j, facade_k, zone_m, time_g}`",
        "",
        "The first-version edge weight is:",
        "",
        "`window_area * geometric_factor * orientation_time_factor * (1 - tau) * SHGC`",
        "",
        "where `geometric_factor = lateral_alignment * distance_factor * vertical_reach_factor`.",
        "The main layout-level feature uses cumulative geometric potential. As a sensitivity output, active trees that influence the same window and time group are also saturation-corrected with",
        "",
        "`g_union = 1 - product_i(1 - g_i)`",
        "",
        "rather than simple summation. This saturation-corrected weight is retained for comparison but is not used as the main surrogate feature.",
        "The main weight is a proxy for cumulative shading importance and is intended to be replaced or calibrated by hourly ray tracing later.",
        "",
        "## Highest Total Potential-Weight Layouts",
        "",
    ]
    for row in top_weight:
        lines.append(
            f"- {row['layout_id']} ({row['layout_name']}), N={row['N_tree']}, "
            f"hyperedges={row['hyperedge_count']}, total_weight={float(row['total_weight']):.3f}"
        )
    lines.extend(["", "## Weight-Energy Sanity Correlations", ""])
    for row in correlations:
        lines.append(
            f"- {row['weight_feature']} vs {row['target_metric']}: "
            f"Pearson r={float(row['pearson_r']):+.3f}"
        )
    lines.extend(
        [
            "",
            "## Key Files",
            "",
            "- `data/hypergraph/hypergraph_nodes.csv`",
            "- `data/hypergraph/hypergraph_static_edges.csv`",
            "- `data/hypergraph/window_facade_zone_mapping.csv`",
            "- `data/hypergraph/tree_window_time_potential_edges.csv`",
            "- `data/hypergraph/layout_tree_activation.csv`",
            "- `data/hypergraph/layout_dynamic_hyperedges.csv`",
            "- `data/hypergraph/layout_hyperedge_summary.csv`",
            "- `data/hypergraph/hypergraph_metadata.json`",
        ]
    )
    (REPORT_DIR / "hypergraph_data_construction_summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    HYPERGRAPH_DIR.mkdir(parents=True, exist_ok=True)
    candidates = load_candidates()
    windows = window_records()
    zones = all_zone_names()
    layouts = read_csv_dicts(LAYOUTS_CSV)

    nodes = build_nodes(candidates, windows, zones)
    time_groups = build_time_group_table()
    static_edges = build_static_edges(windows)
    mapping = build_window_mapping(windows)
    potential_edges = build_potential_edges(candidates, windows)
    activation = build_activation_table(layouts, candidates)
    dynamic_edges = build_dynamic_edges(layouts, candidates, potential_edges)
    summary = enrich_summary_with_results(build_layout_edge_summary(layouts, dynamic_edges))
    correlations = compute_weight_energy_correlations(summary)

    write_csv_dicts(HYPERGRAPH_DIR / "hypergraph_nodes.csv", nodes)
    write_csv_dicts(HYPERGRAPH_DIR / "hypergraph_time_groups.csv", time_groups)
    write_csv_dicts(HYPERGRAPH_DIR / "hypergraph_static_edges.csv", static_edges)
    write_csv_dicts(HYPERGRAPH_DIR / "window_facade_zone_mapping.csv", mapping)
    write_csv_dicts(HYPERGRAPH_DIR / "tree_window_time_potential_edges.csv", potential_edges)
    write_csv_dicts(HYPERGRAPH_DIR / "layout_tree_activation.csv", activation)
    write_csv_dicts(HYPERGRAPH_DIR / "layout_dynamic_hyperedges.csv", dynamic_edges)
    write_csv_dicts(HYPERGRAPH_DIR / "layout_hyperedge_summary.csv", summary)
    write_csv_dicts(HYPERGRAPH_DIR / "hypergraph_weight_energy_correlations.csv", correlations)

    metadata = write_metadata(nodes, static_edges, potential_edges, activation, dynamic_edges, layouts, correlations)
    write_report(metadata, summary)

    print(f"Nodes: {len(nodes)}")
    print(f"Window-facade-zone static edges: {len(static_edges)}")
    print(f"Potential tree-window-time edges: {len(potential_edges)}")
    print(f"Layout-tree activations: {len(activation)}")
    print(f"Layout dynamic hyperedges: {len(dynamic_edges)}")
    print(f"Summary: {HYPERGRAPH_DIR / 'layout_hyperedge_summary.csv'}")
    print(f"Report: {REPORT_DIR / 'hypergraph_data_construction_summary.md'}")


if __name__ == "__main__":
    main()
