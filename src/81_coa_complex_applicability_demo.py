"""Build a small applicability demonstration on the CoA complex office prototype.

The CoA prototype is not used to retrain the main surrogate. It is used as a
compact external demonstration that the geometry parser, tree-candidate
generation, crossed-ellipse tree model, and EnergyPlus verification workflow can
be applied to a more detailed room-outline office model.
"""

from __future__ import annotations

import csv
import json
import math
import re
import shutil
import sqlite3
import subprocess
import time
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.collections import LineCollection, PolyCollection


PROJECT_ROOT = Path(__file__).resolve().parents[1]
WORK_ROOT = PROJECT_ROOT.parent
SOURCE_IDF = WORK_ROOT / "output" / "CoA_Nanjing_2015_from_DeST_room_outline_clean.idf"
SOURCE_SCHEDULE = WORK_ROOT / "output" / "CoA_Nanjing_2015_room_outline_schedules.csv"
SOURCE_EPW = WORK_ROOT / "TMYx" / "CHN_JS_Nanjing.582380_TMYx.2009-2023.epw"
ENERGYPLUS_EXE = Path(r"E:\EnergyPlusV22-1-0\energyplus.exe")
RUN_ROOT = Path(r"E:\eplus_runs\coa_complex_demo")

DATA_DIR = PROJECT_ROOT / "data" / "complex_geometry" / "coa"
IDF_DIR = DATA_DIR / "simulation_idfs"
TABLE_DIR = PROJECT_ROOT / "outputs" / "tables"
FIG_DIR = PROJECT_ROOT / "outputs" / "figures"

CANDIDATES_CSV = DATA_DIR / "coa_candidate_positions.csv"
LAYOUTS_CSV = DATA_DIR / "coa_layout_samples.csv"
IDF_MANIFEST_CSV = TABLE_DIR / "coa_complex_idf_manifest.csv"
RUN_MANIFEST_CSV = TABLE_DIR / "coa_complex_eplus_run_manifest.csv"
RESULTS_CSV = TABLE_DIR / "coa_complex_eplus_results.csv"
ZONE_RESULTS_CSV = TABLE_DIR / "coa_complex_zone_eplus_results.csv"
SUMMARY_CSV = TABLE_DIR / "coa_complex_applicability_summary.csv"
FIG_PATH = FIG_DIR / "nature_coa_complex_applicability_demo.png"

TREE_SCHEDULE_NAME = "CoA_Deciduous_Tree_Transmittance"
TREE_HEIGHT_M = 9.0
CROWN_BOTTOM_M = 2.5
CROWN_DIAMETER_M = 6.0
ELLIPSE_SEGMENTS = 16
TARGET_TRANSMITTANCE = {"summer": 0.15, "shoulder": 0.35, "winter": 0.60}

COOLING_VAR = "Zone Ideal Loads Supply Air Total Cooling Energy"
HEATING_VAR = "Zone Ideal Loads Supply Air Total Heating Energy"
WINDOW_SOLAR_VAR = "Surface Window Transmitted Solar Radiation Energy"
J_TO_KWH = 1.0 / 3_600_000.0

MIN_TREE_SPACING_M = 6.0
CANDIDATE_SPACING_M = 8.0
CANDIDATE_EDGE_MARGIN_M = 4.0
CANDIDATE_DEDUP_TOL_M = 2.2
CANDIDATE_DISTANCE_LAYERS = [("Near", 4.0), ("Far", 10.0)]

COLORS = {
    "blue": "#6A8BB8",
    "green": "#70A88F",
    "gold": "#D8C67A",
    "red": "#B9828A",
    "purple": "#9B8AB5",
    "gray": "#9AA3AD",
    "dark": "#222222",
    "grid": "#E9E9E9",
    "window": "#1087B8",
}

FACADE_COLORS = {"South": COLORS["blue"], "East": COLORS["green"], "West": COLORS["red"], "North": COLORS["purple"]}


@dataclass(frozen=True)
class Candidate:
    position_id: str
    facade: str
    distance_layer: str
    x: float
    y: float
    z: float
    distance_to_facade: float
    sequence_on_facade: int
    source_segment: str
    segment_length_m: float
    point_type: str = "edge"
    surface_facade: str = ""
    influence_facades: str = ""
    position_type: str = "Edge"
    corner_label: str = ""
    adjacent_facades: str = ""
    corner_south_distance: object = ""
    corner_north_distance: object = ""
    corner_side_distance: object = ""
    influence_south: int = 0
    influence_east: int = 0
    influence_west: int = 0
    influence_north: int = 0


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
                "orientation": orientation_from_normal(normal),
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
                "orientation": parent_surface.get("orientation", orientation_from_normal(normal)) if parent_surface else orientation_from_normal(normal),
                "parent_surface": parent_surface,
                "centroid": np.mean(vertices, axis=0),
            }
        )
    return surfaces, windows


def wall_bottom_segment(surface: dict) -> tuple[np.ndarray, np.ndarray] | None:
    vertices = surface["vertices"]
    z = np.array([vertex[2] for vertex in vertices])
    low_idx = np.where(z <= z.min() + 1e-6)[0]
    if len(low_idx) < 2:
        return None
    low_vertices = [vertices[int(idx)] for idx in low_idx]
    if len(low_vertices) > 2:
        # Use the longest horizontal pair if a wall was split into more than four points.
        best_pair = None
        best_dist = -1.0
        for i, left in enumerate(low_vertices):
            for right in low_vertices[i + 1 :]:
                dist = float(np.linalg.norm((right - left)[:2]))
                if dist > best_dist:
                    best_pair = (left, right)
                    best_dist = dist
        return best_pair
    return low_vertices[0], low_vertices[1]


def footprint_bounds(surfaces: list[dict]) -> tuple[float, float, float, float]:
    points = np.array([vertex for surface in surfaces for vertex in surface["vertices"]], dtype=float)
    return float(points[:, 0].min()), float(points[:, 0].max()), float(points[:, 1].min()), float(points[:, 1].max())


def primary_facade_for_segment(surface: dict, p0: np.ndarray, p1: np.ndarray, bounds: tuple[float, float, float, float]) -> str:
    """Classify a wall segment by its site-side role, not only by wall normal.

    The CoA prototype has north-side recesses. The short return walls inside
    those recesses have east/west normals, but their tree positions belong to
    the north-side planting logic.
    """

    x_min, x_max, _y_min, y_max = bounds
    orientation = surface["orientation"]
    midpoint = 0.5 * (p0[:2] + p1[:2])
    on_global_east = abs(midpoint[0] - x_max) <= 1.5
    on_global_west = abs(midpoint[0] - x_min) <= 1.5
    if midpoint[1] >= y_max - 6.5 and orientation in {"East", "West"} and not (on_global_east or on_global_west):
        return "North"
    return orientation


def candidate_offsets(length: float) -> list[float]:
    if length < 2 * CANDIDATE_EDGE_MARGIN_M:
        return [0.5 * length]
    offsets = list(np.arange(CANDIDATE_EDGE_MARGIN_M, length - CANDIDATE_EDGE_MARGIN_M + 1e-6, CANDIDATE_SPACING_M))
    return offsets or [0.5 * length]


def generate_candidates(surfaces: list[dict]) -> list[Candidate]:
    bounds = footprint_bounds(surfaces)
    ground_walls = []
    for surface in surfaces:
        if surface["surface_type"].lower() != "wall" or surface["outside"].lower() != "outdoors":
            continue
        z_values = [vertex[2] for vertex in surface["vertices"]]
        if min(z_values) > 0.2 or max(z_values) > 4.8:
            continue
        if surface["orientation"] not in FACADE_COLORS:
            continue
        segment = wall_bottom_segment(surface)
        if segment is None:
            continue
        p0, p1 = segment
        length = float(np.linalg.norm((p1 - p0)[:2]))
        if length < 3.0:
            continue
        primary_facade = primary_facade_for_segment(surface, p0, p1, bounds)
        ground_walls.append((surface, p0, p1, length, primary_facade))

    raw: list[tuple[str, str, float, float, float, str, float, str, str, str]] = []
    for surface, p0, p1, length, primary_facade in ground_walls:
        direction = (p1 - p0)[:2] / length
        normal_xy = surface["normal"][:2]
        if np.linalg.norm(normal_xy) < 1e-9:
            continue
        normal_xy = normal_xy / np.linalg.norm(normal_xy)
        offsets = candidate_offsets(length)
        for layer, distance in CANDIDATE_DISTANCE_LAYERS:
            for offset in offsets:
                base = p0[:2] + direction * offset
                point = base + normal_xy * distance
                raw.append(
                    (
                        primary_facade,
                        layer,
                        float(point[0]),
                        float(point[1]),
                        distance,
                        surface["name"],
                        length,
                        "edge",
                        surface["orientation"],
                        primary_facade,
                    )
                )

    x_min, x_max, y_min, y_max = bounds
    corner_specs = [
        ("SW", "South|West", x_min, y_min, -1.0, -1.0, "corner_south_distance"),
        ("SE", "South|East", x_max, y_min, 1.0, -1.0, "corner_south_distance"),
        ("NW", "North|West", x_min, y_max, -1.0, 1.0, "corner_north_distance"),
        ("NE", "North|East", x_max, y_max, 1.0, 1.0, "corner_north_distance"),
    ]
    for corner_label, influence, x_base, y_base, x_sign, y_sign, vertical_key in corner_specs:
        for side_layer, side_distance in CANDIDATE_DISTANCE_LAYERS:
            for vertical_layer, vertical_distance in CANDIDATE_DISTANCE_LAYERS:
                point = np.array([x_base + x_sign * side_distance, y_base + y_sign * vertical_distance], dtype=float)
                source = f"corner:{corner_label}"
                raw.append(
                    (
                        "Corner",
                        side_layer,
                        float(point[0]),
                        float(point[1]),
                        side_distance,
                        source,
                        0.0,
                        "corner",
                        influence,
                        f"{influence};{vertical_key}={vertical_distance:g};side={side_distance:g};v_layer={vertical_layer}",
                    )
                )

    # Deduplicate positions from co-linear room-level wall splits.
    raw_sorted = sorted(raw, key=lambda r: (r[0], r[1], r[7], round(r[2], 2), round(r[3], 2), r[5]))
    kept: list[tuple[str, str, float, float, float, str, float, str, str, str]] = []
    for row in raw_sorted:
        facade, layer, x, y, distance, segment, length, point_type, surface_facade, influence = row
        if any(layer == k[1] and point_type == k[7] and math.hypot(x - k[2], y - k[3]) < CANDIDATE_DEDUP_TOL_M for k in kept):
            continue
        kept.append(row)

    candidates = []
    sequence_counter: Counter[tuple[str, str, str]] = Counter()
    for idx, (facade, layer, x, y, distance, segment, length, point_type, surface_facade, influence) in enumerate(kept, start=1):
        sequence_counter[(facade, layer, point_type)] += 1
        adjacent = influence.split(";", 1)[0] if influence else facade
        adjacent_set = set(adjacent.split("|")) if adjacent else {facade}
        corner_south_distance = ""
        corner_north_distance = ""
        corner_side_distance = ""
        corner_label = ""
        position_type = "Corner" if point_type == "corner" else "Edge"
        if point_type == "corner":
            corner_label = segment.split(":", 1)[1] if ":" in segment else ""
            corner_side_distance = distance
            if "corner_south_distance=" in influence:
                corner_south_distance = float(influence.split("corner_south_distance=", 1)[1].split(";", 1)[0])
            if "corner_north_distance=" in influence:
                corner_north_distance = float(influence.split("corner_north_distance=", 1)[1].split(";", 1)[0])
        candidates.append(
            Candidate(
                position_id=f"CP{idx:03d}",
                facade=facade,
                distance_layer=layer,
                x=x,
                y=y,
                z=0.0,
                distance_to_facade=distance,
                sequence_on_facade=sequence_counter[(facade, layer, point_type)],
                source_segment=segment,
                segment_length_m=length,
                point_type=point_type,
                surface_facade=surface_facade,
                influence_facades=adjacent,
                position_type=position_type,
                corner_label=corner_label,
                adjacent_facades=adjacent,
                corner_south_distance=corner_south_distance,
                corner_north_distance=corner_north_distance,
                corner_side_distance=corner_side_distance,
                influence_south=int("South" in adjacent_set),
                influence_east=int("East" in adjacent_set),
                influence_west=int("West" in adjacent_set),
                influence_north=int("North" in adjacent_set),
            )
        )
    return candidates


def write_candidates(candidates: list[Candidate]) -> None:
    CANDIDATES_CSV.parent.mkdir(parents=True, exist_ok=True)
    rows = [candidate.__dict__ | {"is_forbidden": 0} for candidate in candidates]
    pd.DataFrame(rows).to_csv(CANDIDATES_CSV, index=False, encoding="utf-8-sig")


def distance(a: Candidate, b: Candidate) -> float:
    return math.hypot(a.x - b.x, a.y - b.y)


def spacing_valid(selected: list[Candidate]) -> bool:
    for i, left in enumerate(selected):
        for right in selected[i + 1 :]:
            if distance(left, right) < MIN_TREE_SPACING_M - 1e-9:
                return False
    return True


def spread_select(candidates: list[Candidate], facade: str, layer: str, n: int) -> list[Candidate]:
    pool = [candidate for candidate in candidates if candidate.facade == facade and candidate.distance_layer == layer]
    if not pool or n <= 0:
        return []
    if facade in {"South", "North"}:
        pool = sorted(pool, key=lambda c: c.x)
    else:
        pool = sorted(pool, key=lambda c: c.y)
    if n >= len(pool):
        chosen = pool
    else:
        indices = np.linspace(0, len(pool) - 1, n)
        chosen = [pool[int(round(idx))] for idx in indices]
    dedup = []
    for candidate in chosen:
        if candidate not in dedup:
            dedup.append(candidate)
    # Fill gaps while respecting spacing.
    for candidate in pool:
        if len(dedup) >= n:
            break
        if candidate not in dedup and spacing_valid(dedup + [candidate]):
            dedup.append(candidate)
    # Repair spacing if rounded indices created a close pair.
    final = []
    for candidate in dedup:
        if spacing_valid(final + [candidate]):
            final.append(candidate)
    for candidate in pool:
        if len(final) >= n:
            break
        if candidate not in final and spacing_valid(final + [candidate]):
            final.append(candidate)
    return final[:n]


def make_layout(layout_id: str, name: str, sample_type: str, selected: list[Candidate], candidates: list[Candidate]) -> dict[str, object]:
    if not spacing_valid(selected):
        raise ValueError(f"Spacing violation in {layout_id}: {name}")
    selected_ids = {candidate.position_id for candidate in selected}
    counts = Counter(candidate.facade for candidate in selected)
    layer_counts = Counter(candidate.distance_layer for candidate in selected)
    row: dict[str, object] = {
        "layout_id": layout_id,
        "layout_name": name,
        "sample_type": sample_type,
        "N_tree": len(selected),
        "n_south": counts["South"],
        "n_east": counts["East"],
        "n_west": counts["West"],
        "n_north": counts["North"],
        "n_near": layer_counts["Near"],
        "n_far": layer_counts["Far"],
        "selected_ids": ";".join(sorted(selected_ids)),
    }
    for candidate in candidates:
        row[f"z_{candidate.position_id}"] = 1 if candidate.position_id in selected_ids else 0
    return row


def generate_layouts(candidates: list[Candidate]) -> list[dict[str, object]]:
    def combo(spec: list[tuple[str, str, int]]) -> list[Candidate]:
        selected: list[Candidate] = []
        for facade, layer, n in spec:
            for candidate in spread_select(candidates, facade, layer, n):
                if candidate not in selected and spacing_valid(selected + [candidate]):
                    selected.append(candidate)
        return selected

    layouts = [
        make_layout("CA000", "no_tree", "baseline", [], candidates),
        make_layout("CA001", "south_near_6", "typical", combo([("South", "Near", 6)]), candidates),
        make_layout("CA002", "north_near_6", "typical", combo([("North", "Near", 6)]), candidates),
        make_layout("CA003", "east_west_near_8", "typical", combo([("East", "Near", 4), ("West", "Near", 4)]), candidates),
        make_layout("CA004", "south_north_near_8", "typical", combo([("South", "Near", 4), ("North", "Near", 4)]), candidates),
        make_layout("CA005", "all_facades_near_12", "typical", combo([("South", "Near", 4), ("North", "Near", 4), ("East", "Near", 2), ("West", "Near", 2)]), candidates),
        make_layout("CA006", "south_far_8", "typical", combo([("South", "Far", 8)]), candidates),
        make_layout("CA007", "long_south_near_12", "typical", combo([("South", "Near", 12)]), candidates),
        make_layout("CA008", "all_facades_far_12", "typical", combo([("South", "Far", 4), ("North", "Far", 4), ("East", "Far", 2), ("West", "Far", 2)]), candidates),
    ]
    pd.DataFrame(layouts).to_csv(LAYOUTS_CSV, index=False, encoding="utf-8-sig")
    return layouts


def sanitize_filename(value: str) -> str:
    safe = re.sub(r"[^A-Za-z0-9_.-]+", "_", value.strip())
    return safe.strip("_") or "layout"


def per_face_transmittance(target: float) -> float:
    return target


def tree_transmittance_schedule_idf() -> str:
    winter = per_face_transmittance(TARGET_TRANSMITTANCE["winter"])
    shoulder = per_face_transmittance(TARGET_TRANSMITTANCE["shoulder"])
    summer = per_face_transmittance(TARGET_TRANSMITTANCE["summer"])
    return f"""
Schedule:Compact,
  {TREE_SCHEDULE_NAME},
  Fraction,
  Through: 03/31,
  For: AllDays,
  Until: 24:00, {winter:.6f},
  Through: 05/31,
  For: AllDays,
  Until: 24:00, {shoulder:.6f},
  Through: 09/30,
  For: AllDays,
  Until: 24:00, {summer:.6f},
  Through: 10/31,
  For: AllDays,
  Until: 24:00, {shoulder:.6f},
  Through: 12/31,
  For: AllDays,
  Until: 24:00, {winter:.6f};
""".strip()


def ellipse_plane_face(candidate: Candidate, orientation: str) -> list[tuple[float, float, float]]:
    horizontal_radius = CROWN_DIAMETER_M / 2.0
    vertical_radius = (TREE_HEIGHT_M - CROWN_BOTTOM_M) / 2.0
    center_z = (TREE_HEIGHT_M + CROWN_BOTTOM_M) / 2.0
    vertices = []
    for idx in range(ELLIPSE_SEGMENTS):
        angle = 2.0 * math.pi * idx / ELLIPSE_SEGMENTS
        horizontal_offset = horizontal_radius * math.cos(angle)
        z = center_z + vertical_radius * math.sin(angle)
        if orientation == "east_west":
            vertices.append((candidate.x + horizontal_offset, candidate.y, z))
        elif orientation == "north_south":
            vertices.append((candidate.x, candidate.y + horizontal_offset, z))
        else:
            raise ValueError(orientation)
    return vertices


def canopy_faces(candidate: Candidate) -> list[list[tuple[float, float, float]]]:
    return [ellipse_plane_face(candidate, "east_west"), ellipse_plane_face(candidate, "north_south")]


def shading_surface_idf(layout_id: str, candidate: Candidate, face_index: int, vertices: list[tuple[float, float, float]]) -> str:
    name = f"Tree_{layout_id}_{candidate.position_id}_F{face_index:02d}"
    vertex_lines = []
    for idx, (x, y, z) in enumerate(vertices, start=1):
        suffix = ";" if idx == len(vertices) else ","
        vertex_lines.append(f"  {x:.4f}, {y:.4f}, {z:.4f}{suffix}")
    return "\n".join(
        [
            "Shading:Site:Detailed,",
            f"  {name},",
            f"  {TREE_SCHEDULE_NAME},",
            f"  {len(vertices)},",
            *vertex_lines,
        ]
    )


def selected_candidates_from_layout(layout: dict[str, object], candidates: list[Candidate]) -> list[Candidate]:
    return [candidate for candidate in candidates if int(layout.get(f"z_{candidate.position_id}", 0)) == 1]


def ensure_outputs(base_text: str) -> str:
    # The DeST-derived IDF uses MinimalShadowing. Detached tree shading requires
    # exterior solar-shadow calculations to be active.
    base_text = re.sub(r"(?m)^(\s*)MinimalShadowing,(\s*)$", r"\1FullExterior,\2", base_text, count=1)
    additions = []
    if "Output:SQLite" not in base_text:
        additions.append(
            """
Output:SQLite,
  SimpleAndTabular;
""".strip()
        )
    if WINDOW_SOLAR_VAR not in base_text:
        additions.append(
            f"""
Output:Variable,
  *,
  {WINDOW_SOLAR_VAR},
  Hourly;
""".strip()
        )
    return base_text.rstrip() + "\n\n" + "\n\n".join(additions) + "\n" if additions else base_text


def append_tree_shading(base_text: str, layout: dict[str, object], selected: list[Candidate]) -> str:
    text = ensure_outputs(base_text)
    header = f"""

!- ================================================================
!- CoA complex prototype tree shading generated by src/81_coa_complex_applicability_demo.py
!- Layout: {layout['layout_id']} | {layout['layout_name']}
!- Tree module: crossed vertical ellipses, height={TREE_HEIGHT_M:.1f} m, crown diameter={CROWN_DIAMETER_M:.1f} m
!- ================================================================
""".rstrip()
    if not selected:
        return text.rstrip() + header + "\n"
    objects = [tree_transmittance_schedule_idf()]
    for candidate in selected:
        for face_index, vertices in enumerate(canopy_faces(candidate), start=1):
            objects.append(shading_surface_idf(str(layout["layout_id"]), candidate, face_index, vertices))
    return text.rstrip() + header + "\n\n" + "\n\n".join(objects) + "\n"


def generate_idfs(layouts: list[dict[str, object]], candidates: list[Candidate]) -> None:
    IDF_DIR.mkdir(parents=True, exist_ok=True)
    base_text = SOURCE_IDF.read_text(encoding="utf-8", errors="ignore")
    rows = []
    for layout in layouts:
        selected = selected_candidates_from_layout(layout, candidates)
        out_path = IDF_DIR / f"{layout['layout_id']}_{sanitize_filename(str(layout['layout_name']))}.idf"
        out_path.write_text(append_tree_shading(base_text, layout, selected), encoding="utf-8")
        rows.append(
            {
                "layout_id": layout["layout_id"],
                "layout_name": layout["layout_name"],
                "N_tree": layout["N_tree"],
                "idf_path": str(out_path),
                "shading_surface_count": len(selected) * 2,
            }
        )
    pd.DataFrame(rows).to_csv(IDF_MANIFEST_CSV, index=False, encoding="utf-8-sig")


def successful_run(run_dir: Path) -> bool:
    end = run_dir / "eplusout.end"
    sql = run_dir / "eplusout.sql"
    if not end.exists() or not sql.exists():
        return False
    return "EnergyPlus Completed Successfully" in end.read_text(encoding="utf-8", errors="ignore")


def run_energyplus(layouts: list[dict[str, object]], force: bool = False) -> list[dict[str, object]]:
    RUN_ROOT.mkdir(parents=True, exist_ok=True)
    weather = RUN_ROOT / "weather.epw"
    if not weather.exists() or weather.stat().st_size != SOURCE_EPW.stat().st_size:
        shutil.copy2(SOURCE_EPW, weather)

    rows = []
    for layout in layouts:
        layout_id = str(layout["layout_id"])
        layout_name = str(layout["layout_name"])
        source_idf = IDF_DIR / f"{layout_id}_{sanitize_filename(layout_name)}.idf"
        run_dir = RUN_ROOT / f"{layout_id}_{sanitize_filename(layout_name)}"
        run_dir.mkdir(parents=True, exist_ok=True)
        local_idf = run_dir / "in.idf"
        local_schedule = run_dir / SOURCE_SCHEDULE.name
        shutil.copy2(source_idf, local_idf)
        shutil.copy2(SOURCE_SCHEDULE, local_schedule)

        start = time.time()
        status = "skipped_success_exists"
        return_code = 0
        if force or not successful_run(run_dir):
            command = [str(ENERGYPLUS_EXE), "-w", str(weather), "-d", str(run_dir), str(local_idf)]
            with (run_dir / "energyplus_stdout.txt").open("w", encoding="utf-8", errors="ignore") as stdout, (
                run_dir / "energyplus_stderr.txt"
            ).open("w", encoding="utf-8", errors="ignore") as stderr:
                completed = subprocess.run(command, cwd=run_dir, stdout=stdout, stderr=stderr, text=True, check=False)
            return_code = completed.returncode
            status = "success" if return_code == 0 and successful_run(run_dir) else "failed"
            (run_dir / "run_metadata.json").write_text(
                json.dumps(
                    {
                        "layout_id": layout_id,
                        "layout_name": layout_name,
                        "N_tree": layout["N_tree"],
                        "source_idf": str(source_idf),
                        "run_dir": str(run_dir),
                        "command": command,
                        "status": status,
                        "return_code": return_code,
                    },
                    ensure_ascii=False,
                    indent=2,
                ),
                encoding="utf-8",
            )
        rows.append(
            {
                "layout_id": layout_id,
                "layout_name": layout_name,
                "sample_type": layout["sample_type"],
                "N_tree": layout["N_tree"],
                "run_dir": str(run_dir),
                "status": status,
                "return_code": return_code,
                "runtime_sec": round(time.time() - start, 2),
            }
        )
    pd.DataFrame(rows).to_csv(RUN_MANIFEST_CSV, index=False, encoding="utf-8-sig")
    return rows


def sum_variable_kwh(cur: sqlite3.Cursor, variable_name: str) -> float:
    value = cur.execute(
        """
        SELECT SUM(rd.Value)
        FROM ReportData rd
        JOIN ReportDataDictionary rdd
          ON rd.ReportDataDictionaryIndex = rdd.ReportDataDictionaryIndex
        WHERE rdd.Name = ?
        """,
        (variable_name,),
    ).fetchone()[0]
    return float(value or 0.0) * J_TO_KWH


def peak_variable_kw(cur: sqlite3.Cursor, variable_name: str) -> tuple[float, str]:
    row = cur.execute(
        """
        SELECT
            SUM(rd.Value) AS hourly_energy_j,
            printf('%04d-%02d-%02d %02d:%02d', MIN(t.Year), MIN(t.Month), MIN(t.Day), MIN(t.Hour), MIN(t.Minute)) AS timestamp
        FROM ReportData rd
        JOIN ReportDataDictionary rdd
          ON rd.ReportDataDictionaryIndex = rdd.ReportDataDictionaryIndex
        JOIN Time t
          ON rd.TimeIndex = t.TimeIndex
        WHERE rdd.Name = ?
        GROUP BY rd.TimeIndex
        ORDER BY hourly_energy_j DESC
        LIMIT 1
        """,
        (variable_name,),
    ).fetchone()
    if row is None:
        return 0.0, ""
    return float(row[0] or 0.0) * J_TO_KWH, str(row[1] or "")


def zone_energy(cur: sqlite3.Cursor, variable_name: str) -> dict[str, float]:
    rows = cur.execute(
        """
        SELECT rdd.KeyValue, SUM(rd.Value)
        FROM ReportData rd
        JOIN ReportDataDictionary rdd
          ON rd.ReportDataDictionaryIndex = rdd.ReportDataDictionaryIndex
        WHERE rdd.Name = ?
        GROUP BY rdd.KeyValue
        """,
        (variable_name,),
    ).fetchall()
    return {str(key).replace(" IDEAL LOADS AIR SYSTEM", ""): float(value or 0.0) * J_TO_KWH for key, value in rows}


def extract_results(run_rows: list[dict[str, object]]) -> pd.DataFrame:
    building_rows = []
    zone_rows = []
    for run in run_rows:
        if run["status"] not in {"success", "skipped_success_exists"}:
            continue
        sql_path = Path(str(run["run_dir"])) / "eplusout.sql"
        con = sqlite3.connect(sql_path)
        cur = con.cursor()
        cooling = sum_variable_kwh(cur, COOLING_VAR)
        heating = sum_variable_kwh(cur, HEATING_VAR)
        window_solar = sum_variable_kwh(cur, WINDOW_SOLAR_VAR)
        peak_cooling, peak_time = peak_variable_kw(cur, COOLING_VAR)
        peak_heating, heat_peak_time = peak_variable_kw(cur, HEATING_VAR)
        building_rows.append(
            {
                "layout_id": run["layout_id"],
                "layout_name": run["layout_name"],
                "sample_type": run["sample_type"],
                "N_tree": run["N_tree"],
                "annual_cooling_kwh": cooling,
                "annual_heating_kwh": heating,
                "annual_total_hvac_kwh": cooling + heating,
                "window_transmitted_solar_kwh": window_solar,
                "peak_cooling_kw": peak_cooling,
                "peak_cooling_time": peak_time,
                "peak_heating_kw": peak_heating,
                "peak_heating_time": heat_peak_time,
                "run_dir": run["run_dir"],
            }
        )
        cooling_zone = zone_energy(cur, COOLING_VAR)
        heating_zone = zone_energy(cur, HEATING_VAR)
        for zone in sorted(set(cooling_zone) | set(heating_zone)):
            zone_rows.append(
                {
                    "layout_id": run["layout_id"],
                    "layout_name": run["layout_name"],
                    "zone": zone,
                    "zone_cooling_kwh": cooling_zone.get(zone, 0.0),
                    "zone_heating_kwh": heating_zone.get(zone, 0.0),
                    "zone_total_hvac_kwh": cooling_zone.get(zone, 0.0) + heating_zone.get(zone, 0.0),
                }
            )
        con.close()

    df = pd.DataFrame(building_rows)
    baseline = df[df["layout_id"].eq("CA000")].iloc[0]
    for col in [
        "annual_cooling_kwh",
        "annual_heating_kwh",
        "annual_total_hvac_kwh",
        "window_transmitted_solar_kwh",
        "peak_cooling_kw",
        "peak_heating_kw",
    ]:
        df[f"{col}_delta"] = df[col] - float(baseline[col])
        df[f"{col}_pct_change"] = df[f"{col}_delta"] / float(baseline[col]) * 100.0 if float(baseline[col]) else 0.0

    zone_df = pd.DataFrame(zone_rows)
    zone_base = zone_df[zone_df["layout_id"].eq("CA000")][["zone", "zone_cooling_kwh", "zone_heating_kwh", "zone_total_hvac_kwh"]].rename(
        columns={
            "zone_cooling_kwh": "base_zone_cooling_kwh",
            "zone_heating_kwh": "base_zone_heating_kwh",
            "zone_total_hvac_kwh": "base_zone_total_hvac_kwh",
        }
    )
    zone_df = zone_df.merge(zone_base, on="zone", how="left")
    for metric in ["zone_cooling_kwh", "zone_heating_kwh", "zone_total_hvac_kwh"]:
        base_col = f"base_{metric}"
        zone_df[f"{metric}_pct_change"] = np.where(zone_df[base_col] != 0, (zone_df[metric] - zone_df[base_col]) / zone_df[base_col] * 100.0, 0.0)

    df.to_csv(RESULTS_CSV, index=False, encoding="utf-8-sig")
    zone_df.to_csv(ZONE_RESULTS_CSV, index=False, encoding="utf-8-sig")
    return df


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
            "legend.frameon": False,
        }
    )


def draw_plan(ax: plt.Axes, surfaces: list[dict], windows: list[dict], candidates: list[Candidate], selected: list[Candidate]) -> None:
    floors = [surface for surface in surfaces if surface["surface_type"].lower() == "floor"]
    exterior_walls = [
        surface
        for surface in surfaces
        if surface["surface_type"].lower() == "wall" and surface["outside"].lower() == "outdoors"
    ]
    floor_polys = [[(float(v[0]), float(v[1])) for v in surface["vertices"]] for surface in floors]
    collection = PolyCollection(floor_polys, facecolors="#D7E8D3", edgecolors="#D5D5D5", linewidths=0.25, alpha=0.68)
    ax.add_collection(collection)

    wall_segments = []
    for surface in exterior_walls:
        segment = wall_bottom_segment(surface)
        if segment is None:
            continue
        p0, p1 = segment
        wall_segments.append([(p0[0], p0[1]), (p1[0], p1[1])])
    ax.add_collection(LineCollection(wall_segments, colors=COLORS["dark"], linewidths=0.9))

    window_segments = []
    for window in windows:
        parent = window["parent_surface"]
        if parent is None or parent["outside"].lower() != "outdoors":
            continue
        verts = window["vertices"]
        z = np.array([v[2] for v in verts])
        low = np.where(z <= z.min() + 1e-6)[0]
        if len(low) >= 2:
            p0 = verts[int(low[0])]
            p1 = verts[int(low[1])]
            window_segments.append([(p0[0], p0[1]), (p1[0], p1[1])])
    ax.add_collection(LineCollection(window_segments, colors=COLORS["window"], linewidths=2.0))

    for facade, color in FACADE_COLORS.items():
        pool = [candidate for candidate in candidates if candidate.facade == facade]
        ax.scatter([c.x for c in pool], [c.y for c in pool], s=8, color=color, alpha=0.18, edgecolors="none")
    selected_by_facade = defaultdict(list)
    for candidate in selected:
        selected_by_facade[candidate.facade].append(candidate)
    for facade, pool in selected_by_facade.items():
        ax.scatter(
            [c.x for c in pool],
            [c.y for c in pool],
            s=62,
            color=FACADE_COLORS[facade],
            alpha=0.26,
            edgecolors=FACADE_COLORS[facade],
            linewidths=0.8,
        )
        ax.scatter([c.x for c in pool], [c.y for c in pool], s=14, color=FACADE_COLORS[facade], edgecolors="white", linewidths=0.45)

    all_points = np.array([vertex for surface in surfaces for vertex in surface["vertices"]])
    pad = 10
    ax.set_xlim(float(all_points[:, 0].min()) - pad, float(all_points[:, 0].max()) + pad)
    ax.set_ylim(float(all_points[:, 1].min()) - pad, float(all_points[:, 1].max()) + pad)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel("x coordinate (m)")
    ax.set_ylabel("y coordinate (m)")
    ax.set_title("Complex prototype candidate layout")
    ax.grid(color=COLORS["grid"], linewidth=0.45)


def make_figure(surfaces: list[dict], windows: list[dict], candidates: list[Candidate], results: pd.DataFrame) -> None:
    configure_style()
    veg = results[results["layout_id"].ne("CA000")].copy()
    best_total = veg.loc[veg["annual_total_hvac_kwh_pct_change"].idxmin()]
    selected = selected_candidates_from_layout(pd.read_csv(LAYOUTS_CSV).set_index("layout_id").loc[best_total["layout_id"]].to_dict(), candidates)

    fig = plt.figure(figsize=(7.2, 7.2), dpi=300)
    gs = fig.add_gridspec(3, 2, height_ratios=[1.3, 0.95, 0.95], width_ratios=[1.2, 1.0], hspace=0.48, wspace=0.35)
    ax_a = fig.add_subplot(gs[0, :])
    ax_b = fig.add_subplot(gs[1, 0])
    ax_c = fig.add_subplot(gs[1, 1])
    ax_d = fig.add_subplot(gs[2, :])

    draw_plan(ax_a, surfaces, windows, candidates, selected)
    ax_a.text(-0.03, 1.04, "a", transform=ax_a.transAxes, fontsize=12, fontweight="bold")
    ax_a.text(
        0.99,
        0.04,
        f"Highlighted: {best_total['layout_id']} ({best_total['layout_name']}), N={int(best_total['N_tree'])}",
        transform=ax_a.transAxes,
        ha="right",
        va="bottom",
        fontsize=7.4,
        color=COLORS["dark"],
    )

    order = veg.sort_values("annual_total_hvac_kwh_pct_change")["layout_id"].tolist()
    plot = veg.set_index("layout_id").loc[order].reset_index()
    y = np.arange(len(plot))
    ax_b.barh(y, -plot["annual_total_hvac_kwh_pct_change"], color=COLORS["green"], height=0.58, label="Total HVAC")
    ax_b.barh(y, -plot["peak_cooling_kw_pct_change"], color=COLORS["blue"], height=0.25, label="Peak cooling")
    ax_b.set_yticks(y)
    ax_b.set_yticklabels([f"{r.layout_id}, N={int(r.N_tree)}" for r in plot.itertuples()], fontsize=6.8)
    ax_b.invert_yaxis()
    ax_b.set_xlabel("Verified reduction (%)")
    ax_b.set_title("EnergyPlus-verified benefit")
    ax_b.grid(axis="x", color=COLORS["grid"], linewidth=0.45)
    ax_b.legend(loc="lower right")
    ax_b.text(-0.18, 1.04, "b", transform=ax_b.transAxes, fontsize=12, fontweight="bold")

    scatter = ax_c.scatter(
        veg["annual_total_hvac_kwh_pct_change"],
        veg["peak_cooling_kw_pct_change"],
        c=veg["annual_heating_kwh_pct_change"],
        s=32 + veg["N_tree"].astype(float) * 3.5,
        cmap=mpl.colors.LinearSegmentedColormap.from_list("heat_penalty", ["#6A8BB8", "#D8C67A", "#B9828A"]),
        edgecolors="white",
        linewidths=0.45,
    )
    ax_c.axvline(0, color="#666666", linewidth=0.65)
    ax_c.axhline(0, color="#666666", linewidth=0.65)
    ax_c.set_xlabel("Total-HVAC change (%)")
    ax_c.set_ylabel("Peak-cooling change (%)")
    ax_c.set_title("Trade-off across layouts")
    ax_c.grid(color=COLORS["grid"], linewidth=0.45)
    cbar = fig.colorbar(scatter, ax=ax_c, fraction=0.05, pad=0.02)
    cbar.set_label("Heating change (%)")
    ax_c.text(-0.18, 1.04, "c", transform=ax_c.transAxes, fontsize=12, fontweight="bold")

    metrics = ["annual_cooling_kwh_pct_change", "annual_heating_kwh_pct_change", "annual_total_hvac_kwh_pct_change", "peak_cooling_kw_pct_change"]
    labels = ["Cooling", "Heating", "Total HVAC", "Peak cooling"]
    x = np.arange(len(labels))
    for row in plot.itertuples(index=False):
        values = [getattr(row, metric) for metric in metrics]
        ax_d.plot(x, values, "-o", linewidth=0.9, markersize=3.0, alpha=0.55)
    best_values = [float(best_total[metric]) for metric in metrics]
    ax_d.plot(x, best_values, "-o", color=COLORS["dark"], linewidth=1.7, markersize=4.0, label="Best total HVAC")
    ax_d.axhline(0, color="#666666", linewidth=0.7)
    ax_d.set_xticks(x)
    ax_d.set_xticklabels(labels)
    ax_d.set_ylabel("Change vs no tree (%)")
    ax_d.set_title("Response profile of verified layouts")
    ax_d.grid(axis="y", color=COLORS["grid"], linewidth=0.45)
    ax_d.legend(loc="best")
    ax_d.text(-0.03, 1.04, "d", transform=ax_d.transAxes, fontsize=12, fontweight="bold")

    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG_PATH, dpi=450, bbox_inches="tight")
    fig.savefig(FIG_PATH.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(FIG_PATH.with_suffix(".svg"), bbox_inches="tight")
    fig.savefig(FIG_PATH.with_suffix(".tiff"), dpi=600, bbox_inches="tight")
    plt.close(fig)


def write_summary(objects: dict[str, list[list[str]]], surfaces: list[dict], windows: list[dict], candidates: list[Candidate], results: pd.DataFrame) -> None:
    points = np.array([vertex for surface in surfaces for vertex in surface["vertices"]])
    exterior_walls = [
        surface
        for surface in surfaces
        if surface["surface_type"].lower() == "wall" and surface["outside"].lower() == "outdoors"
    ]
    veg = results[results["layout_id"].ne("CA000")]
    best = veg.loc[veg["annual_total_hvac_kwh_pct_change"].idxmin()]
    rows = [
        {"metric": "zones", "value": len(objects["zone"])},
        {"metric": "building_surfaces", "value": len(objects["buildingsurface:detailed"])},
        {"metric": "fenestration_surfaces", "value": len(objects["fenestrationsurface:detailed"])},
        {"metric": "exterior_wall_surfaces", "value": len(exterior_walls)},
        {"metric": "candidate_positions", "value": len(candidates)},
        {"metric": "verified_layouts_including_baseline", "value": len(results)},
        {"metric": "span_x_m", "value": round(float(points[:, 0].max() - points[:, 0].min()), 3)},
        {"metric": "span_y_m", "value": round(float(points[:, 1].max() - points[:, 1].min()), 3)},
        {"metric": "height_m", "value": round(float(points[:, 2].max() - points[:, 2].min()), 3)},
        {"metric": "best_layout_id", "value": best["layout_id"]},
        {"metric": "best_layout_name", "value": best["layout_name"]},
        {"metric": "best_total_hvac_change_pct", "value": round(float(best["annual_total_hvac_kwh_pct_change"]), 3)},
        {"metric": "best_peak_cooling_change_pct", "value": round(float(best["peak_cooling_kw_pct_change"]), 3)},
        {"metric": "best_heating_change_pct", "value": round(float(best["annual_heating_kwh_pct_change"]), 3)},
    ]
    pd.DataFrame(rows).to_csv(SUMMARY_CSV, index=False, encoding="utf-8-sig")


def main() -> None:
    for path in [SOURCE_IDF, SOURCE_SCHEDULE, SOURCE_EPW, ENERGYPLUS_EXE]:
        if not path.exists():
            raise FileNotFoundError(path)
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    TABLE_DIR.mkdir(parents=True, exist_ok=True)

    objects = parse_idf(SOURCE_IDF)
    surfaces, windows = read_geometry(objects)
    candidates = generate_candidates(surfaces)
    write_candidates(candidates)
    layouts = generate_layouts(candidates)
    generate_idfs(layouts, candidates)
    run_rows = run_energyplus(layouts)
    if any(row["status"] == "failed" for row in run_rows):
        raise RuntimeError("At least one EnergyPlus run failed; inspect coa_complex_eplus_run_manifest.csv")
    results = extract_results(run_rows)
    make_figure(surfaces, windows, candidates, results)
    write_summary(objects, surfaces, windows, candidates, results)

    print(CANDIDATES_CSV)
    print(LAYOUTS_CSV)
    print(RESULTS_CSV)
    print(FIG_PATH)
    print(SUMMARY_CSV)


if __name__ == "__main__":
    main()
