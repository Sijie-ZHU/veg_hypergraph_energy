"""Generate EnergyPlus IDFs with tree-canopy shading surfaces.

This script converts each vegetation layout vector into an IDF variant by
appending semi-transparent Shading:Site:Detailed objects. For EnergyPlus runs,
each tree crown is represented by two crossed vertical elliptical shading
surfaces with a deciduous seasonal transmittance schedule.

Outputs:
- data/processed/tree_canopy_surfaces.csv
- data/simulation_idfs/*.idf
- outputs/tables/tree_shading_idf_manifest.csv
"""

from __future__ import annotations

import csv
import math
import re
from dataclasses import dataclass
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
BASE_IDF = PROJECT_ROOT / "data" / "prototype" / "medium_office_base.idf"
CANDIDATES_CSV = PROJECT_ROOT / "data" / "processed" / "candidate_positions.csv"
LAYOUTS_CSV = PROJECT_ROOT / "data" / "processed" / "layout_samples.csv"
OUTPUT_IDF_DIR = PROJECT_ROOT / "data" / "simulation_idfs"
TREE_SURFACES_CSV = PROJECT_ROOT / "data" / "processed" / "tree_canopy_surfaces.csv"
MANIFEST_CSV = PROJECT_ROOT / "outputs" / "tables" / "tree_shading_idf_manifest.csv"

TREE_SCHEDULE_NAME = "Deciduous_Tree_Transmittance"
TREE_HEIGHT_M = 9.0
CROWN_BOTTOM_M = 2.5
CROWN_DIAMETER_M = 6.0
ELLIPSE_SEGMENTS = 16
CANOPY_MODEL_NAME = "crossed_two_ellipse"
# Kept for compatibility with existing visualization scripts.
CANOPY_AZIMUTH_SEGMENTS = ELLIPSE_SEGMENTS
CANOPY_POLAR_ANGLES = [0.0, math.pi / 2.0, math.pi]
TARGET_TRANSMITTANCE = {
    "summer": 0.15,
    "shoulder": 0.35,
    "winter": 0.60,
}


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
    position_type: str
    corner_label: str
    is_forbidden: bool


def parse_bool(value: str) -> bool:
    return str(value).strip().lower() in {"1", "true", "yes", "y"}


def load_candidates(path: Path = CANDIDATES_CSV) -> list[Candidate]:
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        candidates = [
            Candidate(
                position_id=row["position_id"],
                facade=row["facade"],
                distance_layer=row["distance_layer"],
                x=float(row["x"]),
                y=float(row["y"]),
                z=float(row["z"]),
                distance_to_facade=float(row["distance_to_facade"]),
                sequence_on_facade=int(row["sequence_on_facade"]),
                position_type=row.get("position_type", "Edge"),
                corner_label=row.get("corner_label", ""),
                is_forbidden=parse_bool(row["is_forbidden"]),
            )
            for row in reader
        ]
    expected_ids = [f"P{i:03d}" for i in range(1, len(candidates) + 1)]
    actual_ids = [candidate.position_id for candidate in candidates]
    if actual_ids != expected_ids:
        raise ValueError(f"Candidate IDs must be ordered P001-P{len(candidates):03d}")
    return candidates


def load_layouts(path: Path = LAYOUTS_CSV) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def sanitize_filename(value: str) -> str:
    safe = re.sub(r"[^A-Za-z0-9_.-]+", "_", value.strip())
    return safe.strip("_") or "layout"


def per_face_transmittance(target: float) -> float:
    """Per-surface transmittance for the crossed-ellipse canopy model."""

    return target


def canopy_face_count() -> int:
    return 2


def canopy_ring_points(candidate: Candidate, polar_angle: float) -> list[tuple[float, float, float]]:
    """Return a horizontal reference ring for visualization compatibility."""

    horizontal_radius = CROWN_DIAMETER_M / 2
    vertical_radius = (TREE_HEIGHT_M - CROWN_BOTTOM_M) / 2
    center_z = (TREE_HEIGHT_M + CROWN_BOTTOM_M) / 2
    max_discrete_sin = max(math.sin(angle) for angle in CANOPY_POLAR_ANGLES)
    ring_radius = horizontal_radius * math.sin(polar_angle) / max_discrete_sin
    z = center_z + vertical_radius * math.cos(polar_angle)
    points = []
    for i in range(CANOPY_AZIMUTH_SEGMENTS):
        azimuth = 2 * math.pi * i / CANOPY_AZIMUTH_SEGMENTS
        points.append((candidate.x + ring_radius * math.cos(azimuth), candidate.y + ring_radius * math.sin(azimuth), z))
    return points


def ellipse_plane_face(candidate: Candidate, orientation: str) -> list[tuple[float, float, float]]:
    """Create one vertical elliptical shading surface."""

    horizontal_radius = CROWN_DIAMETER_M / 2.0
    vertical_radius = (TREE_HEIGHT_M - CROWN_BOTTOM_M) / 2.0
    center_z = (TREE_HEIGHT_M + CROWN_BOTTOM_M) / 2.0
    vertices = []
    for i in range(ELLIPSE_SEGMENTS):
        angle = 2.0 * math.pi * i / ELLIPSE_SEGMENTS
        horizontal_offset = horizontal_radius * math.cos(angle)
        z = center_z + vertical_radius * math.sin(angle)
        if orientation == "east_west":
            vertices.append((candidate.x + horizontal_offset, candidate.y, z))
        elif orientation == "north_south":
            vertices.append((candidate.x, candidate.y + horizontal_offset, z))
        else:
            raise ValueError(f"Unsupported ellipse-plane orientation: {orientation}")
    return vertices


def canopy_faces(candidate: Candidate) -> list[list[tuple[float, float, float]]]:
    """Create the main two-face crossed elliptical tree crown."""

    return [
        ellipse_plane_face(candidate, "east_west"),
        ellipse_plane_face(candidate, "north_south"),
    ]


def tree_transmittance_schedule_idf() -> str:
    winter = per_face_transmittance(TARGET_TRANSMITTANCE["winter"])
    shoulder = per_face_transmittance(TARGET_TRANSMITTANCE["shoulder"])
    summer = per_face_transmittance(TARGET_TRANSMITTANCE["summer"])
    return f"""
Schedule:Compact,
  {TREE_SCHEDULE_NAME},            !- Name
  Fraction,                        !- Schedule Type Limits Name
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


def shading_surface_idf(layout_id: str, candidate: Candidate, face_index: int, vertices: list[tuple[float, float, float]]) -> str:
    name = f"Tree_{layout_id}_{candidate.position_id}_F{face_index:02d}"
    vertex_lines = []
    for i, (x, y, z) in enumerate(vertices, start=1):
        suffix = ";" if i == len(vertices) else ","
        vertex_lines.append(
            f"  {x:.4f}, {y:.4f}, {z:.4f}{suffix}  !- Vertex {i} X,Y,Z-coordinate"
        )
    return "\n".join(
        [
            "Shading:Site:Detailed,",
            f"  {name},                        !- Name",
            f"  {TREE_SCHEDULE_NAME},            !- Transmittance Schedule Name",
            f"  {len(vertices)},                 !- Number of Vertices",
            *vertex_lines,
        ]
    )


def shading_surface_idfs(layout_id: str, candidate: Candidate) -> list[str]:
    return [
        shading_surface_idf(layout_id, candidate, face_index, vertices)
        for face_index, vertices in enumerate(canopy_faces(candidate), start=1)
    ]


def selected_candidate_ids(layout: dict[str, str], candidates: list[Candidate]) -> list[str]:
    selected = []
    for candidate in candidates:
        if str(layout.get(f"z_{candidate.position_id}", "0")).strip() == "1":
            selected.append(candidate.position_id)
    return selected


def append_tree_shading(base_text: str, layout: dict[str, str], selected: list[Candidate]) -> str:
    layout_id = layout["layout_id"]
    header = f"""

!- ================================================================
!- Tree canopy shading generated by src/05_generate_tree_shading_idfs.py
!- Layout: {layout_id} | {layout['layout_name']}
!- Tree module: height={TREE_HEIGHT_M:.1f} m, crown bottom={CROWN_BOTTOM_M:.1f} m,
!- crown diameter={CROWN_DIAMETER_M:.1f} m, two crossed vertical elliptical surfaces
!- Seasonal per-surface transmittance=0.15/0.35/0.60.
!- ================================================================
""".rstrip()

    if not selected:
        return base_text.rstrip() + header + "\n"

    objects = [tree_transmittance_schedule_idf()]
    for candidate in selected:
        objects.extend(shading_surface_idfs(layout_id, candidate))
    return base_text.rstrip() + header + "\n\n" + "\n\n".join(objects) + "\n"


def write_tree_surface_table(candidates: list[Candidate]) -> None:
    TREE_SURFACES_CSV.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "position_id",
        "facade",
        "distance_layer",
        "position_type",
        "corner_label",
        "center_x",
        "center_y",
        "crown_bottom_m",
        "crown_top_m",
        "crown_diameter_m",
        "canopy_model",
        "face_count",
        "face_index",
        "per_face_summer_transmittance",
        "per_face_shoulder_transmittance",
        "per_face_winter_transmittance",
        "target_summer_transmittance",
        "target_shoulder_transmittance",
        "target_winter_transmittance",
    ]
    for vertex_index in range(1, ELLIPSE_SEGMENTS + 1):
        fieldnames.extend([f"v{vertex_index}_x", f"v{vertex_index}_y", f"v{vertex_index}_z"])
    with TREE_SURFACES_CSV.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for candidate in candidates:
            for face_index, vertices in enumerate(canopy_faces(candidate), start=1):
                row: dict[str, object] = {
                    "position_id": candidate.position_id,
                    "facade": candidate.facade,
                    "distance_layer": candidate.distance_layer,
                    "position_type": candidate.position_type,
                    "corner_label": candidate.corner_label,
                    "center_x": candidate.x,
                    "center_y": candidate.y,
                    "crown_bottom_m": CROWN_BOTTOM_M,
                    "crown_top_m": TREE_HEIGHT_M,
                    "crown_diameter_m": CROWN_DIAMETER_M,
                    "canopy_model": CANOPY_MODEL_NAME,
                    "face_count": canopy_face_count(),
                    "face_index": face_index,
                    "per_face_summer_transmittance": round(per_face_transmittance(TARGET_TRANSMITTANCE["summer"]), 6),
                    "per_face_shoulder_transmittance": round(per_face_transmittance(TARGET_TRANSMITTANCE["shoulder"]), 6),
                    "per_face_winter_transmittance": round(per_face_transmittance(TARGET_TRANSMITTANCE["winter"]), 6),
                    "target_summer_transmittance": TARGET_TRANSMITTANCE["summer"],
                    "target_shoulder_transmittance": TARGET_TRANSMITTANCE["shoulder"],
                    "target_winter_transmittance": TARGET_TRANSMITTANCE["winter"],
                }
                for i, (x, y, z) in enumerate(vertices, start=1):
                    row[f"v{i}_x"] = round(x, 4)
                    row[f"v{i}_y"] = round(y, 4)
                    row[f"v{i}_z"] = round(z, 4)
                writer.writerow(row)


def generate_idfs() -> list[dict[str, object]]:
    if not BASE_IDF.exists():
        raise FileNotFoundError(f"Base IDF not found: {BASE_IDF}")
    candidates = load_candidates()
    candidates_by_id = {candidate.position_id: candidate for candidate in candidates}
    layouts = load_layouts()
    base_text = BASE_IDF.read_text(encoding="utf-8", errors="ignore")

    OUTPUT_IDF_DIR.mkdir(parents=True, exist_ok=True)
    for old_idf in OUTPUT_IDF_DIR.glob("L????_*.idf"):
        old_idf.unlink()

    manifest_rows: list[dict[str, object]] = []
    for layout in layouts:
        selected_ids = selected_candidate_ids(layout, candidates)
        selected = [candidates_by_id[position_id] for position_id in selected_ids]
        idf_text = append_tree_shading(base_text, layout, selected)
        filename = f"{layout['layout_id']}_{sanitize_filename(layout['layout_name'])}.idf"
        output_path = OUTPUT_IDF_DIR / filename
        output_path.write_text(idf_text, encoding="utf-8")
        manifest_rows.append(
            {
                "layout_id": layout["layout_id"],
                "layout_name": layout["layout_name"],
                "sample_type": layout["sample_type"],
                "N_tree": len(selected),
                "tree_position_ids": " ".join(selected_ids),
                "idf_path": str(output_path),
                "tree_count": len(selected),
                "canopy_faces_per_tree": canopy_face_count(),
                "shading_surface_count": len(selected) * canopy_face_count(),
            }
        )

    write_tree_surface_table(candidates)
    write_manifest(manifest_rows)
    return manifest_rows


def write_manifest(rows: list[dict[str, object]]) -> None:
    MANIFEST_CSV.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "layout_id",
        "layout_name",
        "sample_type",
        "N_tree",
        "tree_position_ids",
        "idf_path",
        "tree_count",
        "canopy_faces_per_tree",
        "shading_surface_count",
    ]
    with MANIFEST_CSV.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    rows = generate_idfs()
    total_shading_surfaces = sum(int(row["shading_surface_count"]) for row in rows)
    print(f"Wrote {len(rows)} IDF variants to: {OUTPUT_IDF_DIR}")
    print(f"Wrote tree surface table to: {TREE_SURFACES_CSV}")
    print(f"Wrote IDF manifest to: {MANIFEST_CSV}")
    print(f"Total generated tree shading surfaces across layouts: {total_shading_surfaces}")
    print(
        "Tree module: "
        f"height={TREE_HEIGHT_M:.1f} m, crown bottom={CROWN_BOTTOM_M:.1f} m, "
        f"diameter={CROWN_DIAMETER_M:.1f} m, model={CANOPY_MODEL_NAME}, "
        f"canopy faces/tree={canopy_face_count()}"
    )
    print(
        "Seasonal transmittance schedule: "
        f"summer={per_face_transmittance(TARGET_TRANSMITTANCE['summer']):.6f}, "
        f"shoulder={per_face_transmittance(TARGET_TRANSMITTANCE['shoulder']):.6f}, "
        f"winter={per_face_transmittance(TARGET_TRANSMITTANCE['winter']):.6f}"
    )


if __name__ == "__main__":
    main()
