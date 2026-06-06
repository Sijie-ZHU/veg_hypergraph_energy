"""Generate vegetation layout samples from candidate tree positions.

Outputs:
- data/processed/layout_samples.csv
- outputs/tables/layout_sample_summary.csv
- outputs/figures/layout_sample_distribution.png

The sample set contains:
- 1 no-tree baseline
- 41 typical design layouts
- 576 stratified random layouts
"""

from __future__ import annotations

import csv
import math
import random
from collections import Counter, defaultdict
from dataclasses import dataclass
from itertools import product
from pathlib import Path
from statistics import mean

import matplotlib.pyplot as plt


PROJECT_ROOT = Path(__file__).resolve().parents[1]
INPUT_CANDIDATES = PROJECT_ROOT / "data" / "processed" / "candidate_positions.csv"
OUTPUT_LAYOUTS = PROJECT_ROOT / "data" / "processed" / "layout_samples.csv"
OUTPUT_SUMMARY = PROJECT_ROOT / "outputs" / "tables" / "layout_sample_summary.csv"
OUTPUT_FIG = PROJECT_ROOT / "outputs" / "figures" / "layout_sample_distribution.png"

RANDOM_SEED = 20260521
MIN_TREE_SPACING_M = 6.0
RANDOM_REPEATS_PER_STRATUM = 6
MAX_RANDOM_ATTEMPTS_PER_STRATUM = 50_000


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
    sequence_on_facade: int
    position_type: str
    corner_label: str
    corner_south_distance: float | None
    corner_north_distance: float | None
    corner_side_distance: float | None
    influence_south: int
    influence_east: int
    influence_west: int
    influence_north: int
    is_forbidden: bool


def parse_bool(value: str) -> bool:
    return str(value).strip().lower() in {"1", "true", "yes", "y"}


def parse_optional_float(value: str | None) -> float | None:
    if value is None or str(value).strip() == "":
        return None
    return float(value)


def load_candidates(path: Path = INPUT_CANDIDATES) -> list[Candidate]:
    if not path.exists():
        raise FileNotFoundError(f"Candidate-position file does not exist: {path}")

    with path.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        candidates = [
            Candidate(
                position_id=row["position_id"],
                facade=row["facade"],
                facade_primary=row.get("facade_primary", row["facade"]),
                adjacent_facades=row.get("adjacent_facades", row["facade"]),
                distance_layer=row["distance_layer"],
                x=float(row["x"]),
                y=float(row["y"]),
                z=float(row["z"]),
                distance_to_facade=float(row["distance_to_facade"]),
                sequence_on_facade=int(row["sequence_on_facade"]),
                position_type=row.get("position_type", "Edge") or "Edge",
                corner_label=row.get("corner_label", ""),
                corner_south_distance=parse_optional_float(row.get("corner_south_distance")),
                corner_north_distance=parse_optional_float(row.get("corner_north_distance")),
                corner_side_distance=parse_optional_float(row.get("corner_side_distance")),
                influence_south=int(float(row.get("influence_south", int(row["facade"] == "South")) or 0)),
                influence_east=int(float(row.get("influence_east", int(row["facade"] == "East")) or 0)),
                influence_west=int(float(row.get("influence_west", int(row["facade"] == "West")) or 0)),
                influence_north=int(float(row.get("influence_north", int(row["facade"] == "North")) or 0)),
                is_forbidden=parse_bool(row["is_forbidden"]),
            )
            for row in reader
        ]

    expected_ids = [f"P{i:03d}" for i in range(1, len(candidates) + 1)]
    actual_ids = [c.position_id for c in candidates]
    if actual_ids != expected_ids:
        raise ValueError(f"Candidate IDs must be ordered P001-P{len(candidates):03d}")
    return candidates


def candidate_lookup(candidates: list[Candidate]) -> dict[str, Candidate]:
    return {c.position_id: c for c in candidates}


def ids_by(
    candidates: list[Candidate],
    facade: str | None = None,
    layer: str | None = None,
    sequences: list[int] | None = None,
) -> list[str]:
    ids: list[str] = []
    sequence_set = set(sequences) if sequences is not None else None
    for c in candidates:
        if facade is not None and c.facade != facade:
            continue
        if layer is not None and c.distance_layer != layer:
            continue
        if sequence_set is not None and c.sequence_on_facade not in sequence_set:
            continue
        ids.append(c.position_id)
    return ids


def distance(a: Candidate, b: Candidate) -> float:
    return math.sqrt((a.x - b.x) ** 2 + (a.y - b.y) ** 2 + (a.z - b.z) ** 2)


def min_pairwise_distance(selected_ids: list[str], candidates_by_id: dict[str, Candidate]) -> float | None:
    if len(selected_ids) < 2:
        return None
    distances = []
    for i, left_id in enumerate(selected_ids):
        for right_id in selected_ids[i + 1 :]:
            distances.append(distance(candidates_by_id[left_id], candidates_by_id[right_id]))
    return min(distances)


def mean_pairwise_distance(selected_ids: list[str], candidates_by_id: dict[str, Candidate]) -> float | None:
    if len(selected_ids) < 2:
        return None
    distances = []
    for i, left_id in enumerate(selected_ids):
        for right_id in selected_ids[i + 1 :]:
            distances.append(distance(candidates_by_id[left_id], candidates_by_id[right_id]))
    return mean(distances)


def is_spacing_valid(selected_ids: list[str], candidates_by_id: dict[str, Candidate]) -> bool:
    min_dist = min_pairwise_distance(selected_ids, candidates_by_id)
    return min_dist is None or min_dist >= MIN_TREE_SPACING_M - 1e-9


def counts_for(selected_ids: list[str], candidates_by_id: dict[str, Candidate]) -> dict[str, int]:
    selected = [candidates_by_id[pid] for pid in selected_ids]
    facade_counts = Counter(c.facade for c in selected)
    layer_counts = Counter(c.distance_layer for c in selected)
    facade_layer_counts = Counter((c.facade, c.distance_layer) for c in selected)
    n_corner = sum(1 for c in selected if c.position_type == "Corner")
    n_south_corner = sum(1 for c in selected if c.position_type == "Corner" and c.influence_south)
    n_north_corner = sum(1 for c in selected if c.position_type == "Corner" and c.influence_north)
    influence_layer_counts = {
        "South": Counter(c.distance_layer for c in selected if c.influence_south),
        "East": Counter(c.distance_layer for c in selected if c.influence_east),
        "West": Counter(c.distance_layer for c in selected if c.influence_west),
        "North": Counter(c.distance_layer for c in selected if c.influence_north),
    }
    return {
        "N_tree": len(selected_ids),
        "n_south": facade_counts.get("South", 0),
        "n_east": facade_counts.get("East", 0),
        "n_west": facade_counts.get("West", 0),
        "n_north": facade_counts.get("North", 0),
        "n_near": layer_counts.get("Near", 0),
        "n_far": layer_counts.get("Far", 0),
        "n_south_facade": facade_counts.get("South", 0),
        "n_east_facade": facade_counts.get("East", 0),
        "n_west_facade": facade_counts.get("West", 0),
        "n_north_facade": facade_counts.get("North", 0),
        "n_corner_facade": facade_counts.get("Corner", 0),
        "n_south_near": facade_layer_counts.get(("South", "Near"), 0),
        "n_south_far": facade_layer_counts.get(("South", "Far"), 0),
        "n_east_near": facade_layer_counts.get(("East", "Near"), 0),
        "n_east_far": facade_layer_counts.get(("East", "Far"), 0),
        "n_west_near": facade_layer_counts.get(("West", "Near"), 0),
        "n_west_far": facade_layer_counts.get(("West", "Far"), 0),
        "n_north_near": facade_layer_counts.get(("North", "Near"), 0),
        "n_north_far": facade_layer_counts.get(("North", "Far"), 0),
        "n_corner_near": facade_layer_counts.get(("Corner", "Near"), 0),
        "n_corner_far": facade_layer_counts.get(("Corner", "Far"), 0),
        "n_corner": n_corner,
        "has_corner": int(n_corner > 0),
        "n_south_corner": n_south_corner,
        "has_south_corner": int(n_south_corner > 0),
        "n_north_corner": n_north_corner,
        "has_north_corner": int(n_north_corner > 0),
        "n_south_influence": sum(c.influence_south for c in selected),
        "n_east_influence": sum(c.influence_east for c in selected),
        "n_west_influence": sum(c.influence_west for c in selected),
        "n_north_influence": sum(c.influence_north for c in selected),
        "n_south_influence_near": influence_layer_counts["South"].get("Near", 0),
        "n_south_influence_far": influence_layer_counts["South"].get("Far", 0),
        "n_east_influence_near": influence_layer_counts["East"].get("Near", 0),
        "n_east_influence_far": influence_layer_counts["East"].get("Far", 0),
        "n_west_influence_near": influence_layer_counts["West"].get("Near", 0),
        "n_west_influence_far": influence_layer_counts["West"].get("Far", 0),
        "n_north_influence_near": influence_layer_counts["North"].get("Near", 0),
        "n_north_influence_far": influence_layer_counts["North"].get("Far", 0),
    }


def matches_orientation(counts: dict[str, int], pattern: str) -> bool:
    n = counts["N_tree"]
    south = counts.get("n_south_influence", counts["n_south"])
    east = counts.get("n_east_influence", counts["n_east"])
    west = counts.get("n_west_influence", counts["n_west"])
    north = counts.get("n_north_influence", counts.get("n_north", 0))
    lateral_priority_threshold = math.ceil(0.4 * n)

    if pattern == "west_dominant":
        return west >= lateral_priority_threshold and west >= max(south, east, north)
    if pattern == "south_dominant":
        return south >= math.ceil(0.5 * n)
    if pattern == "east_dominant":
        return east >= lateral_priority_threshold and east >= max(south, west, north)
    if pattern == "north_dominant":
        return north >= lateral_priority_threshold and north >= max(south, east, west)
    if pattern == "south_west":
        return south > 0 and west > 0 and south + west >= math.ceil(0.75 * n)
    if pattern == "east_west":
        east_west_threshold = math.ceil(0.75 * n)
        return east > 0 and west > 0 and east + west >= east_west_threshold
    if pattern == "balanced":
        values = [south, east, west, north]
        return all(v > 0 for v in values) and max(values) - min(values) <= 2
    if pattern in {"south_limited", "no_south"}:
        south_limited_limit = math.floor(0.25 * n)
        return south <= south_limited_limit
    raise ValueError(f"Unknown orientation pattern: {pattern}")


def matches_distance(counts: dict[str, int], pattern: str) -> bool:
    n = counts["N_tree"]
    near = counts["n_near"]
    far = counts["n_far"]

    if pattern == "near":
        return near >= math.ceil(0.7 * n)
    if pattern == "far":
        return far >= math.ceil(0.7 * n)
    if pattern == "mixed":
        return abs(near - far) <= 2
    raise ValueError(f"Unknown distance pattern: {pattern}")


def validate_layout(selected_ids: list[str], candidates_by_id: dict[str, Candidate]) -> None:
    if len(set(selected_ids)) != len(selected_ids):
        raise ValueError(f"Layout contains duplicate tree positions: {selected_ids}")
    forbidden = [pid for pid in selected_ids if candidates_by_id[pid].is_forbidden]
    if forbidden:
        raise ValueError(f"Layout contains forbidden positions: {forbidden}")
    if not is_spacing_valid(selected_ids, candidates_by_id):
        min_dist = min_pairwise_distance(selected_ids, candidates_by_id)
        raise ValueError(f"Minimum tree spacing violation ({min_dist:.3f} m): {selected_ids}")


def layout_key(selected_ids: list[str], all_position_ids: list[str]) -> tuple[int, ...]:
    selected_set = set(selected_ids)
    return tuple(1 if pid in selected_set else 0 for pid in all_position_ids)


def classify_orientation(counts: dict[str, int]) -> str:
    for pattern in [
        "west_dominant",
        "south_dominant",
        "east_dominant",
        "north_dominant",
        "south_west",
        "east_west",
        "balanced",
        "south_limited",
    ]:
        if matches_orientation(counts, pattern):
            return pattern
    return "custom"


def normalized_entropy(values: list[int]) -> float | None:
    total = sum(values)
    non_zero = [value for value in values if value > 0]
    if total == 0 or len(values) <= 1:
        return None
    entropy = -sum((value / total) * math.log(value / total) for value in non_zero)
    return entropy / math.log(len(values))


def layout_geometry_features(selected_ids: list[str], candidates_by_id: dict[str, Candidate]) -> dict[str, object]:
    selected = [candidates_by_id[pid] for pid in selected_ids]
    if not selected:
        return {
            "tree_centroid_x": "",
            "tree_centroid_y": "",
            "tree_spread_x": "",
            "tree_spread_y": "",
            "facade_entropy": "",
            "distance_entropy": "",
            "south_window_potential_index": 0.0,
            "west_window_potential_index": 0.0,
            "east_window_potential_index": 0.0,
            "north_window_potential_index": 0.0,
        }

    xs = [c.x for c in selected]
    ys = [c.y for c in selected]
    centroid_x = mean(xs)
    centroid_y = mean(ys)
    spread_x = math.sqrt(mean([(x - centroid_x) ** 2 for x in xs]))
    spread_y = math.sqrt(mean([(y - centroid_y) ** 2 for y in ys]))
    counts = counts_for(selected_ids, candidates_by_id)
    facade_entropy = normalized_entropy([
        counts["n_south_influence"],
        counts["n_east_influence"],
        counts["n_west_influence"],
        counts["n_north_influence"],
    ])
    distance_entropy = normalized_entropy([counts["n_near"], counts["n_far"]])

    south_index = 0.0
    west_index = 0.0
    east_index = 0.0
    north_index = 0.0
    for c in selected:
        if c.influence_south:
            south_distance = c.distance_to_facade if c.facade == "South" else (c.corner_south_distance or abs(c.y))
            south_index += 1.0 / (south_distance + 1.0)
        if c.influence_west:
            west_distance = c.distance_to_facade if c.facade == "West" else (c.corner_side_distance or c.distance_to_facade)
            west_index += 1.0 / (west_distance + 1.0)
        if c.influence_east:
            east_distance = c.distance_to_facade if c.facade == "East" else (c.corner_side_distance or c.distance_to_facade)
            east_index += 1.0 / (east_distance + 1.0)
        if c.influence_north:
            north_distance = c.distance_to_facade if c.facade == "North" else (c.corner_north_distance or c.distance_to_facade)
            north_index += 1.0 / (north_distance + 1.0)

    return {
        "tree_centroid_x": round(centroid_x, 6),
        "tree_centroid_y": round(centroid_y, 6),
        "tree_spread_x": round(spread_x, 6),
        "tree_spread_y": round(spread_y, 6),
        "facade_entropy": "" if facade_entropy is None else round(facade_entropy, 6),
        "distance_entropy": "" if distance_entropy is None else round(distance_entropy, 6),
        "south_window_potential_index": round(south_index, 6),
        "west_window_potential_index": round(west_index, 6),
        "east_window_potential_index": round(east_index, 6),
        "north_window_potential_index": round(north_index, 6),
    }


def classify_distance(counts: dict[str, int]) -> str:
    for pattern in ["near", "far", "mixed"]:
        if matches_distance(counts, pattern):
            return pattern
    return "custom"


def make_layout_record(
    layout_id: str,
    layout_name: str,
    sample_type: str,
    selected_ids: list[str],
    all_position_ids: list[str],
    candidates_by_id: dict[str, Candidate],
    orientation_pattern: str | None = None,
    distance_pattern: str | None = None,
) -> dict[str, object]:
    selected_ids = sorted(selected_ids, key=all_position_ids.index)
    validate_layout(selected_ids, candidates_by_id)
    counts = counts_for(selected_ids, candidates_by_id)
    min_dist = min_pairwise_distance(selected_ids, candidates_by_id)
    mean_dist = mean_pairwise_distance(selected_ids, candidates_by_id)
    design_orientation = orientation_pattern or classify_orientation(counts)
    design_distance = distance_pattern or classify_distance(counts)
    rule_orientation = classify_orientation(counts)
    rule_distance = classify_distance(counts)

    if design_orientation != "none" and not matches_orientation(counts, design_orientation):
        raise ValueError(
            f"Layout {layout_name} has inconsistent orientation label "
            f"{design_orientation!r} for counts {counts}"
        )
    if design_distance != "none" and not matches_distance(counts, design_distance):
        raise ValueError(
            f"Layout {layout_name} has inconsistent distance label "
            f"{design_distance!r} for counts {counts}"
        )

    record: dict[str, object] = {
        "layout_id": layout_id,
        "layout_name": layout_name,
        "sample_type": sample_type,
        "N_tree": counts["N_tree"],
        "orientation_pattern": design_orientation,
        "distance_pattern": design_distance,
        "design_label_orientation": design_orientation,
        "rule_label_orientation": rule_orientation,
        "label_orientation_consistent": design_orientation == "none" or matches_orientation(counts, design_orientation),
        "design_label_distance": design_distance,
        "rule_label_distance": rule_distance,
        "label_distance_consistent": design_distance == "none" or matches_distance(counts, design_distance),
        "n_south": counts["n_south"],
        "n_east": counts["n_east"],
        "n_west": counts["n_west"],
        "n_north": counts["n_north"],
        "n_near": counts["n_near"],
        "n_far": counts["n_far"],
        "n_south_facade": counts["n_south_facade"],
        "n_east_facade": counts["n_east_facade"],
        "n_west_facade": counts["n_west_facade"],
        "n_north_facade": counts["n_north_facade"],
        "n_corner_facade": counts["n_corner_facade"],
        "n_south_near": counts["n_south_near"],
        "n_south_far": counts["n_south_far"],
        "n_east_near": counts["n_east_near"],
        "n_east_far": counts["n_east_far"],
        "n_west_near": counts["n_west_near"],
        "n_west_far": counts["n_west_far"],
        "n_north_near": counts["n_north_near"],
        "n_north_far": counts["n_north_far"],
        "n_corner_near": counts["n_corner_near"],
        "n_corner_far": counts["n_corner_far"],
        "n_corner": counts["n_corner"],
        "has_corner": counts["has_corner"],
        "n_south_corner": counts["n_south_corner"],
        "has_south_corner": counts["has_south_corner"],
        "n_north_corner": counts["n_north_corner"],
        "has_north_corner": counts["has_north_corner"],
        "n_south_influence": counts["n_south_influence"],
        "n_east_influence": counts["n_east_influence"],
        "n_west_influence": counts["n_west_influence"],
        "n_north_influence": counts["n_north_influence"],
        "n_south_influence_near": counts["n_south_influence_near"],
        "n_south_influence_far": counts["n_south_influence_far"],
        "n_east_influence_near": counts["n_east_influence_near"],
        "n_east_influence_far": counts["n_east_influence_far"],
        "n_west_influence_near": counts["n_west_influence_near"],
        "n_west_influence_far": counts["n_west_influence_far"],
        "n_north_influence_near": counts["n_north_influence_near"],
        "n_north_influence_far": counts["n_north_influence_far"],
        "min_tree_distance": "" if min_dist is None else round(min_dist, 6),
        "mean_tree_spacing": "" if mean_dist is None else round(mean_dist, 6),
        "is_valid": True,
    }
    record.update(layout_geometry_features(selected_ids, candidates_by_id))
    selected_set = set(selected_ids)
    for pid in all_position_ids:
        record[f"z_{pid}"] = 1 if pid in selected_set else 0
    return record


def typical_layout_specs(candidates: list[Candidate]) -> list[tuple[str, list[str], str, str]]:
    """Return hand-designed, valid, interpretable typical layout specs."""

    def cids(*position_ids: str) -> list[str]:
        available = {c.position_id for c in candidates}
        missing = [pid for pid in position_ids if pid not in available]
        if missing:
            raise ValueError(f"Unknown corner candidate position(s): {missing}")
        return list(position_ids)

    def s(layer: str, seq: list[int]) -> list[str]:
        return ids_by(candidates, facade="South", layer=layer, sequences=seq)

    def e(layer: str, seq: list[int]) -> list[str]:
        return ids_by(candidates, facade="East", layer=layer, sequences=seq)

    def w(layer: str, seq: list[int]) -> list[str]:
        return ids_by(candidates, facade="West", layer=layer, sequences=seq)

    def n(layer: str, seq: list[int]) -> list[str]:
        return ids_by(candidates, facade="North", layer=layer, sequences=seq)

    def corner(labels: list[str], layer: str | None = None) -> list[str]:
        label_set = set(labels)
        return [
            c.position_id
            for c in candidates
            if c.position_type == "Corner"
            and c.corner_label in label_set
            and (layer is None or c.distance_layer == layer)
        ]

    return [
        ("south_near_row_4", s("Near", [1, 3, 5, 7]), "south_dominant", "near"),
        ("south_near_row_8", s("Near", list(range(1, 9))), "south_dominant", "near"),
        ("south_far_row_8", s("Far", list(range(1, 9))), "south_dominant", "far"),
        ("north_near_row_4", n("Near", [1, 3, 5, 7]), "north_dominant", "near"),
        ("north_near_row_8", n("Near", list(range(1, 9))), "north_dominant", "near"),
        ("north_far_row_8", n("Far", list(range(1, 9))), "north_dominant", "far"),
        ("west_near_row_4", w("Near", [1, 2, 4, 5]), "west_dominant", "near"),
        ("west_far_row_4", w("Far", [1, 2, 4, 5]), "west_dominant", "far"),
        ("east_near_row_4", e("Near", [1, 2, 4, 5]), "east_dominant", "near"),
        ("east_far_row_4", e("Far", [1, 2, 4, 5]), "east_dominant", "far"),
        ("south_west_8", s("Near", [2, 4, 6, 8]) + w("Near", [1, 2, 4, 5]), "south_west", "near"),
        ("south_west_12", s("Near", list(range(1, 9))) + w("Near", [1, 2, 4, 5]), "south_west", "near"),
        ("east_west_8", e("Near", [1, 2, 4, 5]) + w("Near", [1, 2, 4, 5]), "east_west", "near"),
        ("east_west_12", e("Near", list(range(1, 6))) + w("Near", [1, 2, 4, 5]) + s("Near", [2, 6, 8]), "east_west", "near"),
        ("balanced_4", s("Near", [2]) + e("Near", [3]) + w("Near", [3]) + n("Near", [6]), "balanced", "near"),
        ("balanced_8", s("Near", [2, 6]) + e("Near", [1, 5]) + w("Near", [1, 5]) + n("Near", [2, 6]), "balanced", "near"),
        ("balanced_12", s("Near", [1, 3, 5, 7]) + e("Near", [1, 3, 5]) + w("Near", [1, 3, 5]) + n("Near", [2, 6]), "balanced", "near"),
        ("near_only_8", s("Near", [1, 5]) + e("Near", [2, 4]) + w("Near", [2, 4]) + n("Near", [3, 7]), "balanced", "near"),
        ("near_only_12", s("Near", [2, 4, 6]) + e("Near", [1, 3, 5]) + w("Near", [1, 3, 5]) + n("Near", [2, 4, 6]), "balanced", "near"),
        ("far_only_8", s("Far", [1, 5]) + e("Far", [2, 4]) + w("Far", [2, 4]) + n("Far", [3, 7]), "balanced", "far"),
        ("far_only_12", s("Far", [2, 4, 6]) + e("Far", [1, 3, 5]) + w("Far", [1, 3, 5]) + n("Far", [2, 4, 6]), "balanced", "far"),
        ("scattered_8", s("Near", [1]) + s("Far", [7]) + e("Near", [1]) + e("Far", [3]) + w("Near", [1]) + w("Far", [3]) + n("Near", [2]) + n("Far", [6]), "balanced", "mixed"),
        ("scattered_12", s("Near", [1]) + s("Far", [3, 7]) + e("Near", [1, 5]) + e("Far", [2]) + w("Near", [1]) + w("Far", [2, 4]) + n("Near", [1, 5]) + n("Far", [3]), "balanced", "mixed"),
        ("clustered_southwest_8", s("Near", [1, 2, 3, 4]) + w("Near", [1, 2, 3, 4]), "south_west", "near"),
        ("clustered_southwest_12", s("Near", [1, 2, 3, 4, 5, 6]) + s("Far", [8]) + w("Near", list(range(1, 6))), "south_west", "near"),
        ("intermittent_south_4", s("Near", [1, 5]) + s("Far", [3, 7]), "south_dominant", "mixed"),
        ("intermittent_south_8", s("Near", [1, 3, 5, 7]) + s("Far", [2, 4, 6, 8]), "south_dominant", "mixed"),
        ("intermittent_south_west_12", s("Near", [1, 3, 5, 7]) + s("Far", [2, 4, 6, 8]) + w("Near", [1, 4]) + w("Far", [2, 5]), "south_west", "mixed"),
        ("south_limited_8", e("Near", [1, 3]) + e("Far", [2, 5]) + w("Near", [1, 3]) + w("Far", [2, 5]), "south_limited", "mixed"),
        ("low_south_12_far", e("Far", list(range(1, 6))) + w("Far", list(range(1, 6))) + s("Far", [2, 6]), "south_limited", "far"),
        ("low_south_12", e("Near", list(range(1, 6))) + w("Near", list(range(1, 6))) + s("Near", [2, 6]), "south_limited", "near"),
        ("south_far_west_near_12", s("Far", [1, 2, 4, 5, 7, 8]) + s("Near", [3, 6]) + w("Near", [1, 2, 4, 5]), "south_west", "mixed"),
        ("south_corner_near_4", corner(["SW", "SE"], "Near"), "south_dominant", "near"),
        ("south_corner_far_4", corner(["SW", "SE"], "Far"), "south_dominant", "far"),
        ("north_corner_near_4", corner(["NW", "NE"], "Near"), "north_dominant", "near"),
        ("north_corner_far_4", corner(["NW", "NE"], "Far"), "north_dominant", "far"),
        ("corner_augmented_near_8", corner(["SW", "SE"], "Near") + s("Near", [1, 8]) + e("Near", [1]) + w("Near", [1]), "south_dominant", "near"),
        ("corner_augmented_far_8", corner(["SW", "SE"], "Far") + s("Far", [1, 8]) + e("Far", [1]) + w("Far", [1]), "south_dominant", "far"),
        ("corner_east_west_8", corner(["SW", "SE"], "Near") + e("Near", [1, 5]) + w("Near", [1, 5]), "east_west", "near"),
        ("corner_southwest_8", corner(["SW"], None) + s("Near", [1, 2]) + w("Near", [1, 2]), "south_west", "near"),
        ("corner_southeast_8", corner(["SE"], None) + s("Near", [7, 8]) + e("Near", [1, 2]), "east_dominant", "near"),
    ]


def group_candidates(candidates: list[Candidate]) -> dict[tuple[str, str], list[str]]:
    groups: dict[tuple[str, str], list[str]] = defaultdict(list)
    for c in candidates:
        if not c.is_forbidden:
            groups[(c.facade, c.distance_layer)].append(c.position_id)
    return dict(groups)


def allocation_matches(
    allocation: dict[tuple[str, str], int],
    n_tree: int,
    orientation_pattern: str,
    distance_pattern: str,
) -> bool:
    counts = {
        "N_tree": n_tree,
        "n_south": allocation[("South", "Near")] + allocation[("South", "Far")],
        "n_east": allocation[("East", "Near")] + allocation[("East", "Far")],
        "n_west": allocation[("West", "Near")] + allocation[("West", "Far")],
        "n_near": allocation[("South", "Near")] + allocation[("East", "Near")] + allocation[("West", "Near")],
        "n_far": allocation[("South", "Far")] + allocation[("East", "Far")] + allocation[("West", "Far")],
    }
    return matches_orientation(counts, orientation_pattern) and matches_distance(counts, distance_pattern)


def enumerate_allocations(
    n_tree: int,
    orientation_pattern: str,
    distance_pattern: str,
    groups: dict[tuple[str, str], list[str]],
) -> list[dict[tuple[str, str], int]]:
    keys = [
        ("South", "Near"),
        ("South", "Far"),
        ("East", "Near"),
        ("East", "Far"),
        ("West", "Near"),
        ("West", "Far"),
    ]
    ranges = [range(len(groups[key]) + 1) for key in keys]
    allocations = []
    for values in product(*ranges):
        if sum(values) != n_tree:
            continue
        allocation = dict(zip(keys, values))
        if allocation_matches(allocation, n_tree, orientation_pattern, distance_pattern):
            allocations.append(allocation)
    return allocations


def sample_from_allocation(
    allocation: dict[tuple[str, str], int],
    groups: dict[tuple[str, str], list[str]],
    rng: random.Random,
) -> list[str]:
    selected: list[str] = []
    for key, count in allocation.items():
        if count:
            selected.extend(rng.sample(groups[key], count))
    return selected


def generate_random_layout(
    n_tree: int,
    orientation_pattern: str,
    distance_pattern: str,
    candidates_by_id: dict[str, Candidate],
    all_position_ids: list[str],
    groups: dict[tuple[str, str], list[str]],
    used_layout_keys: set[tuple[int, ...]],
    rng: random.Random,
) -> list[str]:
    eligible_ids = [pid for pid in all_position_ids if not candidates_by_id[pid].is_forbidden]

    for _ in range(MAX_RANDOM_ATTEMPTS_PER_STRATUM):
        selected_ids = rng.sample(eligible_ids, n_tree)
        if not is_spacing_valid(selected_ids, candidates_by_id):
            continue
        key = layout_key(selected_ids, all_position_ids)
        if key in used_layout_keys:
            continue
        counts = counts_for(selected_ids, candidates_by_id)
        if not matches_orientation(counts, orientation_pattern):
            continue
        if not matches_distance(counts, distance_pattern):
            continue
        return sorted(selected_ids, key=all_position_ids.index)

    raise RuntimeError(
        "Failed to generate random layout after "
        f"{MAX_RANDOM_ATTEMPTS_PER_STRATUM} attempts: "
        f"N={n_tree}, orientation={orientation_pattern}, distance={distance_pattern}"
    )


def generate_layouts(candidates: list[Candidate]) -> list[dict[str, object]]:
    rng = random.Random(RANDOM_SEED)
    candidates_by_id = candidate_lookup(candidates)
    all_position_ids = [c.position_id for c in candidates]
    used_layout_keys: set[tuple[int, ...]] = set()
    records: list[dict[str, object]] = []

    def add_record(
        layout_name: str,
        sample_type: str,
        selected_ids: list[str],
        orientation_pattern: str | None = None,
        distance_pattern: str | None = None,
    ) -> None:
        key = layout_key(selected_ids, all_position_ids)
        if key in used_layout_keys:
            raise ValueError(f"Duplicate layout generated: {layout_name}")
        layout_id = f"L{len(records):04d}"
        record = make_layout_record(
            layout_id=layout_id,
            layout_name=layout_name,
            sample_type=sample_type,
            selected_ids=selected_ids,
            all_position_ids=all_position_ids,
            candidates_by_id=candidates_by_id,
            orientation_pattern=orientation_pattern,
            distance_pattern=distance_pattern,
        )
        records.append(record)
        used_layout_keys.add(key)

    add_record("no_tree", "baseline", [], "none", "none")

    for name, selected_ids, orientation_pattern, distance_pattern in typical_layout_specs(candidates):
        add_record(name, "typical", selected_ids, orientation_pattern, distance_pattern)

    groups = group_candidates(candidates)
    tree_numbers = [4, 8, 12, 16]
    orientation_patterns = [
        "west_dominant",
        "south_dominant",
        "east_dominant",
        "north_dominant",
        "south_west",
        "east_west",
        "balanced",
        "south_limited",
    ]
    distance_patterns = ["near", "far", "mixed"]

    for n_tree in tree_numbers:
        for orientation_pattern in orientation_patterns:
            for distance_pattern in distance_patterns:
                for repeat in range(1, RANDOM_REPEATS_PER_STRATUM + 1):
                    selected_ids = generate_random_layout(
                        n_tree=n_tree,
                        orientation_pattern=orientation_pattern,
                        distance_pattern=distance_pattern,
                        candidates_by_id=candidates_by_id,
                        all_position_ids=all_position_ids,
                        groups=groups,
                        used_layout_keys=used_layout_keys,
                        rng=rng,
                    )
                    add_record(
                        layout_name=f"random_{n_tree}_{orientation_pattern}_{distance_pattern}_{repeat}",
                        sample_type="random_stratified",
                        selected_ids=selected_ids,
                        orientation_pattern=orientation_pattern,
                        distance_pattern=distance_pattern,
                    )

    validate_layout_records(records, all_position_ids)
    return records


def validate_layout_records(records: list[dict[str, object]], all_position_ids: list[str]) -> None:
    if len(records) != 618:
        raise ValueError(f"Expected 618 layouts, got {len(records)}")

    keys = [tuple(int(record[f"z_{pid}"]) for pid in all_position_ids) for record in records]
    if len(set(keys)) != len(keys):
        raise ValueError("Duplicate layout vectors found in output records")

    sample_counts = Counter(str(record["sample_type"]) for record in records)
    expected = {"baseline": 1, "typical": 41, "random_stratified": 576}
    if dict(sample_counts) != expected:
        raise ValueError(f"Unexpected sample counts: {dict(sample_counts)}")

    random_records = [r for r in records if r["sample_type"] == "random_stratified"]
    strata_counts = Counter(
        (int(r["N_tree"]), str(r["orientation_pattern"]), str(r["distance_pattern"]))
        for r in random_records
    )
    if len(strata_counts) != 96:
        raise ValueError(f"Expected 96 random strata, got {len(strata_counts)}")
    bad = {stratum: count for stratum, count in strata_counts.items() if count != RANDOM_REPEATS_PER_STRATUM}
    if bad:
        raise ValueError(f"Random strata do not all have {RANDOM_REPEATS_PER_STRATUM} repeats: {bad}")


def write_layouts(records: list[dict[str, object]], all_position_ids: list[str]) -> None:
    OUTPUT_LAYOUTS.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "layout_id",
        "layout_name",
        "sample_type",
        "N_tree",
        "orientation_pattern",
        "distance_pattern",
        "design_label_orientation",
        "rule_label_orientation",
        "label_orientation_consistent",
        "design_label_distance",
        "rule_label_distance",
        "label_distance_consistent",
        "n_south",
        "n_east",
        "n_west",
        "n_north",
        "n_near",
        "n_far",
        "n_south_facade",
        "n_east_facade",
        "n_west_facade",
        "n_north_facade",
        "n_corner_facade",
        "n_south_near",
        "n_south_far",
        "n_east_near",
        "n_east_far",
        "n_west_near",
        "n_west_far",
        "n_north_near",
        "n_north_far",
        "n_corner_near",
        "n_corner_far",
        "n_corner",
        "has_corner",
        "n_south_corner",
        "has_south_corner",
        "n_north_corner",
        "has_north_corner",
        "n_south_influence",
        "n_east_influence",
        "n_west_influence",
        "n_north_influence",
        "n_south_influence_near",
        "n_south_influence_far",
        "n_east_influence_near",
        "n_east_influence_far",
        "n_west_influence_near",
        "n_west_influence_far",
        "n_north_influence_near",
        "n_north_influence_far",
        "tree_centroid_x",
        "tree_centroid_y",
        "tree_spread_x",
        "tree_spread_y",
        "facade_entropy",
        "distance_entropy",
        "south_window_potential_index",
        "west_window_potential_index",
        "east_window_potential_index",
        "north_window_potential_index",
        "min_tree_distance",
        "mean_tree_spacing",
        "is_valid",
    ] + [f"z_{pid}" for pid in all_position_ids]

    with OUTPUT_LAYOUTS.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(records)


def write_summary(records: list[dict[str, object]]) -> None:
    OUTPUT_SUMMARY.parent.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, object]] = []

    for sample_type, count in sorted(Counter(str(r["sample_type"]) for r in records).items()):
        rows.append({"summary_type": "sample_type", "category": sample_type, "count": count})

    for n_tree, count in sorted(Counter(int(r["N_tree"]) for r in records).items()):
        rows.append({"summary_type": "N_tree", "category": n_tree, "count": count})

    random_records = [r for r in records if r["sample_type"] == "random_stratified"]
    for pattern, count in sorted(Counter(str(r["orientation_pattern"]) for r in random_records).items()):
        rows.append({"summary_type": "random_orientation", "category": pattern, "count": count})
    for pattern, count in sorted(Counter(str(r["distance_pattern"]) for r in random_records).items()):
        rows.append({"summary_type": "random_distance", "category": pattern, "count": count})

    with OUTPUT_SUMMARY.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["summary_type", "category", "count"])
        writer.writeheader()
        writer.writerows(rows)


def plot_distribution(records: list[dict[str, object]]) -> None:
    OUTPUT_FIG.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(2, 2, figsize=(11, 7.5), dpi=170)

    sample_counts = Counter(str(r["sample_type"]) for r in records)
    axes[0, 0].bar(sample_counts.keys(), sample_counts.values(), color="#4c78a8")
    axes[0, 0].set_title("Sample type counts")
    axes[0, 0].set_ylabel("Layouts")
    axes[0, 0].tick_params(axis="x", rotation=20)

    n_counts = Counter(int(r["N_tree"]) for r in records)
    axes[0, 1].bar([str(k) for k in sorted(n_counts)], [n_counts[k] for k in sorted(n_counts)], color="#72b7b2")
    axes[0, 1].set_title("Tree-count distribution")
    axes[0, 1].set_xlabel("N_tree")
    axes[0, 1].set_ylabel("Layouts")

    random_records = [r for r in records if r["sample_type"] == "random_stratified"]
    orientation_counts = Counter(str(r["orientation_pattern"]) for r in random_records)
    orientation_keys = sorted(orientation_counts)
    axes[1, 0].bar(orientation_keys, [orientation_counts[k] for k in orientation_keys], color="#f58518")
    axes[1, 0].set_title("Random orientation strata")
    axes[1, 0].set_ylabel("Layouts")
    axes[1, 0].tick_params(axis="x", rotation=35)

    distance_counts = Counter(str(r["distance_pattern"]) for r in random_records)
    distance_keys = sorted(distance_counts)
    axes[1, 1].bar(distance_keys, [distance_counts[k] for k in distance_keys], color="#54a24b")
    axes[1, 1].set_title("Random distance strata")
    axes[1, 1].set_ylabel("Layouts")

    fig.suptitle("Vegetation Layout Sample Distribution")
    fig.tight_layout()
    fig.savefig(OUTPUT_FIG, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    candidates = load_candidates()
    all_position_ids = [c.position_id for c in candidates]
    records = generate_layouts(candidates)

    write_layouts(records, all_position_ids)
    write_summary(records)
    plot_distribution(records)

    print(f"Wrote {len(records)} layouts to: {OUTPUT_LAYOUTS}")
    print(f"Wrote summary table to: {OUTPUT_SUMMARY}")
    print(f"Wrote distribution figure to: {OUTPUT_FIG}")
    print("\nSample type counts:")
    for sample_type, count in sorted(Counter(str(r["sample_type"]) for r in records).items()):
        print(f"{sample_type}: {count}")
    print("\nRandom strata:")
    print(f"{4} tree-number levels x {8} orientation patterns x {3} distance patterns x {RANDOM_REPEATS_PER_STRATUM} repeats = 576")


if __name__ == "__main__":
    main()
