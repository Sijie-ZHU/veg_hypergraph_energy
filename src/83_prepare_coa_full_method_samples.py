"""Prepare CoA application-validation samples and EnergyPlus IDFs.

The CoA prototype is used here as an application test on a more complex
building form. Unlike the Medium Office mechanism study, this dataset no longer
uses facade-dominant typical layouts. Candidate positions are generated from a
geometry-driven planting band, and the sample set contains only:

1. a no-tree baseline;
2. stratified random layouts over tree number, distance band, and local
   orientation coverage. Geometric contexts (outer envelope, exterior recess,
   and outer corner) are retained as descriptors instead of being used as
   equal-size strata.

This keeps the CoA case focused on whether the complete workflow can be applied
to a complex footprint, rather than on interpreting direction-specific design
rules.
"""

from __future__ import annotations

import importlib.util
import math
import random
import shutil
import sys
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_81 = PROJECT_ROOT / "src" / "81_coa_complex_applicability_demo.py"
GEOMETRY_BAND_SCRIPT = PROJECT_ROOT / "src" / "89_geometry_driven_planting_band_candidates.py"
GEOMETRY_BAND_CSV = PROJECT_ROOT / "data" / "complex_geometry" / "coa_geometry_band" / "coa_geometry_band_candidate_positions.csv"

DATA_DIR = PROJECT_ROOT / "data" / "complex_geometry" / "coa_full_method"
IDF_DIR = DATA_DIR / "simulation_idfs"
LAYOUTS_CSV = DATA_DIR / "coa_full_layout_samples.csv"
CANDIDATES_CSV = DATA_DIR / "coa_full_candidate_positions.csv"
IDF_MANIFEST_CSV = PROJECT_ROOT / "outputs" / "tables" / "coa_full_idf_manifest.csv"
RUN_PLAN_CSV = PROJECT_ROOT / "outputs" / "tables" / "coa_full_run_plan.csv"
REPORT_PATH = PROJECT_ROOT / "outputs" / "reports" / "coa_full_method_sample_plan.md"
FAILURES_CSV = DATA_DIR / "coa_full_layout_generation_failures.csv"
RUN_ROOT_NAME = "coa_full_method_geometry_band_601_orientation_patterns"

RANDOM_SEED = 20260531
TREE_NUMBERS = [4, 8, 12, 16]
DISTANCE_PATTERNS = ["near", "far", "mixed"]
ORIENTATION_PATTERNS = ["orientation_free", "solar_balanced", "east_west_included", "corner_included", "high_diversity"]
RANDOM_REPEATS_PER_STRATUM = 10
MIN_TREE_SPACING_M = 6.0
ESTIMATED_SECONDS_PER_RUN = 92.0
LOCAL_ORIENTATIONS = ["South", "North", "East", "West", "Corner"]
LOCAL_ORIENTATION_WEIGHTS = {"South": 1.0, "North": 1.0, "East": 1.75, "West": 1.75, "Corner": 1.15}
GEOMETRY_CONTEXT_LABEL = "geometry_context_soft"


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
    context: str
    local_wall_orientation: str
    boundary_segment_id: str
    is_recess: int
    is_outer_corner: int
    corner_label: str


def load_module(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot load {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


coa = load_module(SRC_81, "coa_app_validation_base")


def ensure_geometry_band_candidates() -> None:
    if GEOMETRY_BAND_CSV.exists():
        return
    generator = load_module(GEOMETRY_BAND_SCRIPT, "coa_geometry_band_generator")
    generator.main()


def load_candidates() -> list[Candidate]:
    ensure_geometry_band_candidates()
    df = pd.read_csv(GEOMETRY_BAND_CSV)
    candidates: list[Candidate] = []
    for row in df.to_dict(orient="records"):
        distance_band = str(row["distance_band"])
        distance_layer = "Near" if distance_band.startswith("near") else "Far"
        context = str(row["context"])
        local_orientation = str(row["local_wall_orientation"])
        candidates.append(
            Candidate(
                position_id=str(row["position_id"]),
                facade=local_orientation,
                distance_layer=distance_layer,
                x=float(row["x"]),
                y=float(row["y"]),
                z=float(row.get("z", 0.0)),
                distance_to_facade=float(row["distance_to_boundary_m"]),
                sequence_on_facade=int(float(row.get("sequence_on_segment", 0))),
                source_segment=str(row.get("source_segments", "")),
                segment_length_m=float(row.get("segment_length_m", 0.0)),
                context=context,
                local_wall_orientation=local_orientation,
                boundary_segment_id=str(row["boundary_segment_id"]),
                is_recess=int(float(row.get("is_recess", 0))),
                is_outer_corner=int(float(row.get("is_outer_corner", 0))),
                corner_label=str(row.get("corner_label", "")) if not pd.isna(row.get("corner_label", "")) else "",
            )
        )
    return candidates


def distance(left: Candidate, right: Candidate) -> float:
    return math.hypot(left.x - right.x, left.y - right.y)


def spacing_valid(selected: list[Candidate]) -> bool:
    for i, left in enumerate(selected):
        for right in selected[i + 1 :]:
            if distance(left, right) < MIN_TREE_SPACING_M - 1e-9:
                return False
    return True


def entropy(values: list[int]) -> float:
    total = sum(values)
    if total <= 0:
        return 0.0
    out = 0.0
    for value in values:
        if value > 0:
            p = value / total
            out -= p * math.log(p)
    return float(out / math.log(len(values))) if len(values) > 1 else 0.0


def layout_key(selected: list[Candidate]) -> tuple[str, ...]:
    return tuple(sorted(candidate.position_id for candidate in selected))


def counts_for(selected: list[Candidate]) -> tuple[Counter, Counter, Counter]:
    context_counts = Counter(candidate.context for candidate in selected)
    layer_counts = Counter(candidate.distance_layer for candidate in selected)
    orientation_counts = Counter(candidate.local_wall_orientation for candidate in selected)
    return context_counts, layer_counts, orientation_counts


def matches_distance(selected: list[Candidate], pattern: str) -> bool:
    n = len(selected)
    _context_counts, layer_counts, _orientation_counts = counts_for(selected)
    near = layer_counts["Near"]
    far = layer_counts["Far"]
    if pattern == "near":
        return near >= math.ceil(0.60 * n)
    if pattern == "far":
        return far >= math.ceil(0.60 * n)
    if pattern == "mixed":
        return near >= math.floor(0.35 * n) and far >= math.floor(0.35 * n)
    raise ValueError(pattern)


def min_orientation_groups(n_tree: int) -> int:
    if n_tree <= 4:
        return 2
    if n_tree <= 8:
        return 3
    return 4


def max_orientation_fraction(n_tree: int) -> float:
    if n_tree <= 4:
        return 0.75
    if n_tree <= 8:
        return 0.65
    return 0.60


def matches_local_orientation_balance(selected: list[Candidate]) -> bool:
    n = len(selected)
    if n == 0:
        return True
    _context_counts, _layer_counts, orientation_counts = counts_for(selected)
    nonzero_groups = sum(1 for orientation in LOCAL_ORIENTATIONS if orientation_counts[orientation] > 0)
    if nonzero_groups < min_orientation_groups(n):
        return False
    if max(orientation_counts[orientation] for orientation in LOCAL_ORIENTATIONS) > math.ceil(max_orientation_fraction(n) * n):
        return False
    side_count = orientation_counts["East"] + orientation_counts["West"]
    if n >= 8 and side_count < 1:
        return False
    if n >= 12 and side_count < 2:
        return False
    return True


def matches_orientation_pattern(selected: list[Candidate], pattern: str) -> bool:
    if not matches_local_orientation_balance(selected):
        return False
    n = len(selected)
    _context_counts, _layer_counts, orientation_counts = counts_for(selected)
    south = orientation_counts["South"]
    north = orientation_counts["North"]
    east = orientation_counts["East"]
    west = orientation_counts["West"]
    corner = orientation_counts["Corner"]
    side_count = east + west
    nonzero_groups = sum(1 for orientation in LOCAL_ORIENTATIONS if orientation_counts[orientation] > 0)
    if pattern == "orientation_free":
        return True
    if pattern == "solar_balanced":
        if south < 1 or north < 1:
            return False
        return side_count >= (1 if n <= 4 else 2)
    if pattern == "east_west_included":
        if n <= 4:
            return side_count >= 1
        return east >= 1 and west >= 1
    if pattern == "corner_included":
        return corner >= (1 if n <= 4 else 2)
    if pattern == "high_diversity":
        required_groups = min(5, min_orientation_groups(n) + 1)
        if nonzero_groups < required_groups:
            return False
        if n >= 8 and not (east >= 1 and west >= 1):
            return False
        return max(orientation_counts[orientation] for orientation in LOCAL_ORIENTATIONS) <= math.ceil(0.50 * n)
    raise ValueError(pattern)


def layout_spread_class(selected: list[Candidate]) -> str:
    if len(selected) <= 1:
        return "single"
    xs = np.array([candidate.x for candidate in selected], dtype=float)
    ys = np.array([candidate.y for candidate in selected], dtype=float)
    bbox_diag = math.hypot(float(xs.max() - xs.min()), float(ys.max() - ys.min()))
    if bbox_diag < 30.0:
        return "clustered"
    if bbox_diag > 75.0:
        return "dispersed"
    return "moderate"


def local_orientation_weight(candidate: Candidate, orientation_pattern: str) -> float:
    weight = LOCAL_ORIENTATION_WEIGHTS.get(candidate.local_wall_orientation, 1.0)
    if orientation_pattern == "solar_balanced":
        if candidate.local_wall_orientation in {"South", "North"}:
            weight *= 1.15
        elif candidate.local_wall_orientation in {"East", "West"}:
            weight *= 1.35
    elif orientation_pattern == "east_west_included":
        if candidate.local_wall_orientation in {"East", "West"}:
            weight *= 2.4
        elif candidate.local_wall_orientation == "Corner":
            weight *= 0.85
    elif orientation_pattern == "corner_included":
        if candidate.local_wall_orientation == "Corner":
            weight *= 2.3
    elif orientation_pattern == "high_diversity":
        if candidate.local_wall_orientation in {"East", "West"}:
            weight *= 2.3
        elif candidate.local_wall_orientation == "Corner":
            weight *= 1.35
    return weight


def weighted_candidates(candidates: list[Candidate], orientation_pattern: str, distance_pattern: str, rng: random.Random) -> list[Candidate]:
    weights: list[float] = []
    for candidate in candidates:
        weight = 1.0
        weight *= local_orientation_weight(candidate, orientation_pattern)

        if distance_pattern == "near":
            weight *= 1.8 if candidate.distance_layer == "Near" else 0.75
        elif distance_pattern == "far":
            weight *= 1.8 if candidate.distance_layer == "Far" else 0.75
        weights.append(weight)

    order = list(candidates)
    # Weighted shuffle without replacement by exponential keys.
    keyed = [(math.log(max(rng.random(), 1e-12)) / weights[idx], candidate) for idx, candidate in enumerate(order)]
    keyed.sort(reverse=True, key=lambda item: item[0])
    return [candidate for _key, candidate in keyed]


def random_layout(
    candidates: list[Candidate],
    n_tree: int,
    distance_pattern: str,
    orientation_pattern: str,
    used: set[tuple[str, ...]],
    rng: random.Random,
) -> list[Candidate]:
    for _attempt in range(12000):
        selected: list[Candidate] = []
        for candidate in weighted_candidates(candidates, orientation_pattern, distance_pattern, rng):
            if len(selected) >= n_tree:
                break
            if spacing_valid(selected + [candidate]):
                selected.append(candidate)
        if len(selected) != n_tree:
            continue
        key = layout_key(selected)
        if key in used:
            continue
        if not matches_distance(selected, distance_pattern):
            continue
        if not matches_orientation_pattern(selected, orientation_pattern):
            continue
        return selected
    raise RuntimeError(f"Could not generate layout: N={n_tree}, {distance_pattern}, {orientation_pattern}")


def base_record(
    layout_id: str,
    name: str,
    sample_type: str,
    selected: list[Candidate],
    candidates: list[Candidate],
    distance_pattern: str,
    orientation_pattern: str,
) -> dict[str, object]:
    if not spacing_valid(selected):
        raise ValueError(f"Spacing violation in {layout_id}: {name}")
    selected_ids = {candidate.position_id for candidate in selected}
    context_counts, layer_counts, orientation_counts = counts_for(selected)
    xs = np.array([candidate.x for candidate in selected], dtype=float)
    ys = np.array([candidate.y for candidate in selected], dtype=float)
    dists = [
        distance(left, right)
        for i, left in enumerate(selected)
        for right in selected[i + 1 :]
    ]

    row: dict[str, object] = {
        "layout_id": layout_id,
        "layout_name": name,
        "sample_type": sample_type,
        "N_tree": len(selected),
        "distance_pattern": distance_pattern,
        "context_pattern": "none" if sample_type == "baseline" else GEOMETRY_CONTEXT_LABEL,
        "orientation_pattern": orientation_pattern,
        "selected_ids": ";".join(sorted(selected_ids)),
        "selected_positions": ";".join(sorted(selected_ids)),
        "n_near": layer_counts["Near"],
        "n_far": layer_counts["Far"],
        "n_outer_envelope": context_counts["outer_envelope"],
        "n_recess": context_counts["recess"],
        "n_outer_corner": context_counts["outer_corner"],
        "n_corner": context_counts["outer_corner"],
        "has_corner": int(context_counts["outer_corner"] > 0),
        "has_recess": int(context_counts["recess"] > 0),
        "n_local_south": orientation_counts["South"],
        "n_local_east": orientation_counts["East"],
        "n_local_west": orientation_counts["West"],
        "n_local_north": orientation_counts["North"],
        "n_local_corner": orientation_counts["Corner"],
        # Legacy columns kept so downstream scripts do not break; they now mean
        # local wall orientation counts rather than design-intent facade groups.
        "n_south": orientation_counts["South"],
        "n_east": orientation_counts["East"],
        "n_west": orientation_counts["West"],
        "n_north": orientation_counts["North"],
        "n_south_facade": orientation_counts["South"],
        "n_east_facade": orientation_counts["East"],
        "n_west_facade": orientation_counts["West"],
        "n_north_facade": orientation_counts["North"],
        "tree_centroid_x": float(xs.mean()) if len(xs) else 0.0,
        "tree_centroid_y": float(ys.mean()) if len(ys) else 0.0,
        "tree_spread_x": float(xs.std(ddof=0)) if len(xs) else 0.0,
        "tree_spread_y": float(ys.std(ddof=0)) if len(ys) else 0.0,
        "tree_bbox_width": float(xs.max() - xs.min()) if len(xs) else 0.0,
        "tree_bbox_depth": float(ys.max() - ys.min()) if len(ys) else 0.0,
        "min_tree_distance": float(min(dists)) if dists else 0.0,
        "mean_tree_spacing": float(np.mean(dists)) if dists else 0.0,
        "context_entropy": entropy([context_counts[c] for c in ["outer_envelope", "recess", "outer_corner"]]),
        "distance_entropy": entropy([layer_counts["Near"], layer_counts["Far"]]),
        "local_orientation_entropy": entropy([orientation_counts[o] for o in ["South", "East", "West", "North", "Corner"]]),
        "layout_spread_class": layout_spread_class(selected),
    }

    for context in ["outer_envelope", "recess", "outer_corner"]:
        prefix = context.replace("outer_", "").replace("_envelope", "outer").replace("_corner", "corner")
        row[f"n_{prefix}_near"] = sum(1 for c in selected if c.context == context and c.distance_layer == "Near")
        row[f"n_{prefix}_far"] = sum(1 for c in selected if c.context == context and c.distance_layer == "Far")

    # Simple potential descriptors retained as low-cost covariates.
    for orientation in ["South", "East", "West", "North"]:
        key = orientation.lower()
        row[f"{key}_window_potential_index"] = float(
            sum(1.0 / (candidate.distance_to_facade + 1.0) for candidate in selected if candidate.local_wall_orientation == orientation)
        )

    for candidate in candidates:
        row[f"z_{candidate.position_id}"] = 1 if candidate.position_id in selected_ids else 0
    return row


def generate_layouts(candidates: list[Candidate]) -> pd.DataFrame:
    rng = random.Random(RANDOM_SEED)
    used: set[tuple[str, ...]] = set()
    records: list[dict[str, object]] = []
    failures: list[dict[str, object]] = []

    records.append(base_record("CF000", "no_tree", "baseline", [], candidates, "none", "none"))
    used.add(tuple())
    next_id = 1
    for n_tree in TREE_NUMBERS:
        for distance_pattern in DISTANCE_PATTERNS:
            for orientation_pattern in ORIENTATION_PATTERNS:
                for repeat in range(1, RANDOM_REPEATS_PER_STRATUM + 1):
                    try:
                        selected = random_layout(candidates, n_tree, distance_pattern, orientation_pattern, used, rng)
                    except RuntimeError as exc:
                        failures.append(
                            {
                                "N_tree": n_tree,
                                "distance_pattern": distance_pattern,
                                "orientation_pattern": orientation_pattern,
                                "repeat": repeat,
                                "message": str(exc),
                            }
                        )
                        continue
                    used.add(layout_key(selected))
                    name = f"random_N{n_tree}_{distance_pattern}_{orientation_pattern}_{repeat}"
                    records.append(
                        base_record(
                            f"CF{next_id:03d}",
                            name,
                            "random_stratified",
                            selected,
                            candidates,
                            distance_pattern,
                            orientation_pattern,
                        )
                    )
                    next_id += 1

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    if failures:
        pd.DataFrame(failures).to_csv(FAILURES_CSV, index=False, encoding="utf-8-sig")
    elif FAILURES_CSV.exists():
        FAILURES_CSV.unlink()
    return pd.DataFrame(records)


def write_candidates(candidates: list[Candidate]) -> None:
    rows = [candidate.__dict__ | {"is_forbidden": 0} for candidate in candidates]
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(CANDIDATES_CSV, index=False, encoding="utf-8-sig")


def write_idfs(layouts: pd.DataFrame, candidates: list[Candidate]) -> pd.DataFrame:
    IDF_DIR.mkdir(parents=True, exist_ok=True)
    base_text = coa.SOURCE_IDF.read_text(encoding="utf-8", errors="ignore")
    base_text = coa.ensure_outputs(base_text)
    rows = []
    for row in layouts.to_dict(orient="records"):
        selected = coa.selected_candidates_from_layout(row, candidates)
        out_path = IDF_DIR / f"{row['layout_id']}_{coa.sanitize_filename(str(row['layout_name']))}.idf"
        out_path.write_text(coa.append_tree_shading(base_text, row, selected), encoding="utf-8")
        rows.append(
            {
                "layout_id": row["layout_id"],
                "layout_name": row["layout_name"],
                "sample_type": row["sample_type"],
                "N_tree": row["N_tree"],
                "distance_pattern": row["distance_pattern"],
                "context_pattern": row["context_pattern"],
                "orientation_pattern": row["orientation_pattern"],
                "idf_path": str(out_path),
                "expected_run_dir": str(Path(r"E:\eplus_runs") / RUN_ROOT_NAME / f"{row['layout_id']}_{coa.sanitize_filename(str(row['layout_name']))}"),
                "shading_surface_count": len(selected) * 2,
            }
        )
    return pd.DataFrame(rows)


def write_report(layouts: pd.DataFrame, candidates: list[Candidate], manifest: pd.DataFrame) -> None:
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    n_runs = len(layouts)
    estimated_hours = n_runs * ESTIMATED_SECONDS_PER_RUN / 3600.0
    type_counts = layouts["sample_type"].value_counts().to_dict()
    n_by_tree = layouts.groupby("N_tree").size().to_dict()
    random_layouts = layouts[layouts["sample_type"].eq("random_stratified")]
    distance_table = random_layouts.groupby("distance_pattern").size().to_dict()
    orientation_table = random_layouts.groupby("orientation_pattern").size().to_dict()
    context_means = (
        random_layouts[["n_outer_envelope", "n_recess", "n_outer_corner", "has_recess", "has_corner"]]
        .mean()
        .round(3)
        .to_dict()
    )
    orientation_means = (
        random_layouts
        .groupby("N_tree")[["n_local_south", "n_local_north", "n_local_east", "n_local_west", "n_local_corner", "local_orientation_entropy"]]
        .mean()
        .round(3)
        .to_dict(orient="index")
    )
    lines = [
        "# CoA full-method sample plan",
        "",
        "This dataset is for application validation on the CoA complex office prototype.",
        "Mechanism-oriented typical layouts are intentionally omitted; the dataset uses stratified random layouts only.",
        "",
        f"- Candidate tree positions: {len(candidates)}.",
        f"- Total layouts including no-tree baseline: {n_runs}.",
        f"- Sample types: {type_counts}.",
        f"- Layout count by tree number: {n_by_tree}.",
        f"- Distance strata: {distance_table}.",
        f"- Local-orientation strata: {orientation_table}.",
        f"- Geometry context is not forced as an equal stratum; mean context descriptors: {context_means}.",
        f"- Local-orientation soft balance: min groups 2/3/4 for N=4/8/12-16, side-orientation coverage for N>=8.",
        f"- Mean local-orientation counts by tree number: {orientation_means}.",
        f"- Estimated sequential EnergyPlus time at {ESTIMATED_SECONDS_PER_RUN:.0f} s/run: {estimated_hours:.2f} h.",
        "",
        "Next stages:",
        "",
        "1. Run all IDFs with EnergyPlus and extract annual cooling/heating/total/peak results.",
        "2. Build CoA-specific ray-traced dynamic hypergraph features from the geometry-band candidates.",
        "3. Train the CoA surrogate and screen a larger optimization candidate pool.",
        "4. Re-simulate representative optimized layouts with EnergyPlus.",
        "",
        f"Candidate file: `{CANDIDATES_CSV}`",
        f"Layout file: `{LAYOUTS_CSV}`",
        f"IDF manifest: `{IDF_MANIFEST_CSV}`",
        f"Run plan: `{RUN_PLAN_CSV}`",
    ]
    REPORT_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    candidates = load_candidates()
    write_candidates(candidates)
    layouts = generate_layouts(candidates)
    layouts.to_csv(LAYOUTS_CSV, index=False, encoding="utf-8-sig")
    manifest = write_idfs(layouts, candidates)
    IDF_MANIFEST_CSV.parent.mkdir(parents=True, exist_ok=True)
    manifest.to_csv(IDF_MANIFEST_CSV, index=False, encoding="utf-8-sig")
    shutil.copy2(IDF_MANIFEST_CSV, RUN_PLAN_CSV)
    write_report(layouts, candidates, manifest)
    print(CANDIDATES_CSV)
    print(LAYOUTS_CSV)
    print(IDF_MANIFEST_CSV)
    print(REPORT_PATH)
    print(layouts["sample_type"].value_counts().to_string())
    print(layouts.groupby("N_tree").size().to_string())


if __name__ == "__main__":
    main()
