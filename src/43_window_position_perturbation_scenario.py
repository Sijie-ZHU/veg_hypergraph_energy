"""Window-position perturbation scenario for tree-window transfer testing.

The scenario keeps the building size, wall constructions, WWR, weather file,
operation schedules, zoning, and candidate tree positions unchanged. Only the
horizontal positions of the facade window strips are perturbed. This isolates
the effect of changed tree-window geometry on the dynamic-hypergraph features.

Workflow:
- Build a perturbed-window base IDF.
- Rebuild ray-traced dynamic-hypergraph features.
- Train the proposed surrogate on the original geometry and make zero-shot
  predictions for the perturbed-window scenario.
- Screen a larger candidate pool and verify selected optimized layouts with
  EnergyPlus.

Outputs are namespaced under data/window_position_perturbation and
outputs/tables|reports|figures/window_perturbation_*.
"""

from __future__ import annotations

import argparse
import importlib.util
import math
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
DATA_DIR = PROJECT_ROOT / "data"
TABLE_DIR = PROJECT_ROOT / "outputs" / "tables"
REPORT_DIR = PROJECT_ROOT / "outputs" / "reports"
FIG_DIR = PROJECT_ROOT / "outputs" / "figures"

SCENARIO_NAME = "window_position_perturbation"
SCENARIO_DIR = DATA_DIR / SCENARIO_NAME
SCENARIO_PROTOTYPE_DIR = SCENARIO_DIR / "prototype"
SCENARIO_RAYTRACE_DIR = SCENARIO_DIR / "raytrace_hypergraph"
SCENARIO_IDF_DIR = SCENARIO_DIR / "simulation_idfs"
SCENARIO_RUN_SCOPE = SCENARIO_NAME

BASE_IDF = DATA_DIR / "prototype" / "medium_office_base.idf"
PERTURBED_IDF = SCENARIO_PROTOTYPE_DIR / "medium_office_base_window_perturbed.idf"
LAYOUTS_CSV = DATA_DIR / "processed" / "layout_samples.csv"
ORIGINAL_OVERLAP_CSV = DATA_DIR / "raytrace_hypergraph" / "layout_overlap_tree_raytrace_summary.csv"

DEFAULT_ENERGYPLUS_EXE = Path(r"E:\EnergyPlusV22-1-0\energyplus.exe")
DEFAULT_EPW = Path(r"E:\能耗优化\TMYx\CHN_JS_Nanjing.582380_TMYx.2009-2023.epw")
DEFAULT_RUN_ROOT = Path(r"E:\eplus_runs")

PERTURBATION_SEED = 20260527
WINDOW_MIN_GAP_M = 0.45
POOL_REPEATS_PER_STRATUM = 60

TARGETS = [
    "annual_cooling_kwh_pct_change",
    "annual_heating_kwh_pct_change",
    "annual_total_hvac_kwh_pct_change",
    "peak_cooling_kw_pct_change",
]

TARGET_LABELS = {
    "annual_cooling_kwh_pct_change": "Cooling",
    "annual_heating_kwh_pct_change": "Heating",
    "annual_total_hvac_kwh_pct_change": "Total HVAC",
    "peak_cooling_kw_pct_change": "Peak cooling",
}

OBJECTIVE_TARGETS = [
    "annual_total_hvac_kwh_pct_change",
    "peak_cooling_kw_pct_change",
    "annual_heating_kwh_pct_change",
]

BUILDING_METRICS = [
    "annual_cooling_kwh",
    "annual_heating_kwh",
    "annual_total_hvac_kwh",
    "peak_cooling_kw",
    "peak_heating_kw",
]


def load_module(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot import module from {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


loc = load_module(SRC_DIR / "03_localize_medium_office_idf.py", "idf_localize_for_window_perturbation")
tree_idf_mod = load_module(SRC_DIR / "05_generate_tree_shading_idfs.py", "tree_idf_for_window_perturbation")
run_mod = load_module(SRC_DIR / "08_run_energyplus_batch.py", "run_eplus_for_window_perturbation")
extract_mod = load_module(SRC_DIR / "09_extract_energyplus_results.py", "extract_eplus_for_window_perturbation")
sur = load_module(SRC_DIR / "25_train_surrogate_baselines.py", "surrogate_for_window_perturbation")
opt_mod = load_module(SRC_DIR / "32_generate_surrogate_optimization_candidates.py", "opt_pool_for_window_perturbation")
overlap_mod = load_module(SRC_DIR / "42_build_overlap_raytrace_features.py", "overlap_for_window_perturbation")


@dataclass(frozen=True)
class WindowBox:
    name: str
    parent: str
    facade: str
    floor: str
    u_min: float
    u_max: float
    z_min: float
    z_max: float
    area: float

    @property
    def width(self) -> float:
        return self.u_max - self.u_min

    @property
    def u_center(self) -> float:
        return 0.5 * (self.u_min + self.u_max)


def floor_from_parent(parent_name: str) -> str:
    lowered = parent_name.lower()
    if "_bot_" in lowered or "bottom" in lowered:
        return "bottom"
    if "_mid_" in lowered:
        return "middle"
    if "_top_" in lowered:
        return "top"
    return "unknown"


def safe_name(text: str) -> str:
    return run_mod.safe_name(str(text))


def surface_orientation_from_name(name: str) -> str:
    lowered = name.lower()
    if "south" in lowered:
        return "South"
    if "north" in lowered:
        return "North"
    if "east" in lowered:
        return "East"
    if "west" in lowered:
        return "West"
    return ""


def window_box(window: object, parent: object) -> WindowBox:
    parent_vertices = loc.polygon_vertices(parent.fields, 11)
    window_vertices = loc.polygon_vertices(window.fields, 9)
    plane = loc.wall_plane_from_vertices(parent_vertices)
    us = [loc.vertex_u(v, plane) for v in window_vertices]
    zs = [v[2] for v in window_vertices]
    facade = surface_orientation_from_name(parent.name)
    return WindowBox(
        name=window.name,
        parent=parent.name,
        facade=facade,
        floor=floor_from_parent(parent.name),
        u_min=min(us),
        u_max=max(us),
        z_min=min(zs),
        z_max=max(zs),
        area=loc.polygon_area(window_vertices),
    )


def generate_gap_pattern(remaining_width: float, gap_count: int, rng: np.random.Generator) -> np.ndarray:
    min_gap = min(WINDOW_MIN_GAP_M, remaining_width / gap_count * 0.45)
    free_width = max(0.0, remaining_width - min_gap * gap_count)
    weights = rng.lognormal(mean=0.0, sigma=1.15, size=gap_count)
    weights = weights / weights.sum()
    return min_gap + free_width * weights


def build_window_position_perturbation() -> tuple[pd.DataFrame, pd.DataFrame]:
    objects = loc.parse_idf(BASE_IDF)
    building_surfaces = {
        obj.name: obj
        for obj in objects
        if loc.object_type(obj) == "buildingsurface:detailed"
        and len(obj.fields) > 5
        and obj.fields[1].strip().lower() == "wall"
        and obj.fields[5].strip().lower() == "outdoors"
    }
    windows = [
        obj
        for obj in objects
        if loc.object_type(obj) == "fenestrationsurface:detailed"
        and len(obj.fields) > 3
        and obj.fields[1].strip().lower() == "window"
        and obj.fields[3].strip() in building_surfaces
    ]

    windows_by_parent: dict[str, list[object]] = {}
    for window in windows:
        windows_by_parent.setdefault(window.fields[3].strip(), []).append(window)

    old_boxes = [window_box(window, building_surfaces[window.fields[3].strip()]) for window in windows]
    rng = np.random.default_rng(PERTURBATION_SEED)

    # Use one horizontal pattern per facade so that windows remain vertically
    # aligned across floors while shifting relative to the fixed tree positions.
    pattern_by_facade: dict[str, np.ndarray] = {}
    first_parent_by_facade: dict[str, str] = {}
    for parent_name in sorted(windows_by_parent):
        parent = building_surfaces[parent_name]
        facade = surface_orientation_from_name(parent.name)
        if facade not in pattern_by_facade:
            parent_vertices = loc.polygon_vertices(parent.fields, 11)
            plane = loc.wall_plane_from_vertices(parent_vertices)
            sorted_windows = sorted(
                windows_by_parent[parent_name],
                key=lambda w: window_box(w, parent).u_center,
            )
            widths = [window_box(w, parent).width for w in sorted_windows]
            remaining = plane.width - sum(widths)
            if remaining <= 0:
                raise ValueError(f"No free facade width for perturbing windows on {parent_name}")
            pattern_by_facade[facade] = generate_gap_pattern(remaining, len(widths) + 1, rng)
            first_parent_by_facade[facade] = parent_name

    mapping_rows: list[dict[str, object]] = []
    for parent_name, parent_windows in sorted(windows_by_parent.items()):
        parent = building_surfaces[parent_name]
        facade = surface_orientation_from_name(parent.name)
        parent_vertices = loc.polygon_vertices(parent.fields, 11)
        plane = loc.wall_plane_from_vertices(parent_vertices)
        sorted_windows = sorted(parent_windows, key=lambda w: window_box(w, parent).u_center)
        gaps = pattern_by_facade[facade]
        current_u = plane.u_min + gaps[0]
        for i, window in enumerate(sorted_windows):
            old = window_box(window, parent)
            width = old.width
            u0 = current_u
            u1 = current_u + width
            new_vertices = loc.window_vertices_from_parent(parent, u0, u1, old.z_min, old.z_max)
            loc.set_polygon_vertices(window.fields, 9, new_vertices)
            new_area = loc.polygon_area(new_vertices)
            mapping_rows.append(
                {
                    "window_name": window.name,
                    "parent_surface": parent_name,
                    "facade": facade,
                    "floor": old.floor,
                    "old_u_min": old.u_min,
                    "old_u_max": old.u_max,
                    "old_u_center": old.u_center,
                    "new_u_min": u0,
                    "new_u_max": u1,
                    "new_u_center": 0.5 * (u0 + u1),
                    "u_shift_m": 0.5 * (u0 + u1) - old.u_center,
                    "z_min": old.z_min,
                    "z_max": old.z_max,
                    "old_area_m2": old.area,
                    "new_area_m2": new_area,
                    "area_delta_m2": new_area - old.area,
                    "pattern_source_parent": first_parent_by_facade[facade],
                }
            )
            current_u = u1 + gaps[i + 1]

    SCENARIO_PROTOTYPE_DIR.mkdir(parents=True, exist_ok=True)
    loc.write_idf(objects, PERTURBED_IDF)
    mapping = pd.DataFrame(mapping_rows)
    mapping.to_csv(TABLE_DIR / "window_perturbation_window_mapping.csv", index=False, encoding="utf-8-sig")

    wwr_rows = []
    for label, idf_path in [("base", BASE_IDF), ("perturbed", PERTURBED_IDF)]:
        objs = loc.parse_idf(idf_path)
        walls = [
            obj
            for obj in objs
            if loc.object_type(obj) == "buildingsurface:detailed"
            and len(obj.fields) > 5
            and obj.fields[1].strip().lower() == "wall"
            and obj.fields[5].strip().lower() == "outdoors"
        ]
        wins = [
            obj
            for obj in objs
            if loc.object_type(obj) == "fenestrationsurface:detailed"
            and len(obj.fields) > 3
            and obj.fields[1].strip().lower() == "window"
        ]
        for facade in ["South", "East", "West", "North"]:
            wall_area = sum(
                loc.polygon_area(loc.polygon_vertices(w.fields, 11))
                for w in walls
                if surface_orientation_from_name(w.name) == facade
            )
            window_area = sum(
                loc.polygon_area(loc.polygon_vertices(w.fields, 9))
                for w in wins
                if surface_orientation_from_name(w.name) == facade
            )
            wwr_rows.append(
                {
                    "scenario": label,
                    "facade": facade,
                    "wall_area_m2": wall_area,
                    "window_area_m2": window_area,
                    "wwr": window_area / wall_area if wall_area else 0.0,
                    "window_count": sum(1 for w in wins if surface_orientation_from_name(w.name) == facade),
                }
            )
    wwr = pd.DataFrame(wwr_rows)
    wwr.to_csv(TABLE_DIR / "window_perturbation_wwr_check.csv", index=False, encoding="utf-8-sig")
    return mapping, wwr


def set_overlap_idf(idf_path: Path) -> None:
    overlap_mod.ray.IDF_PATH = idf_path


def build_overlap_features_for_layouts(layouts: pd.DataFrame, prefix: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    set_overlap_idf(PERTURBED_IDF)
    summary, diagnostics, zone_time = overlap_mod.build_overlap_features(layouts, return_zone_time=True)
    SCENARIO_RAYTRACE_DIR.mkdir(parents=True, exist_ok=True)
    summary.to_csv(SCENARIO_RAYTRACE_DIR / f"{prefix}_layout_overlap_tree_raytrace_summary.csv", index=False, encoding="utf-8-sig")
    zone_time.to_csv(SCENARIO_RAYTRACE_DIR / f"{prefix}_layout_overlap_tree_raytrace_zone_time_summary.csv", index=False, encoding="utf-8-sig")
    if diagnostics is not None and not diagnostics.empty:
        diagnostics.to_csv(SCENARIO_RAYTRACE_DIR / f"{prefix}_overlap_tree_raytrace_diagnostics_by_n.csv", index=False, encoding="utf-8-sig")
    return summary, zone_time


def original_training_data() -> tuple[pd.DataFrame, list[str], list[str]]:
    train_df = sur.read_data().copy()
    overlap = pd.read_csv(ORIGINAL_OVERLAP_CSV)
    drop_cols = [col for col in ["layout_name", "sample_type", "N_tree"] if col in overlap.columns]
    train_df = train_df.merge(overlap.drop(columns=drop_cols, errors="ignore"), on="layout_id", how="left")
    numeric_features = [
        col for col in sur.GEOMETRY_NUMERIC if col in train_df.columns
    ] + sorted(col for col in train_df.columns if col.startswith("overlap_raytrace_"))
    categorical_features = [col for col in sur.GEOMETRY_CATEGORICAL if col in train_df.columns]
    for col in numeric_features:
        train_df[col] = pd.to_numeric(train_df[col], errors="coerce").fillna(0.0)
    for col in categorical_features:
        train_df[col] = train_df[col].fillna("none").astype(str)
    return train_df, list(dict.fromkeys(numeric_features)), categorical_features


def prepare_prediction_frame(layouts: pd.DataFrame, overlap_summary: pd.DataFrame, numeric_features: list[str], categorical_features: list[str]) -> pd.DataFrame:
    drop_cols = [col for col in ["layout_name", "sample_type", "N_tree"] if col in overlap_summary.columns]
    df = layouts.merge(overlap_summary.drop(columns=drop_cols, errors="ignore"), on="layout_id", how="left")
    for col in numeric_features:
        if col not in df.columns:
            df[col] = 0.0
        df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0.0)
    for col in categorical_features:
        if col not in df.columns:
            df[col] = "none"
        df[col] = df[col].fillna("none").astype(str)
    return df


def train_zero_shot_models(train_df: pd.DataFrame, numeric_features: list[str], categorical_features: list[str]) -> dict[str, object]:
    models = {}
    features = numeric_features + categorical_features
    for target in TARGETS:
        model = sur.make_model(numeric_features, categorical_features)
        model.fit(train_df[features], train_df[target])
        models[target] = model
    return models


def predict_with_models(df: pd.DataFrame, models: dict[str, object], numeric_features: list[str], categorical_features: list[str], prefix: str) -> pd.DataFrame:
    out = df.copy()
    features = numeric_features + categorical_features
    for target, model in models.items():
        out[f"{prefix}_{target}"] = model.predict(out[features])
    return out


def selected_position_string(row: pd.Series, position_ids: list[str]) -> str:
    return ";".join(pid for pid in position_ids if int(row.get(f"z_{pid}", 0)) == 1)


def generate_scenario_idfs(layouts_to_run: pd.DataFrame, manifest_filename: str = "window_perturbation_idf_manifest.csv") -> pd.DataFrame:
    candidates = tree_idf_mod.load_candidates()
    candidates_by_id = {candidate.position_id: candidate for candidate in candidates}
    base_text = PERTURBED_IDF.read_text(encoding="utf-8", errors="ignore")
    SCENARIO_IDF_DIR.mkdir(parents=True, exist_ok=True)
    rows = []
    for _, row in layouts_to_run.iterrows():
        layout = row.to_dict()
        selected_ids = [candidate.position_id for candidate in candidates if int(layout.get(f"z_{candidate.position_id}", 0)) == 1]
        selected = [candidates_by_id[pid] for pid in selected_ids]
        idf_text = tree_idf_mod.append_tree_shading(base_text, layout, selected)
        filename = f"{layout['layout_id']}_{safe_name(layout['layout_name'])}.idf"
        idf_path = SCENARIO_IDF_DIR / filename
        idf_path.write_text(idf_text, encoding="utf-8")
        rows.append(
            {
                "layout_id": layout["layout_id"],
                "layout_name": layout["layout_name"],
                "sample_type": layout.get("sample_type", "window_perturbation"),
                "window_perturbation_role": layout.get("window_perturbation_role", ""),
                "N_tree": int(layout["N_tree"]),
                "selected_positions": ";".join(selected_ids),
                "idf_path": str(idf_path),
                "tree_count": len(selected_ids),
                "shading_surface_count": len(selected_ids) * tree_idf_mod.canopy_face_count(),
            }
        )
    manifest = pd.DataFrame(rows)
    manifest.to_csv(TABLE_DIR / manifest_filename, index=False, encoding="utf-8-sig")
    return manifest


def run_energyplus_manifest(
    idf_manifest: pd.DataFrame,
    energyplus_exe: Path,
    epw: Path,
    run_root: Path,
    max_workers: int,
    force: bool,
) -> pd.DataFrame:
    if not energyplus_exe.exists():
        raise FileNotFoundError(f"EnergyPlus executable not found: {energyplus_exe}")
    if not epw.exists():
        raise FileNotFoundError(f"EPW file not found: {epw}")
    weather_path = run_mod.prepare_common_weather(epw, run_root)
    runs = []
    for _, row in idf_manifest.iterrows():
        run_dir = run_root / SCENARIO_RUN_SCOPE / f"{row['layout_id']}_{safe_name(row['layout_name'])}"
        runs.append(
            run_mod.LayoutRun(
                layout_id=str(row["layout_id"]),
                layout_name=str(row["layout_name"]),
                sample_type=str(row["sample_type"]),
                n_tree=int(row["N_tree"]),
                source_idf=Path(row["idf_path"]),
                run_dir=run_dir,
            )
        )

    print(f"Running {len(runs)} window-perturbation EnergyPlus case(s).", flush=True)
    results: list[dict[str, object]] = []
    with ProcessPoolExecutor(max_workers=max_workers) as executor:
        futures = {
            executor.submit(
                run_mod.run_one_simulation,
                run,
                str(energyplus_exe),
                str(weather_path),
                force,
                False,
            ): run
            for run in runs
        }
        for future in as_completed(futures):
            run = futures[future]
            try:
                result = future.result()
            except Exception as exc:  # noqa: BLE001
                result = {
                    "layout_id": run.layout_id,
                    "layout_name": run.layout_name,
                    "sample_type": run.sample_type,
                    "N_tree": run.n_tree,
                    "run_dir": str(run.run_dir),
                    "status": f"exception: {exc}",
                    "return_code": -1,
                    "runtime_sec": "",
                }
            role = idf_manifest.set_index("layout_id").loc[result["layout_id"], "window_perturbation_role"]
            result["window_perturbation_role"] = role
            results.append(result)
            elapsed = result.get("runtime_sec", "")
            print(f"[{len(results):02d}/{len(runs):02d}] {result['layout_id']} {result['status']} ({elapsed} s)", flush=True)

    manifest = pd.DataFrame(sorted(results, key=lambda r: str(r["layout_id"])))
    manifest.to_csv(TABLE_DIR / "window_perturbation_eplus_run_manifest.csv", index=False, encoding="utf-8-sig")
    failures = manifest[~manifest["status"].isin(["success", "skipped_success_exists"])]
    if not failures.empty:
        raise RuntimeError(f"{len(failures)} EnergyPlus run(s) failed. See window_perturbation_eplus_run_manifest.csv")
    return manifest


def extract_perturbed_results(run_manifest: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for _, run in run_manifest.sort_values("layout_id").iterrows():
        if run["status"] not in {"success", "skipped_success_exists"}:
            continue
        sql_path = Path(run["run_dir"]) / "eplusout.sql"
        building_metrics, _ = extract_mod.extract_one(sql_path)
        rows.append(
            {
                "layout_id": run["layout_id"],
                "layout_name": run["layout_name"],
                "sample_type": run["sample_type"],
                "window_perturbation_role": run["window_perturbation_role"],
                "N_tree": int(run["N_tree"]),
                "run_dir": run["run_dir"],
                **building_metrics,
            }
        )
    result = pd.DataFrame(rows)
    baseline = result[result["layout_id"] == "L0000"]
    if baseline.empty:
        raise ValueError("Perturbed no-tree baseline L0000 was not simulated.")
    baseline = baseline.iloc[0]
    for metric in BUILDING_METRICS:
        base = float(baseline[metric])
        result[f"{metric}_delta"] = result[metric].astype(float) - base
        result[f"{metric}_pct_change"] = np.where(base != 0.0, result[f"{metric}_delta"] / base * 100.0, 0.0)
    result.to_csv(TABLE_DIR / "window_perturbation_eplus_results.csv", index=False, encoding="utf-8-sig")
    return result


def pareto_mask(values: np.ndarray) -> np.ndarray:
    mask = np.ones(values.shape[0], dtype=bool)
    for i in range(values.shape[0]):
        dominated = np.all(values <= values[i], axis=1) & np.any(values < values[i], axis=1)
        dominated[i] = False
        if dominated.any():
            mask[i] = False
    return mask


def normalized_distance_to_ideal(df: pd.DataFrame, columns: list[str]) -> pd.Series:
    values = df[columns].astype(float)
    mins = values.min(axis=0)
    ranges = values.max(axis=0) - mins
    ranges = ranges.replace(0.0, 1.0)
    normalized = (values - mins) / ranges
    return (normalized.pow(2).sum(axis=1) ** 0.5)


def select_optimization_representatives(pool_pred: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    objective_cols = [f"zero_pred_{target}" for target in OBJECTIVE_TARGETS]
    fixed_parts = []
    for n_tree, group in pool_pred.groupby("N_tree"):
        group = group.copy()
        group["is_fixed_n_pareto"] = pareto_mask(group[objective_cols].to_numpy(dtype=float))
        fixed_parts.append(group[group["is_fixed_n_pareto"]])
    fixed_pareto = pd.concat(fixed_parts, ignore_index=True)

    cross = pool_pred.copy()
    cross["is_cross_n_cost_pareto"] = pareto_mask(cross[objective_cols + ["N_tree"]].to_numpy(dtype=float))
    cross_pareto = cross[cross["is_cross_n_cost_pareto"]].copy()

    rows = []

    def add(role: str, df: pd.DataFrame, idx) -> None:
        row = df.loc[idx].copy()
        row["window_perturbation_role"] = role
        rows.append(row)

    add("Total optimum", fixed_pareto, fixed_pareto["zero_pred_annual_total_hvac_kwh_pct_change"].idxmin())
    add("Peak optimum", fixed_pareto, fixed_pareto["zero_pred_peak_cooling_kw_pct_change"].idxmin())
    add("Heating-preserving", fixed_pareto, fixed_pareto["zero_pred_annual_heating_kwh_pct_change"].idxmin())
    add("Cost-balanced", cross_pareto, normalized_distance_to_ideal(cross_pareto, objective_cols + ["N_tree"]).idxmin())

    low_tree = pool_pred[pool_pred["N_tree"].astype(int) == 4].copy()
    add("Low-tree efficient", low_tree, low_tree["zero_pred_annual_total_hvac_kwh_pct_change"].idxmin())
    low_tree["peak_per_tree"] = low_tree["zero_pred_peak_cooling_kw_pct_change"] / low_tree["N_tree"].astype(float)
    add("Peak/tree efficient", low_tree, low_tree["peak_per_tree"].idxmin())

    reps = pd.DataFrame(rows).drop_duplicates(subset=["layout_id", "window_perturbation_role"]).reset_index(drop=True)
    fixed_pareto.to_csv(TABLE_DIR / "window_perturbation_fixed_n_pareto.csv", index=False, encoding="utf-8-sig")
    cross_pareto.to_csv(TABLE_DIR / "window_perturbation_cross_n_cost_pareto.csv", index=False, encoding="utf-8-sig")
    reps.to_csv(TABLE_DIR / "window_perturbation_optimization_representatives.csv", index=False, encoding="utf-8-sig")
    return fixed_pareto, cross_pareto, reps


def compare_predictions_to_eplus(eplus_results: pd.DataFrame, predictions: pd.DataFrame) -> pd.DataFrame:
    pred_cols = ["layout_id"] + [f"zero_pred_{target}" for target in TARGETS]
    joined = eplus_results.merge(predictions[pred_cols], on="layout_id", how="left")
    rows = []
    for _, row in joined[joined["layout_id"] != "L0000"].iterrows():
        for target in TARGETS:
            rows.append(
                {
                    "layout_id": row["layout_id"],
                    "layout_name": row["layout_name"],
                    "window_perturbation_role": row["window_perturbation_role"],
                    "N_tree": int(row["N_tree"]),
                    "target": target,
                    "target_label": TARGET_LABELS[target],
                    "energyplus_true": float(row[target]),
                    "zero_pred": float(row[f"zero_pred_{target}"]),
                    "zero_error": float(row[f"zero_pred_{target}"] - row[target]),
                }
            )
    comparison = pd.DataFrame(rows)
    comparison.to_csv(TABLE_DIR / "window_perturbation_prediction_vs_eplus.csv", index=False, encoding="utf-8-sig")
    return comparison


def time_weight_shift_summary(original_overlap: pd.DataFrame, perturbed_overlap: pd.DataFrame) -> pd.DataFrame:
    time_groups = [
        ("cooling_daytime", "Cooling day"),
        ("summer_afternoon", "Summer aft."),
        ("peak_cooling_hours", "Peak hours"),
        ("heating_daytime", "Heating day"),
        ("winter_sunny_hours", "Winter sun"),
        ("occupied_hours", "Occupied"),
    ]
    base_cols = ["layout_id", "overlap_raytrace_total_weight"] + [
        f"overlap_raytrace_weight_time_{group}" for group, _ in time_groups
    ]
    pert_cols = ["layout_id"] + [f"overlap_raytrace_weight_time_{group}" for group, _ in time_groups]
    merged = original_overlap[base_cols].merge(
        perturbed_overlap[pert_cols],
        on="layout_id",
        how="inner",
        suffixes=("_base", "_perturbed"),
    )
    base_total = merged["overlap_raytrace_total_weight"].astype(float)
    valid = base_total > 1.0e-9
    rows = []
    for group, label in time_groups:
        base = merged[f"overlap_raytrace_weight_time_{group}_base"].astype(float)
        perturbed = merged[f"overlap_raytrace_weight_time_{group}_perturbed"].astype(float)
        shift = ((perturbed[valid] - base[valid]) / base_total[valid] * 100.0).replace([np.inf, -np.inf], np.nan).dropna()
        for value in shift:
            rows.append({"time_group": label, "weight_shift_pct_of_base_total": float(value)})
    out = pd.DataFrame(rows)
    summary = (
        out.groupby("time_group")["weight_shift_pct_of_base_total"]
        .agg(["count", "median", "mean", "std"])
        .reset_index()
    )
    summary.to_csv(TABLE_DIR / "window_perturbation_hypergraph_weight_shift_summary.csv", index=False, encoding="utf-8-sig")
    return out


def draw_window_perturbation_figure(
    mapping: pd.DataFrame,
    original_overlap: pd.DataFrame,
    perturbed_overlap: pd.DataFrame,
    comparison: pd.DataFrame,
    pool_pred: pd.DataFrame,
) -> None:
    plt.rcParams.update(
        {
            "figure.dpi": 300,
            "savefig.dpi": 300,
            "font.family": "DejaVu Sans",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.linewidth": 0.8,
            "axes.grid": True,
            "grid.color": "#e8e8e8",
            "grid.linewidth": 0.55,
            "axes.titlesize": 12,
            "axes.labelsize": 10.5,
            "xtick.labelsize": 9.5,
            "ytick.labelsize": 9.5,
            "legend.fontsize": 9,
        }
    )
    fig, axes = plt.subplots(2, 2, figsize=(9.2, 7.2), constrained_layout=True)
    ax_a, ax_b, ax_c, ax_d = axes.ravel()

    facade_order = ["South", "East", "West", "North"]
    shift_data = [mapping[mapping["facade"] == f]["u_shift_m"].to_numpy(dtype=float) for f in facade_order]
    ax_a.boxplot(shift_data, tick_labels=facade_order, patch_artist=True, boxprops={"facecolor": "#DDE6EF", "edgecolor": "#555555"})
    ax_a.axhline(0, color="#666666", linewidth=0.8)
    ax_a.set_ylabel("Window centre shift (m)")
    ax_a.set_title("Window-position perturbation")

    shift = time_weight_shift_summary(original_overlap, perturbed_overlap)
    time_order = ["Cooling day", "Summer aft.", "Peak hours", "Heating day", "Winter sun", "Occupied"]
    shift_data = [
        shift.loc[shift["time_group"] == label, "weight_shift_pct_of_base_total"].to_numpy(dtype=float)
        for label in time_order
    ]
    ax_b.boxplot(
        shift_data,
        tick_labels=time_order,
        patch_artist=True,
        showfliers=False,
        boxprops={"facecolor": "#E7E1C1", "edgecolor": "#555555"},
        medianprops={"color": "#B9828A", "linewidth": 1.1},
        whiskerprops={"color": "#555555"},
        capprops={"color": "#555555"},
    )
    ax_b.axhline(0, color="#666666", linewidth=0.8)
    ax_b.set_ylabel("HG-weight shift (% of base total)")
    ax_b.set_title("Dynamic hypergraph changes")
    ax_b.tick_params(axis="x", rotation=25)

    total_comp = comparison[
        (comparison["target"] == "annual_total_hvac_kwh_pct_change")
        & (comparison["window_perturbation_role"].isin(["Total optimum", "Peak optimum", "Cost-balanced", "Heating-preserving", "Low-tree efficient", "Peak/tree efficient"]))
    ].copy()
    if not total_comp.empty:
        ax_c.scatter(total_comp["energyplus_true"], total_comp["zero_pred"], s=48, color="#6A8BB8")
        lo = min(total_comp[["energyplus_true", "zero_pred"]].min()) - 0.2
        hi = max(total_comp[["energyplus_true", "zero_pred"]].max()) + 0.2
        ax_c.plot([lo, hi], [lo, hi], color="#111111", linestyle="--", linewidth=0.9)
        ax_c.set_xlim(lo, hi)
        ax_c.set_ylim(lo, hi)
        y_true = total_comp["energyplus_true"].to_numpy(dtype=float)
        y_pred = total_comp["zero_pred"].to_numpy(dtype=float)
        mae = mean_absolute_error(y_true, y_pred)
        ss_res = float(np.sum((y_true - y_pred) ** 2))
        ss_tot = float(np.sum((y_true - y_true.mean()) ** 2))
        r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else np.nan
        ax_c.text(
            0.05,
            0.95,
            f"MAE={mae:.2f} pp\n$R^2$={r2:.2f}",
            transform=ax_c.transAxes,
            ha="left",
            va="top",
            fontsize=9,
        )
    ax_c.set_xlabel("EnergyPlus true total-HVAC change (%)")
    ax_c.set_ylabel("Predicted total-HVAC change (%)")
    ax_c.set_title("Optimization verification")

    colors = {4: "#6A8BB8", 8: "#70A88F", 12: "#D8C67A", 16: "#B9828A"}
    for n_tree, group in pool_pred.groupby("N_tree"):
        ax_d.scatter(
            group["zero_pred_annual_total_hvac_kwh_pct_change"],
            group["zero_pred_peak_cooling_kw_pct_change"],
            s=8,
            alpha=0.18,
            color=colors.get(int(n_tree), "#999999"),
            label=f"{int(n_tree)} trees",
            linewidths=0,
        )
    ax_d.set_xlabel("Predicted total-HVAC change (%)")
    ax_d.set_ylabel("Predicted peak-cooling change (%)")
    ax_d.set_title("Candidate pool")
    ax_d.legend(frameon=False, ncol=2, loc="upper right")

    for label, ax in zip("abcd", [ax_a, ax_b, ax_c, ax_d]):
        ax.text(-0.13, 1.05, label, transform=ax.transAxes, fontsize=13, fontweight="bold", ha="left", va="bottom")

    for ext in ["png", "pdf", "svg", "tiff"]:
        fig.savefig(FIG_DIR / f"window_perturbation_transfer.{ext}", bbox_inches="tight")
    plt.close(fig)


def write_report(
    mapping: pd.DataFrame,
    wwr: pd.DataFrame,
    perturbed_overlap: pd.DataFrame,
    comparison: pd.DataFrame,
    reps: pd.DataFrame,
    fixed_pareto: pd.DataFrame,
    cross_pareto: pd.DataFrame,
) -> None:
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    wwr_delta = (
        wwr.pivot(index="facade", columns="scenario", values="wwr")
        .assign(abs_delta=lambda d: (d["perturbed"] - d["base"]).abs())
        ["abs_delta"]
        .max()
    )
    opt_comp = comparison[comparison["window_perturbation_role"].isin(reps["window_perturbation_role"])]
    metric_rows = []
    for target, sub in opt_comp.groupby("target"):
        metric_rows.append(
            {
                "target": target,
                "zero_mae": mean_absolute_error(sub["energyplus_true"], sub["zero_pred"]),
                "zero_rmse": mean_squared_error(sub["energyplus_true"], sub["zero_pred"]) ** 0.5,
            }
        )
    verification_summary = pd.DataFrame(metric_rows)
    verification_summary.to_csv(TABLE_DIR / "window_perturbation_optimization_verification_summary.csv", index=False, encoding="utf-8-sig")
    nonzero_overlap = perturbed_overlap[perturbed_overlap["overlap_raytrace_total_weight"].astype(float) > 0.0]

    lines = [
        "# Window-position perturbation transfer scenario",
        "",
        "## Scenario definition",
        "",
        "- Total WWR, envelope, weather, schedules, zoning, HVAC assumptions, and candidate tree positions are unchanged.",
        "- Only horizontal facade window-strip positions are perturbed.",
        f"- Maximum WWR deviation after perturbation: {wwr_delta:.8f}.",
        f"- Mean absolute window-centre shift: {mapping['u_shift_m'].abs().mean():.3f} m.",
        f"- Maximum absolute window-centre shift: {mapping['u_shift_m'].abs().max():.3f} m.",
        "",
        "## Dynamic hypergraph transfer",
        "",
        "- The source-trained model is applied directly to the perturbed-window scenario without retraining or target-scenario calibration.",
        "- Dynamic tree-window-zone-season hypergraph features are rebuilt after perturbing the window positions.",
        f"- Non-zero ray-traced hypergraph layouts: {len(nonzero_overlap)}.",
        f"- Mean perturbed total hypergraph weight: {nonzero_overlap['overlap_raytrace_total_weight'].astype(float).mean():.3f}.",
    ]
    lines.extend(
        [
            "",
            "## Optimization verification",
            "",
            f"- Fixed-N Pareto candidates: {len(fixed_pareto)}.",
            f"- Cross-N cost-aware Pareto candidates: {len(cross_pareto)}.",
            f"- Representative layouts verified in EnergyPlus: {reps['layout_id'].nunique()}.",
        ]
    )
    for _, row in verification_summary.iterrows():
        lines.append(
            f"- {TARGET_LABELS[row['target']]}: MAE={row['zero_mae']:.3f}, "
            f"RMSE={row['zero_rmse']:.3f}."
        )
    (REPORT_DIR / "window_perturbation_transfer_summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--energyplus-exe", type=Path, default=DEFAULT_ENERGYPLUS_EXE)
    parser.add_argument("--epw", type=Path, default=DEFAULT_EPW)
    parser.add_argument("--run-root", type=Path, default=DEFAULT_RUN_ROOT)
    parser.add_argument("--max-workers", type=int, default=4)
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--skip-energyplus", action="store_true")
    args = parser.parse_args()

    TABLE_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    start = time.time()
    print("Building perturbed-window base IDF...", flush=True)
    mapping, wwr = build_window_position_perturbation()
    print(f"Wrote perturbed IDF: {PERTURBED_IDF}", flush=True)

    layouts = pd.read_csv(LAYOUTS_CSV)
    candidates = tree_idf_mod.load_candidates()
    all_position_ids = [candidate.position_id for candidate in candidates]
    layouts["selected_positions"] = layouts.apply(lambda row: selected_position_string(row, all_position_ids), axis=1)

    print("Rebuilding ray-traced dynamic hypergraph for existing layouts...", flush=True)
    layout_overlap, _ = build_overlap_features_for_layouts(layouts, "sample")

    train_df, numeric_features, categorical_features = original_training_data()
    models = train_zero_shot_models(train_df, numeric_features, categorical_features)
    pred_frame = prepare_prediction_frame(layouts, layout_overlap, numeric_features, categorical_features)
    sample_zero = predict_with_models(pred_frame, models, numeric_features, categorical_features, "zero_pred")
    sample_zero.to_csv(TABLE_DIR / "window_perturbation_zero_shot_sample_predictions.csv", index=False, encoding="utf-8-sig")

    baseline = layouts[layouts["layout_id"] == "L0000"].copy()
    baseline["window_perturbation_role"] = "perturbed_no_tree_baseline"

    if args.skip_energyplus:
        print("Skipping EnergyPlus runs by request. Zero-shot outputs are available.", flush=True)
        return

    print("Running perturbed-window no-tree baseline...", flush=True)
    first_run_layouts = baseline.copy()
    first_manifest = generate_scenario_idfs(first_run_layouts, "window_perturbation_baseline_idf_manifest.csv")
    first_run_manifest = run_energyplus_manifest(first_manifest, args.energyplus_exe, args.epw, args.run_root, args.max_workers, args.force)

    print("Generating perturbed-window optimization candidate pool...", flush=True)
    pool, stratum_summary = opt_mod.generate_candidate_pool()
    pool["selected_positions"] = pool.apply(lambda row: selected_position_string(row, all_position_ids), axis=1)
    stratum_summary.to_csv(TABLE_DIR / "window_perturbation_candidate_pool_strata.csv", index=False, encoding="utf-8-sig")

    print("Rebuilding ray-traced dynamic hypergraph for candidate pool...", flush=True)
    pool_overlap, _ = build_overlap_features_for_layouts(pool, "candidate_pool")
    pool_pred_frame = prepare_prediction_frame(pool, pool_overlap, numeric_features, categorical_features)
    pool_pred = predict_with_models(pool_pred_frame, models, numeric_features, categorical_features, "zero_pred")
    pool_pred.to_csv(TABLE_DIR / "window_perturbation_candidate_pool_predictions.csv", index=False, encoding="utf-8-sig")

    fixed_pareto, cross_pareto, reps = select_optimization_representatives(pool_pred)
    print(f"Selected {len(reps)} representative role(s), {reps['layout_id'].nunique()} unique layout(s).", flush=True)

    print("Running EnergyPlus verification for perturbed-window optimization representatives...", flush=True)
    rep_manifest = generate_scenario_idfs(reps, "window_perturbation_optimization_idf_manifest.csv")
    rep_run_manifest = run_energyplus_manifest(rep_manifest, args.energyplus_exe, args.epw, args.run_root, args.max_workers, args.force)
    all_run_manifest = pd.concat([first_run_manifest, rep_run_manifest], ignore_index=True).drop_duplicates(subset=["layout_id"], keep="last")
    all_run_manifest.to_csv(TABLE_DIR / "window_perturbation_eplus_run_manifest_all.csv", index=False, encoding="utf-8-sig")
    all_results = extract_perturbed_results(all_run_manifest)

    all_predictions = pd.concat(
        [
            sample_zero,
            pool_pred,
        ],
        ignore_index=True,
        sort=False,
    ).drop_duplicates(subset=["layout_id"], keep="last")
    comparison = compare_predictions_to_eplus(all_results, all_predictions)
    original_overlap = pd.read_csv(ORIGINAL_OVERLAP_CSV)
    draw_window_perturbation_figure(mapping, original_overlap, layout_overlap, comparison, pool_pred)
    write_report(mapping, wwr, layout_overlap, comparison, reps, fixed_pareto, cross_pareto)

    print(f"Completed window-perturbation scenario in {(time.time() - start) / 60.0:.1f} min.", flush=True)
    print(f"Report: {REPORT_DIR / 'window_perturbation_transfer_summary.md'}", flush=True)
    print(f"Figure: {FIG_DIR / 'window_perturbation_transfer.png'}", flush=True)


if __name__ == "__main__":
    main()
