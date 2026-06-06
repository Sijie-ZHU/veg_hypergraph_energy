"""WWR transfer sensitivity test for the proposed dynamic-hypergraph surrogate.

Source scenario:
- WWR = 40%, already used to train the proposed M8 surrogate.

Target scenarios:
- WWR = 25%
- WWR = 60%

For each target scenario, the script keeps envelope constructions, weather,
schedules, zoning, HVAC assumptions, and candidate tree positions unchanged.
Only the modular facade window area is rebuilt to the target WWR. The
overlap-aware ray-traced tree-window-zone-season dynamic hypergraph is then
rebuilt for the target window geometry.

Outputs:
- data/wwr_sensitivity/wwr25|wwr60/prototype/*.idf
- data/wwr_sensitivity/wwr25|wwr60/raytrace_hypergraph/*.csv
- outputs/tables/wwr_sensitivity_*.csv
- outputs/figures/wwr_sensitivity_transfer.png/pdf/svg/tiff
- outputs/reports/wwr_sensitivity_transfer_summary.md
"""

from __future__ import annotations

import argparse
import importlib.util
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
DATA_DIR = PROJECT_ROOT / "data"
TABLE_DIR = PROJECT_ROOT / "outputs" / "tables"
REPORT_DIR = PROJECT_ROOT / "outputs" / "reports"
FIG_DIR = PROJECT_ROOT / "outputs" / "figures"

BASE_IDF = DATA_DIR / "prototype" / "medium_office_base.idf"
LAYOUTS_CSV = DATA_DIR / "processed" / "layout_samples.csv"
ORIGINAL_OVERLAP_CSV = DATA_DIR / "raytrace_hypergraph" / "layout_overlap_tree_raytrace_summary.csv"
SENSITIVITY_DIR = DATA_DIR / "wwr_sensitivity"

DEFAULT_ENERGYPLUS_EXE = Path(r"E:\EnergyPlusV22-1-0\energyplus.exe")
DEFAULT_EPW = Path(r"E:\能耗优化\TMYx\CHN_JS_Nanjing.582380_TMYx.2009-2023.epw")
DEFAULT_RUN_ROOT = Path(r"E:\eplus_runs")

TARGET_WWRS = [0.25, 0.60]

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


loc = load_module(SRC_DIR / "03_localize_medium_office_idf.py", "idf_localize_for_wwr_sensitivity")
tree_idf_mod = load_module(SRC_DIR / "05_generate_tree_shading_idfs.py", "tree_idf_for_wwr_sensitivity")
run_mod = load_module(SRC_DIR / "08_run_energyplus_batch.py", "run_eplus_for_wwr_sensitivity")
extract_mod = load_module(SRC_DIR / "09_extract_energyplus_results.py", "extract_eplus_for_wwr_sensitivity")
sur = load_module(SRC_DIR / "25_train_surrogate_baselines.py", "surrogate_for_wwr_sensitivity")
opt_mod = load_module(SRC_DIR / "32_generate_surrogate_optimization_candidates.py", "opt_pool_for_wwr_sensitivity")
overlap_mod = load_module(SRC_DIR / "42_build_overlap_raytrace_features.py", "overlap_for_wwr_sensitivity")


def scenario_label(wwr: float) -> str:
    return f"WWR{int(round(wwr * 100)):02d}"


def scenario_slug(wwr: float) -> str:
    return f"wwr{int(round(wwr * 100)):02d}"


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


def safe_name(text: str) -> str:
    return run_mod.safe_name(str(text))


def selected_position_string(row: pd.Series, position_ids: list[str]) -> str:
    return ";".join(pid for pid in position_ids if int(row.get(f"z_{pid}", 0)) == 1)


def target_paths(wwr: float) -> dict[str, Path]:
    slug = scenario_slug(wwr)
    root = SENSITIVITY_DIR / slug
    return {
        "root": root,
        "prototype": root / "prototype",
        "raytrace": root / "raytrace_hypergraph",
        "idfs": root / "simulation_idfs",
        "idf": root / "prototype" / f"medium_office_{slug}.idf",
    }


def build_target_wwr_idf(wwr: float) -> tuple[Path, pd.DataFrame]:
    paths = target_paths(wwr)
    paths["prototype"].mkdir(parents=True, exist_ok=True)

    objects = loc.parse_idf(BASE_IDF)
    building_surfaces = {
        obj.name: obj
        for obj in objects
        if loc.object_type(obj) == "buildingsurface:detailed"
        and len(obj.fields) > 5
        and obj.fields[1].strip().lower() == "wall"
        and obj.fields[5].strip().lower() == "outdoors"
    }

    original_target = loc.TARGET_WWR
    loc.TARGET_WWR = wwr
    try:
        window_objects, _, _ = loc.make_modular_window_objects(building_surfaces)
    finally:
        loc.TARGET_WWR = original_target

    objects = [obj for obj in objects if loc.object_type(obj) != "fenestrationsurface:detailed"]
    objects.extend(window_objects)
    loc.write_idf(objects, paths["idf"])

    wwr_rows = []
    for scenario, idf_path in [("source_WWR40", BASE_IDF), (scenario_label(wwr), paths["idf"])]:
        objs = loc.parse_idf(idf_path)
        walls = [
            obj
            for obj in objs
            if loc.object_type(obj) == "buildingsurface:detailed"
            and len(obj.fields) > 5
            and obj.fields[1].strip().lower() == "wall"
            and obj.fields[5].strip().lower() == "outdoors"
        ]
        windows = [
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
                for w in windows
                if surface_orientation_from_name(w.name) == facade
            )
            wwr_rows.append(
                {
                    "scenario": scenario,
                    "target_wwr": 0.40 if scenario == "source_WWR40" else wwr,
                    "facade": facade,
                    "wall_area_m2": wall_area,
                    "window_area_m2": window_area,
                    "wwr": window_area / wall_area if wall_area else 0.0,
                    "window_count": sum(1 for win in windows if surface_orientation_from_name(win.name) == facade),
                }
            )
    wwr_check = pd.DataFrame(wwr_rows)
    wwr_check.to_csv(TABLE_DIR / f"wwr_sensitivity_{scenario_slug(wwr)}_wwr_check.csv", index=False, encoding="utf-8-sig")
    return paths["idf"], wwr_check


def build_overlap_features_for_layouts(layouts: pd.DataFrame, idf_path: Path, wwr: float, prefix: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    overlap_mod.ray.IDF_PATH = idf_path
    summary, diagnostics, zone_time = overlap_mod.build_overlap_features(layouts, return_zone_time=True)
    paths = target_paths(wwr)
    paths["raytrace"].mkdir(parents=True, exist_ok=True)
    summary.to_csv(paths["raytrace"] / f"{prefix}_layout_overlap_tree_raytrace_summary.csv", index=False, encoding="utf-8-sig")
    zone_time.to_csv(paths["raytrace"] / f"{prefix}_layout_overlap_tree_raytrace_zone_time_summary.csv", index=False, encoding="utf-8-sig")
    if diagnostics is not None and not diagnostics.empty:
        diagnostics.to_csv(paths["raytrace"] / f"{prefix}_overlap_tree_raytrace_diagnostics_by_n.csv", index=False, encoding="utf-8-sig")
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


def select_calibration_layouts(layouts: pd.DataFrame) -> pd.DataFrame:
    combos = [
        (4, "west_dominant", "near"),
        (4, "east_dominant", "near"),
        (4, "balanced", "mixed"),
        (8, "west_dominant", "near"),
        (8, "east_west", "near"),
        (8, "south_limited", "far"),
        (12, "south_west", "near"),
        (12, "east_dominant", "far"),
        (12, "balanced", "mixed"),
        (16, "west_dominant", "near"),
        (16, "east_west", "mixed"),
        (16, "south_limited", "far"),
    ]
    rows = []
    randoms = layouts[layouts["sample_type"] == "random_stratified"].copy()
    for n_tree, orientation, distance in combos:
        match = randoms[
            (randoms["N_tree"].astype(int) == n_tree)
            & (randoms["orientation_pattern"] == orientation)
            & (randoms["distance_pattern"] == distance)
        ].sort_values("layout_id")
        if match.empty:
            match = randoms[randoms["N_tree"].astype(int) == n_tree].sort_values("layout_id")
        row = match.iloc[0].copy()
        row["sensitivity_role"] = "few_shot_calibration"
        rows.append(row)
    return pd.DataFrame(rows).drop_duplicates(subset=["layout_id"]).reset_index(drop=True)


def generate_scenario_idfs(layouts_to_run: pd.DataFrame, wwr: float, base_idf: Path, manifest_name: str) -> pd.DataFrame:
    candidates = tree_idf_mod.load_candidates()
    candidates_by_id = {candidate.position_id: candidate for candidate in candidates}
    base_text = base_idf.read_text(encoding="utf-8", errors="ignore")
    paths = target_paths(wwr)
    paths["idfs"].mkdir(parents=True, exist_ok=True)
    rows = []
    for _, row in layouts_to_run.iterrows():
        layout = row.to_dict()
        selected_ids = [candidate.position_id for candidate in candidates if int(layout.get(f"z_{candidate.position_id}", 0)) == 1]
        selected = [candidates_by_id[pid] for pid in selected_ids]
        idf_text = tree_idf_mod.append_tree_shading(base_text, layout, selected)
        idf_path = paths["idfs"] / f"{layout['layout_id']}_{safe_name(layout['layout_name'])}.idf"
        idf_path.write_text(idf_text, encoding="utf-8")
        rows.append(
            {
                "scenario": scenario_label(wwr),
                "target_wwr": wwr,
                "layout_id": layout["layout_id"],
                "layout_name": layout["layout_name"],
                "sample_type": layout.get("sample_type", "wwr_sensitivity"),
                "sensitivity_role": layout.get("sensitivity_role", ""),
                "N_tree": int(layout["N_tree"]),
                "selected_positions": ";".join(selected_ids),
                "idf_path": str(idf_path),
                "tree_count": len(selected_ids),
                "shading_surface_count": len(selected_ids) * tree_idf_mod.canopy_face_count(),
            }
        )
    manifest = pd.DataFrame(rows)
    manifest.to_csv(TABLE_DIR / manifest_name, index=False, encoding="utf-8-sig")
    return manifest


def run_energyplus_manifest(
    idf_manifest: pd.DataFrame,
    wwr: float,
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
    scope = f"wwr_sensitivity_{scenario_slug(wwr)}"
    runs = []
    for _, row in idf_manifest.iterrows():
        run_dir = run_root / scope / f"{row['layout_id']}_{safe_name(row['layout_name'])}"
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

    print(f"Running {len(runs)} EnergyPlus case(s) for {scenario_label(wwr)}.", flush=True)
    results = []
    role_by_id = idf_manifest.set_index("layout_id")["sensitivity_role"].to_dict()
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
            result["scenario"] = scenario_label(wwr)
            result["target_wwr"] = wwr
            result["sensitivity_role"] = role_by_id.get(result["layout_id"], "")
            results.append(result)
            print(f"[{len(results):02d}/{len(runs):02d}] {scenario_label(wwr)} {result['layout_id']} {result['status']} ({result.get('runtime_sec','')} s)", flush=True)

    manifest = pd.DataFrame(sorted(results, key=lambda r: str(r["layout_id"])))
    failures = manifest[~manifest["status"].isin(["success", "skipped_success_exists"])]
    if not failures.empty:
        raise RuntimeError(f"{len(failures)} EnergyPlus run(s) failed for {scenario_label(wwr)}")
    return manifest


def extract_results(run_manifest: pd.DataFrame, wwr: float) -> pd.DataFrame:
    rows = []
    for _, run in run_manifest.sort_values("layout_id").iterrows():
        if run["status"] not in {"success", "skipped_success_exists"}:
            continue
        sql_path = Path(run["run_dir"]) / "eplusout.sql"
        building_metrics, _ = extract_mod.extract_one(sql_path)
        rows.append(
            {
                "scenario": scenario_label(wwr),
                "target_wwr": wwr,
                "layout_id": run["layout_id"],
                "layout_name": run["layout_name"],
                "sample_type": run["sample_type"],
                "sensitivity_role": run["sensitivity_role"],
                "N_tree": int(run["N_tree"]),
                "run_dir": run["run_dir"],
                **building_metrics,
            }
        )
    result = pd.DataFrame(rows)
    baseline = result[result["layout_id"] == "L0000"]
    if baseline.empty:
        raise ValueError(f"No no-tree baseline L0000 for {scenario_label(wwr)}")
    baseline = baseline.iloc[0]
    for metric in BUILDING_METRICS:
        base = float(baseline[metric])
        result[f"{metric}_delta"] = result[metric].astype(float) - base
        result[f"{metric}_pct_change"] = np.where(base != 0.0, result[f"{metric}_delta"] / base * 100.0, 0.0)
    return result


def fit_affine_calibration(calibration_joined: pd.DataFrame, wwr: float) -> tuple[dict[str, LinearRegression], pd.DataFrame]:
    models = {}
    rows = []
    for target in TARGETS:
        zero_col = f"zero_pred_{target}"
        x = calibration_joined[[zero_col]].to_numpy(dtype=float)
        y = calibration_joined[target].to_numpy(dtype=float)
        model = LinearRegression()
        model.fit(x, y)
        models[target] = model
        loo_pred = []
        for idx in range(len(calibration_joined)):
            mask = np.ones(len(calibration_joined), dtype=bool)
            mask[idx] = False
            loo = LinearRegression()
            loo.fit(x[mask], y[mask])
            loo_pred.append(float(loo.predict(x[[idx]])[0]))
        zero = calibration_joined[zero_col].to_numpy(dtype=float)
        rows.append(
            {
                "scenario": scenario_label(wwr),
                "target_wwr": wwr,
                "target": target,
                "target_label": TARGET_LABELS[target],
                "n_calibration": len(calibration_joined),
                "zero_mae": float(mean_absolute_error(y, zero)),
                "zero_rmse": float(mean_squared_error(y, zero) ** 0.5),
                "fewshot_loo_mae": float(mean_absolute_error(y, loo_pred)),
                "fewshot_loo_rmse": float(mean_squared_error(y, loo_pred) ** 0.5),
                "affine_intercept": float(model.intercept_),
                "affine_slope": float(model.coef_[0]),
            }
        )
    return models, pd.DataFrame(rows)


def apply_calibration(df: pd.DataFrame, models: dict[str, LinearRegression]) -> pd.DataFrame:
    out = df.copy()
    for target, model in models.items():
        out[f"fewshot_pred_{target}"] = model.predict(out[[f"zero_pred_{target}"]].to_numpy(dtype=float))
    return out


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


def select_optimization_representatives(pool_pred: pd.DataFrame, wwr: float) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    objective_cols = [f"fewshot_pred_{target}" for target in OBJECTIVE_TARGETS]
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
        row["sensitivity_role"] = role
        rows.append(row)

    add("Total optimum", fixed_pareto, fixed_pareto["fewshot_pred_annual_total_hvac_kwh_pct_change"].idxmin())
    add("Peak optimum", fixed_pareto, fixed_pareto["fewshot_pred_peak_cooling_kw_pct_change"].idxmin())
    add("Heating-preserving", fixed_pareto, fixed_pareto["fewshot_pred_annual_heating_kwh_pct_change"].idxmin())
    add("Cost-balanced", cross_pareto, normalized_distance_to_ideal(cross_pareto, objective_cols + ["N_tree"]).idxmin())
    low_tree = pool_pred[pool_pred["N_tree"].astype(int) == 4].copy()
    add("Low-tree efficient", low_tree, low_tree["fewshot_pred_annual_total_hvac_kwh_pct_change"].idxmin())
    low_tree["peak_per_tree"] = low_tree["fewshot_pred_peak_cooling_kw_pct_change"] / low_tree["N_tree"].astype(float)
    add("Peak/tree efficient", low_tree, low_tree["peak_per_tree"].idxmin())

    reps = pd.DataFrame(rows).drop_duplicates(subset=["layout_id", "sensitivity_role"]).reset_index(drop=True)
    for df in [fixed_pareto, cross_pareto, reps]:
        df["scenario"] = scenario_label(wwr)
        df["target_wwr"] = wwr
    return fixed_pareto, cross_pareto, reps


def compare_predictions_to_eplus(results: pd.DataFrame, predictions: pd.DataFrame) -> pd.DataFrame:
    pred_cols = ["scenario", "layout_id"] + [f"zero_pred_{target}" for target in TARGETS] + [f"fewshot_pred_{target}" for target in TARGETS]
    joined = results.merge(predictions[pred_cols], on=["scenario", "layout_id"], how="left")
    rows = []
    for _, row in joined[joined["layout_id"] != "L0000"].iterrows():
        for target in TARGETS:
            rows.append(
                {
                    "scenario": row["scenario"],
                    "target_wwr": row["target_wwr"],
                    "layout_id": row["layout_id"],
                    "layout_name": row["layout_name"],
                    "sensitivity_role": row["sensitivity_role"],
                    "N_tree": int(row["N_tree"]),
                    "target": target,
                    "target_label": TARGET_LABELS[target],
                    "energyplus_true": float(row[target]),
                    "zero_pred": float(row[f"zero_pred_{target}"]),
                    "fewshot_pred": float(row[f"fewshot_pred_{target}"]),
                    "zero_error": float(row[f"zero_pred_{target}"] - row[target]),
                    "fewshot_error": float(row[f"fewshot_pred_{target}"] - row[target]),
                }
            )
    return pd.DataFrame(rows)


def baseline_response_to_source(optimization_results: pd.DataFrame) -> pd.DataFrame:
    source_results = pd.read_csv(TABLE_DIR / "eplus_results_all_samples.csv")
    source_base = source_results[source_results["layout_id"] == "L0000"].iloc[0]
    target_base = optimization_results[
        (optimization_results["layout_id"] == "L0000")
        & (optimization_results["scenario"].isin(["WWR25", "WWR60"]))
    ].copy()
    metrics = [
        ("annual_cooling_kwh", "Cooling"),
        ("annual_heating_kwh", "Heating"),
        ("annual_total_hvac_kwh", "Total HVAC"),
        ("peak_cooling_kw", "Peak cooling"),
    ]
    rows = []
    for _, row in target_base.iterrows():
        for metric, label in metrics:
            source_value = float(source_base[metric])
            target_value = float(row[metric])
            rows.append(
                {
                    "scenario": row["scenario"],
                    "metric": metric,
                    "metric_label": label,
                    "source_wwr40_value": source_value,
                    "target_value": target_value,
                    "pct_change_from_source_wwr40": (target_value - source_value) / source_value * 100.0,
                }
            )
    out = pd.DataFrame(rows)
    out.to_csv(TABLE_DIR / "wwr_sensitivity_no_tree_baseline_response.csv", index=False, encoding="utf-8-sig")
    return out


def draw_figure(wwr_check: pd.DataFrame, calibration: pd.DataFrame, comparison: pd.DataFrame, optimization_results: pd.DataFrame) -> None:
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
    fig, axes = plt.subplots(2, 2, figsize=(9.3, 7.2), constrained_layout=True)
    ax_a, ax_b, ax_c, ax_d = axes.ravel()

    color_low = "#6A8BB8"
    color_high = "#B9828A"
    color_direct = "#9AA3AD"
    color_calibrated = "#70A88F"

    baseline_response = baseline_response_to_source(optimization_results)
    metric_order = ["Cooling", "Heating", "Total HVAC", "Peak cooling"]
    width = 0.35
    metric_x = np.arange(len(metric_order))
    for offset, scen, color in [(-width / 2, "WWR25", color_low), (width / 2, "WWR60", color_high)]:
        vals = (
            baseline_response[baseline_response["scenario"] == scen]
            .set_index("metric_label")
            .reindex(metric_order)["pct_change_from_source_wwr40"]
        )
        ax_a.bar(metric_x + offset, vals, width=width, color=color, label=scen)
    ax_a.axhline(0, color="#555555", linewidth=0.8)
    ax_a.set_xticks(metric_x)
    ax_a.set_xticklabels(["Cooling", "Heating", "Total\nHVAC", "Peak\ncooling"])
    ax_a.set_ylabel("Change from WWR40 baseline (%)")
    ax_a.set_title("No-tree baseline response")
    ax_a.legend(frameon=False)

    cal_total = calibration[calibration["target"] == "annual_total_hvac_kwh_pct_change"].copy()
    x = np.arange(len(cal_total))
    ax_b.bar(x - 0.18, cal_total["zero_rmse"], width=0.36, color=color_direct, label="Direct transfer")
    ax_b.bar(x + 0.18, cal_total["fewshot_loo_rmse"], width=0.36, color=color_calibrated, label="Calibrated")
    ax_b.set_xticks(x)
    ax_b.set_xticklabels(cal_total["scenario"])
    ax_b.set_ylabel("RMSE, total HVAC (%)")
    ax_b.set_title("Few-shot calibration")
    ax_b.legend(frameon=False)

    opt = comparison[
        (comparison["target"] == "annual_total_hvac_kwh_pct_change")
        & (comparison["sensitivity_role"].isin(["Total optimum", "Peak optimum", "Cost-balanced", "Heating-preserving", "Low-tree efficient", "Peak/tree efficient"]))
    ].copy()
    colors = {"WWR25": color_low, "WWR60": color_high}
    for scen, group in opt.groupby("scenario"):
        ax_c.scatter(group["energyplus_true"], group["zero_pred"], s=38, color=colors[scen], alpha=0.35, marker="o", label=f"{scen} direct")
        ax_c.scatter(group["energyplus_true"], group["fewshot_pred"], s=46, color=colors[scen], marker="s", label=f"{scen} calibrated")
    if not opt.empty:
        lo = min(opt[["energyplus_true", "zero_pred", "fewshot_pred"]].min()) - 0.25
        hi = max(opt[["energyplus_true", "zero_pred", "fewshot_pred"]].max()) + 0.25
        ax_c.plot([lo, hi], [lo, hi], color="#111111", linestyle="--", linewidth=0.9)
        ax_c.set_xlim(lo, hi)
        ax_c.set_ylim(lo, hi)
    ax_c.set_xlabel("EnergyPlus true total-HVAC change (%)")
    ax_c.set_ylabel("Predicted change (%)")
    ax_c.set_title("Optimization verification")
    ax_c.legend(frameon=False, ncol=2)

    display_roles = ["Total optimum", "Peak optimum", "Cost-balanced", "Heating-preserving", "Low-tree efficient", "Peak/tree efficient"]
    opt_res = optimization_results[optimization_results["sensitivity_role"].isin(display_roles)].copy()
    role_x = np.arange(len(display_roles))
    for scen, offset, color in [("WWR25", -0.18, color_low), ("WWR60", 0.18, color_high)]:
        vals = (
            opt_res[opt_res["scenario"] == scen]
            .set_index("sensitivity_role")
            .reindex(display_roles)["annual_total_hvac_kwh_pct_change"]
        )
        ax_d.bar(role_x + offset, vals, width=0.36, color=color, label=scen)
    ax_d.axhline(0, color="#555555", linewidth=0.8)
    ax_d.set_xticks(role_x)
    ax_d.set_xticklabels(["Total", "Peak", "Cost", "Heat", "Low-N", "Peak/N"], rotation=0)
    ax_d.set_ylabel("Verified total-HVAC change (%)")
    ax_d.set_title("Verified optimized layouts")
    ax_d.legend(frameon=False)

    for label, ax in zip("abcd", [ax_a, ax_b, ax_c, ax_d]):
        ax.text(-0.13, 1.05, label, transform=ax.transAxes, fontsize=13, fontweight="bold", ha="left", va="bottom")

    for ext in ["png", "pdf", "svg", "tiff"]:
        fig.savefig(FIG_DIR / f"wwr_sensitivity_transfer.{ext}", bbox_inches="tight")
    plt.close(fig)


def write_report(
    wwr_check: pd.DataFrame,
    calibration: pd.DataFrame,
    comparison: pd.DataFrame,
    optimization_results: pd.DataFrame,
    fixed_pareto: pd.DataFrame,
    cross_pareto: pd.DataFrame,
) -> None:
    lines = [
        "# WWR transfer sensitivity test",
        "",
        "## Scenario definition",
        "",
        "- Source scenario: WWR=40%, used to train the proposed M8 surrogate.",
        "- Target scenarios: WWR=25% and WWR=60%.",
        "- Envelope constructions, weather file, schedules, zoning, HVAC assumptions, and candidate tree positions are unchanged.",
        "- For each target scenario, windows are rebuilt and the overlap-aware tree-window-zone-season dynamic hypergraph is recomputed.",
        "",
        "## WWR check",
        "",
    ]
    for scen, group in wwr_check[wwr_check["scenario"].isin(["WWR25", "WWR60"])].groupby("scenario"):
        max_error = (group["wwr"] - group["target_wwr"]).abs().max()
        lines.append(f"- {scen}: maximum absolute facade WWR error = {max_error:.8f}.")
    baseline_response = baseline_response_to_source(optimization_results)
    lines.extend(["", "## No-tree baseline response", ""])
    for scen, group in baseline_response.groupby("scenario"):
        vals = group.set_index("metric_label")["pct_change_from_source_wwr40"]
        lines.append(
            f"- {scen}: cooling {vals['Cooling']:+.2f}%, heating {vals['Heating']:+.2f}%, "
            f"total HVAC {vals['Total HVAC']:+.2f}%, peak cooling {vals['Peak cooling']:+.2f}% relative to WWR40."
        )
    lines.extend(["", "## Few-shot calibration", ""])
    for _, row in calibration.iterrows():
        lines.append(
            f"- {row['scenario']} {row['target_label']}: zero RMSE={row['zero_rmse']:.3f}, "
            f"few-shot LOO RMSE={row['fewshot_loo_rmse']:.3f}, "
            f"affine y={row['affine_intercept']:.3f}+{row['affine_slope']:.3f}x."
        )
    lines.extend(["", "## Optimization verification", ""])
    opt = comparison[comparison["sensitivity_role"].isin(["Total optimum", "Peak optimum", "Cost-balanced", "Heating-preserving", "Low-tree efficient", "Peak/tree efficient"])]
    summary_rows = []
    for (scen, target), sub in opt.groupby(["scenario", "target"]):
        summary_rows.append(
            {
                "scenario": scen,
                "target": target,
                "zero_mae": mean_absolute_error(sub["energyplus_true"], sub["zero_pred"]),
                "fewshot_mae": mean_absolute_error(sub["energyplus_true"], sub["fewshot_pred"]),
                "zero_rmse": mean_squared_error(sub["energyplus_true"], sub["zero_pred"]) ** 0.5,
                "fewshot_rmse": mean_squared_error(sub["energyplus_true"], sub["fewshot_pred"]) ** 0.5,
            }
        )
    verification_summary = pd.DataFrame(summary_rows)
    verification_summary.to_csv(TABLE_DIR / "wwr_sensitivity_optimization_verification_summary.csv", index=False, encoding="utf-8-sig")
    for _, row in verification_summary.iterrows():
        lines.append(
            f"- {row['scenario']} {TARGET_LABELS[row['target']]}: zero MAE={row['zero_mae']:.3f}, "
            f"few-shot MAE={row['fewshot_mae']:.3f}; zero RMSE={row['zero_rmse']:.3f}, "
            f"few-shot RMSE={row['fewshot_rmse']:.3f}."
        )
    lines.extend(["", "## Verified representative layouts", ""])
    for _, row in optimization_results[optimization_results["sensitivity_role"].isin(["Total optimum", "Peak optimum", "Cost-balanced", "Heating-preserving", "Low-tree efficient", "Peak/tree efficient"])].iterrows():
        lines.append(
            f"- {row['scenario']} {row['sensitivity_role']}: {row['layout_id']} "
            f"({row['layout_name']}), N={int(row['N_tree'])}, total={row['annual_total_hvac_kwh_pct_change']:.3f}%, "
            f"peak={row['peak_cooling_kw_pct_change']:.3f}%, heating={row['annual_heating_kwh_pct_change']:.3f}%."
        )
    lines.extend(
        [
            "",
            "## Pareto pool sizes",
            "",
        ]
    )
    for scen in ["WWR25", "WWR60"]:
        lines.append(
            f"- {scen}: fixed-N Pareto={len(fixed_pareto[fixed_pareto['scenario'] == scen])}, "
            f"cross-N cost-aware Pareto={len(cross_pareto[cross_pareto['scenario'] == scen])}."
        )
    (REPORT_DIR / "wwr_sensitivity_transfer_summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def run_one_target(
    wwr: float,
    layouts: pd.DataFrame,
    pool: pd.DataFrame,
    train_models: dict[str, object],
    numeric_features: list[str],
    categorical_features: list[str],
    energyplus_exe: Path,
    epw: Path,
    run_root: Path,
    max_workers: int,
    force: bool,
) -> dict[str, pd.DataFrame]:
    print(f"\n=== {scenario_label(wwr)} target scenario ===", flush=True)
    idf_path, wwr_check = build_target_wwr_idf(wwr)
    print(f"Built target IDF: {idf_path}", flush=True)

    print(f"Rebuilding sample dynamic hypergraph for {scenario_label(wwr)}...", flush=True)
    sample_overlap, _ = build_overlap_features_for_layouts(layouts, idf_path, wwr, "sample")
    sample_pred_frame = prepare_prediction_frame(layouts, sample_overlap, numeric_features, categorical_features)
    sample_zero = predict_with_models(sample_pred_frame, train_models, numeric_features, categorical_features, "zero_pred")
    sample_zero["scenario"] = scenario_label(wwr)
    sample_zero["target_wwr"] = wwr
    sample_zero.to_csv(TABLE_DIR / f"wwr_sensitivity_{scenario_slug(wwr)}_zero_shot_sample_predictions.csv", index=False, encoding="utf-8-sig")

    baseline = layouts[layouts["layout_id"] == "L0000"].copy()
    baseline["sensitivity_role"] = f"{scenario_label(wwr)} no-tree baseline"
    calibration = select_calibration_layouts(layouts)
    calibration["scenario"] = scenario_label(wwr)
    calibration["target_wwr"] = wwr
    calibration.to_csv(TABLE_DIR / f"wwr_sensitivity_{scenario_slug(wwr)}_calibration_layouts.csv", index=False, encoding="utf-8-sig")

    first_layouts = pd.concat([baseline, calibration], ignore_index=True)
    first_manifest = generate_scenario_idfs(first_layouts, wwr, idf_path, f"wwr_sensitivity_{scenario_slug(wwr)}_calibration_idf_manifest.csv")
    first_run = run_energyplus_manifest(first_manifest, wwr, energyplus_exe, epw, run_root, max_workers, force)
    first_results = extract_results(first_run, wwr)

    calibration_true = first_results[first_results["sensitivity_role"] == "few_shot_calibration"].copy()
    calibration_joined = calibration_true.merge(
        sample_zero[["scenario", "layout_id", *[f"zero_pred_{target}" for target in TARGETS]]],
        on=["scenario", "layout_id"],
        how="left",
    )
    calibration_models, calibration_diag = fit_affine_calibration(calibration_joined, wwr)
    sample_calibrated = apply_calibration(sample_zero, calibration_models)
    sample_calibrated.to_csv(TABLE_DIR / f"wwr_sensitivity_{scenario_slug(wwr)}_fewshot_sample_predictions.csv", index=False, encoding="utf-8-sig")

    print(f"Rebuilding candidate-pool dynamic hypergraph for {scenario_label(wwr)}...", flush=True)
    pool_overlap, _ = build_overlap_features_for_layouts(pool, idf_path, wwr, "candidate_pool")
    pool_pred_frame = prepare_prediction_frame(pool, pool_overlap, numeric_features, categorical_features)
    pool_zero = predict_with_models(pool_pred_frame, train_models, numeric_features, categorical_features, "zero_pred")
    pool_zero["scenario"] = scenario_label(wwr)
    pool_zero["target_wwr"] = wwr
    pool_pred = apply_calibration(pool_zero, calibration_models)
    pool_pred.to_csv(TABLE_DIR / f"wwr_sensitivity_{scenario_slug(wwr)}_candidate_pool_predictions.csv", index=False, encoding="utf-8-sig")

    fixed_pareto, cross_pareto, reps = select_optimization_representatives(pool_pred, wwr)
    fixed_pareto.to_csv(TABLE_DIR / f"wwr_sensitivity_{scenario_slug(wwr)}_fixed_n_pareto.csv", index=False, encoding="utf-8-sig")
    cross_pareto.to_csv(TABLE_DIR / f"wwr_sensitivity_{scenario_slug(wwr)}_cross_n_cost_pareto.csv", index=False, encoding="utf-8-sig")
    reps.to_csv(TABLE_DIR / f"wwr_sensitivity_{scenario_slug(wwr)}_optimization_representatives.csv", index=False, encoding="utf-8-sig")
    print(f"Selected {len(reps)} representative role(s), {reps['layout_id'].nunique()} unique layout(s).", flush=True)

    rep_manifest = generate_scenario_idfs(reps, wwr, idf_path, f"wwr_sensitivity_{scenario_slug(wwr)}_optimization_idf_manifest.csv")
    rep_run = run_energyplus_manifest(rep_manifest, wwr, energyplus_exe, epw, run_root, max_workers, force)
    run_all = pd.concat([first_run, rep_run], ignore_index=True).drop_duplicates(subset=["layout_id"], keep="last")
    run_all.to_csv(TABLE_DIR / f"wwr_sensitivity_{scenario_slug(wwr)}_eplus_run_manifest.csv", index=False, encoding="utf-8-sig")
    results = extract_results(run_all, wwr)
    results.to_csv(TABLE_DIR / f"wwr_sensitivity_{scenario_slug(wwr)}_eplus_results.csv", index=False, encoding="utf-8-sig")

    predictions = pd.concat([sample_calibrated, pool_pred], ignore_index=True, sort=False).drop_duplicates(subset=["scenario", "layout_id"], keep="last")
    comparison = compare_predictions_to_eplus(results, predictions)
    comparison.to_csv(TABLE_DIR / f"wwr_sensitivity_{scenario_slug(wwr)}_prediction_vs_eplus.csv", index=False, encoding="utf-8-sig")

    return {
        "wwr_check": wwr_check,
        "calibration": calibration_diag,
        "results": results,
        "comparison": comparison,
        "pool_pred": pool_pred,
        "fixed_pareto": fixed_pareto,
        "cross_pareto": cross_pareto,
        "reps": reps,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--energyplus-exe", type=Path, default=DEFAULT_ENERGYPLUS_EXE)
    parser.add_argument("--epw", type=Path, default=DEFAULT_EPW)
    parser.add_argument("--run-root", type=Path, default=DEFAULT_RUN_ROOT)
    parser.add_argument("--max-workers", type=int, default=4)
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--only-build", action="store_true", help="Build target IDFs and zero-shot feature inputs, then stop before EnergyPlus.")
    args = parser.parse_args()

    TABLE_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    start = time.time()
    candidates = tree_idf_mod.load_candidates()
    all_position_ids = [candidate.position_id for candidate in candidates]
    layouts = pd.read_csv(LAYOUTS_CSV)
    layouts["selected_positions"] = layouts.apply(lambda row: selected_position_string(row, all_position_ids), axis=1)

    print("Training source-scenario M8 surrogate from WWR40 data...", flush=True)
    train_df, numeric_features, categorical_features = original_training_data()
    train_models = train_zero_shot_models(train_df, numeric_features, categorical_features)

    print("Generating shared optimization candidate pool...", flush=True)
    pool, stratum_summary = opt_mod.generate_candidate_pool()
    pool["selected_positions"] = pool.apply(lambda row: selected_position_string(row, all_position_ids), axis=1)
    stratum_summary.to_csv(TABLE_DIR / "wwr_sensitivity_candidate_pool_strata.csv", index=False, encoding="utf-8-sig")

    results_by_target: list[dict[str, pd.DataFrame]] = []
    for wwr in TARGET_WWRS:
        if args.only_build:
            idf_path, wwr_check = build_target_wwr_idf(wwr)
            sample_overlap, _ = build_overlap_features_for_layouts(layouts, idf_path, wwr, "sample")
            sample_pred_frame = prepare_prediction_frame(layouts, sample_overlap, numeric_features, categorical_features)
            sample_zero = predict_with_models(sample_pred_frame, train_models, numeric_features, categorical_features, "zero_pred")
            sample_zero["scenario"] = scenario_label(wwr)
            sample_zero["target_wwr"] = wwr
            sample_zero.to_csv(TABLE_DIR / f"wwr_sensitivity_{scenario_slug(wwr)}_zero_shot_sample_predictions.csv", index=False, encoding="utf-8-sig")
            results_by_target.append({"wwr_check": wwr_check})
        else:
            results_by_target.append(
                run_one_target(
                    wwr,
                    layouts,
                    pool,
                    train_models,
                    numeric_features,
                    categorical_features,
                    args.energyplus_exe,
                    args.epw,
                    args.run_root,
                    args.max_workers,
                    args.force,
                )
            )

    wwr_check_all = pd.concat([item["wwr_check"] for item in results_by_target], ignore_index=True)
    wwr_check_all.to_csv(TABLE_DIR / "wwr_sensitivity_wwr_check.csv", index=False, encoding="utf-8-sig")

    if args.only_build:
        print("Stopped after build/zero-shot stage by request.", flush=True)
        return

    calibration_all = pd.concat([item["calibration"] for item in results_by_target], ignore_index=True)
    comparison_all = pd.concat([item["comparison"] for item in results_by_target], ignore_index=True)
    results_all = pd.concat([item["results"] for item in results_by_target], ignore_index=True)
    fixed_all = pd.concat([item["fixed_pareto"] for item in results_by_target], ignore_index=True)
    cross_all = pd.concat([item["cross_pareto"] for item in results_by_target], ignore_index=True)
    reps_all = pd.concat([item["reps"] for item in results_by_target], ignore_index=True)

    calibration_all.to_csv(TABLE_DIR / "wwr_sensitivity_fewshot_calibration_diagnostics.csv", index=False, encoding="utf-8-sig")
    comparison_all.to_csv(TABLE_DIR / "wwr_sensitivity_prediction_vs_eplus.csv", index=False, encoding="utf-8-sig")
    results_all.to_csv(TABLE_DIR / "wwr_sensitivity_eplus_results.csv", index=False, encoding="utf-8-sig")
    fixed_all.to_csv(TABLE_DIR / "wwr_sensitivity_fixed_n_pareto.csv", index=False, encoding="utf-8-sig")
    cross_all.to_csv(TABLE_DIR / "wwr_sensitivity_cross_n_cost_pareto.csv", index=False, encoding="utf-8-sig")
    reps_all.to_csv(TABLE_DIR / "wwr_sensitivity_optimization_representatives.csv", index=False, encoding="utf-8-sig")

    draw_figure(wwr_check_all, calibration_all, comparison_all, results_all)
    write_report(wwr_check_all, calibration_all, comparison_all, results_all, fixed_all, cross_all)

    print(f"Completed WWR sensitivity test in {(time.time() - start) / 60.0:.1f} min.", flush=True)
    print(f"Report: {REPORT_DIR / 'wwr_sensitivity_transfer_summary.md'}", flush=True)
    print(f"Figure: {FIG_DIR / 'wwr_sensitivity_transfer.png'}", flush=True)


if __name__ == "__main__":
    main()
