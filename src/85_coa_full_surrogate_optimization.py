"""Train a CoA-specific dynamic ray-traced surrogate and optimize layouts."""

from __future__ import annotations

import datetime as dt
import importlib.util
import math
import random
import sqlite3
import sys
from dataclasses import dataclass
from pathlib import Path

import joblib
import lightgbm as lgb
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_81 = PROJECT_ROOT / "src" / "81_coa_complex_applicability_demo.py"
SRC_83 = PROJECT_ROOT / "src" / "83_prepare_coa_full_method_samples.py"

DATA_DIR = PROJECT_ROOT / "data" / "complex_geometry" / "coa_full_method"
LAYOUTS_CSV = DATA_DIR / "coa_full_layout_samples.csv"
CANDIDATES_CSV = DATA_DIR / "coa_full_candidate_positions.csv"
RESULTS_CSV = PROJECT_ROOT / "outputs" / "tables" / "coa_full_eplus_results.csv"
FEATURES_CSV = DATA_DIR / "coa_full_dynamic_raytrace_features.csv"
POOL_CSV = DATA_DIR / "coa_full_optimization_candidate_pool.csv"
POOL_FEATURES_CSV = DATA_DIR / "coa_full_optimization_candidate_features.csv"
PREDICTIONS_CSV = PROJECT_ROOT / "outputs" / "tables" / "coa_full_optimization_candidate_predictions.csv"
REPRESENTATIVES_CSV = PROJECT_ROOT / "outputs" / "tables" / "coa_full_optimization_representatives.csv"
METRICS_CSV = PROJECT_ROOT / "outputs" / "tables" / "coa_full_surrogate_metrics.csv"
PARETO_CSV = PROJECT_ROOT / "outputs" / "tables" / "coa_full_optimization_pareto.csv"
MODEL_DIR = PROJECT_ROOT / "outputs" / "models" / "coa_full"
FIG_PATH = PROJECT_ROOT / "outputs" / "figures" / "nature_coa_full_surrogate_optimization.png"

LATITUDE_DEG = 31.9316
LONGITUDE_DEG = 118.8996
UTC_OFFSET_HOURS = 8.0
SAMPLES_U = 3
SAMPLES_V = 3
EPS = 1e-8
RANDOM_STATE = 20260531
POOL_REPEATS_PER_STRATUM = 334
MIN_ALTITUDE_DEG = 0.0
OCCUPIED_START_HOUR = 7
OCCUPIED_END_HOUR = 18
TOP_COOLING_FRACTION = 0.05
TOP_HEATING_SOUTH_FRACTION = 0.30

FACADES = ["South", "East", "West", "North"]
TIME_GROUPS = [
    "cooling_occupied_solar",
    "heating_occupied_solar",
    "transition_occupied_solar",
    "annual_occupied_solar",
    "peak_cooling_top5",
    "heating_solar_south_top30",
]
SHGC_BY_FACADE = {"South": 0.35, "East": 0.35, "West": 0.35, "North": 0.40}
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
OBJECTIVES = [
    "pred_annual_total_hvac_kwh_pct_change",
    "pred_peak_cooling_kw_pct_change",
    "pred_annual_heating_kwh_pct_change",
]


@dataclass(frozen=True)
class TimeEntry:
    time_group: str
    representative_time: dt.datetime
    hour_count: int
    tree_transmittance: float


@dataclass(frozen=True)
class Sample:
    point: np.ndarray
    beam_shgc: float
    facade: str
    zone_group: str


_WINDOWS_CACHE: list[dict] | None = None


def load_module(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot load {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


coa = load_module(SRC_81, "coa_full_surrogate_base")
prep = load_module(SRC_83, "coa_full_sample_preparation")


def configure_style() -> None:
    plt.rcParams.update(
        {
            "figure.dpi": 300,
            "savefig.dpi": 300,
            "font.family": "Arial",
            "axes.titlesize": 9.6,
            "axes.labelsize": 8.8,
            "xtick.labelsize": 7.8,
            "ytick.labelsize": 7.8,
            "legend.fontsize": 7.4,
            "axes.linewidth": 0.75,
            "grid.color": "#e9e9e9",
            "grid.linewidth": 0.5,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def seasonal_tau(month: int) -> float:
    if month in {6, 7, 8, 9}:
        return 0.15
    if month in {11, 12, 1, 2, 3}:
        return 0.60
    return 0.35


def season_group(month: int) -> str:
    if month in {6, 7, 8, 9}:
        return "cooling_occupied_solar"
    if month in {11, 12, 1, 2, 3}:
        return "heating_occupied_solar"
    return "transition_occupied_solar"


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
    }.get(facade, np.zeros(3))


def is_workday(local_time: dt.datetime) -> bool:
    return local_time.weekday() < 5


def is_occupied_solar_hour(local_time: dt.datetime) -> bool:
    if not is_workday(local_time):
        return False
    if local_time.hour < OCCUPIED_START_HOUR or local_time.hour > OCCUPIED_END_HOUR:
        return False
    _, altitude, _ = solar_vector_enu(local_time)
    return altitude > MIN_ALTITUDE_DEG


def bin_to_representative_time(month: int, hour: int) -> dt.datetime:
    return dt.datetime(2017, month, min(15, 28), 23 if hour == 24 else hour, 0)


def add_binned_entries(rows: list[TimeEntry], time_group: str, times: list[dt.datetime]) -> None:
    counts: dict[tuple[int, int], int] = {}
    for local_time in times:
        counts[(local_time.month, local_time.hour)] = counts.get((local_time.month, local_time.hour), 0) + 1
    for (month, hour), count in sorted(counts.items()):
        representative = bin_to_representative_time(month, hour)
        _, altitude, _ = solar_vector_enu(representative)
        if altitude <= MIN_ALTITUDE_DEG:
            continue
        rows.append(TimeEntry(time_group, representative, count, seasonal_tau(month)))


def datetime_from_energyplus(year: int, month: int, day: int, hour: int, minute: int = 0) -> dt.datetime:
    return dt.datetime(year, month, day, 23 if hour == 24 else hour, minute)


def baseline_hourly(variable_name: str) -> pd.DataFrame:
    results = pd.read_csv(RESULTS_CSV)
    run_dir = Path(str(results[results["layout_id"].eq("CF000")].iloc[0]["run_dir"]))
    con = sqlite3.connect(run_dir / "eplusout.sql")
    data = pd.read_sql_query(
        """
        SELECT
            MIN(t.Year) AS year,
            MIN(t.Month) AS month,
            MIN(t.Day) AS day,
            MIN(t.Hour) AS hour,
            SUM(rd.Value) AS value_j
        FROM ReportData rd
        JOIN ReportDataDictionary rdd
          ON rd.ReportDataDictionaryIndex = rdd.ReportDataDictionaryIndex
        JOIN Time t
          ON rd.TimeIndex = t.TimeIndex
        WHERE rdd.Name = ?
        GROUP BY rd.TimeIndex
        ORDER BY rd.TimeIndex
        """,
        con,
        params=(variable_name,),
    )
    con.close()
    data["local_time"] = [
        datetime_from_energyplus(int(row.year), int(row.month), int(row.day), int(row.hour))
        for row in data.itertuples(index=False)
    ]
    return data


def time_entries() -> list[TimeEntry]:
    by_group = {group: [] for group in ["cooling_occupied_solar", "heating_occupied_solar", "transition_occupied_solar", "annual_occupied_solar"]}
    start = dt.datetime(2017, 1, 1, 1, 0)
    for offset in range(8760):
        local_time = start + dt.timedelta(hours=offset)
        if not is_occupied_solar_hour(local_time):
            continue
        by_group[season_group(local_time.month)].append(local_time)
        by_group["annual_occupied_solar"].append(local_time)
    entries: list[TimeEntry] = []
    for group, times in by_group.items():
        add_binned_entries(entries, group, times)

    cooling = baseline_hourly(coa.COOLING_VAR)
    cooling["solar"] = cooling["local_time"].apply(lambda t: is_occupied_solar_hour(t))
    top = cooling[cooling["solar"] & cooling["value_j"].gt(0)].sort_values("value_j", ascending=False)
    n_top = max(1, math.ceil(len(top) * TOP_COOLING_FRACTION))
    add_binned_entries(entries, "peak_cooling_top5", top.head(n_top)["local_time"].tolist())

    heating = baseline_hourly(coa.HEATING_VAR)
    heating = heating[heating["local_time"].apply(lambda t: is_occupied_solar_hour(t) and t.month in {11, 12, 1, 2, 3}) & heating["value_j"].gt(0)].copy()
    if len(heating):
        # Select south-facing winter solar opportunities in heating hours. The
        # within-group raytrace weight still uses represented hour counts.
        heating["south_solar_score"] = heating["local_time"].apply(lambda t: south_available_solar_score(t))
        heating = heating.sort_values("south_solar_score", ascending=False)
        n_heat = max(1, math.ceil(len(heating) * TOP_HEATING_SOUTH_FRACTION))
        add_binned_entries(entries, "heating_solar_south_top30", heating.head(n_heat)["local_time"].tolist())
    return entries


def zone_group_from_zone(zone: str, fallback_facade: str) -> str:
    lowered = str(zone).lower()
    for key in ["south", "east", "west", "north"]:
        if key in lowered:
            return key
    return fallback_facade.lower()


def window_samples_for_time(windows: list[dict], sun_vector: np.ndarray) -> list[Sample]:
    samples: list[Sample] = []
    for window in windows:
        facade = window["orientation"]
        if facade not in FACADES:
            continue
        incidence = max(0.0, float(np.dot(sun_vector, orientation_normal(facade))))
        if incidence <= 0.0:
            continue
        vertices = np.array(window["vertices"], dtype=float)
        x_min, y_min, z_min = vertices.min(axis=0)
        x_max, y_max, z_max = vertices.max(axis=0)
        n_samples = SAMPLES_U * SAMPLES_V
        parent = window.get("parent_surface") or {}
        zone = parent.get("zone", "") if isinstance(parent, dict) else ""
        for i in range(SAMPLES_U):
            u = (i + 0.5) / SAMPLES_U
            for j in range(SAMPLES_V):
                v = (j + 0.5) / SAMPLES_V
                if facade in {"South", "North"}:
                    point = np.array([x_min + u * (x_max - x_min), y_min, z_min + v * (z_max - z_min)])
                else:
                    point = np.array([x_min, y_min + u * (y_max - y_min), z_min + v * (z_max - z_min)])
                beam_shgc = float(window["area"]) * incidence * SHGC_BY_FACADE[facade] / n_samples
                samples.append(Sample(point, beam_shgc, facade, zone_group_from_zone(str(zone), facade)))
    return samples


def south_available_solar_score(local_time: dt.datetime) -> float:
    global _WINDOWS_CACHE
    if _WINDOWS_CACHE is None:
        objects = coa.parse_idf(coa.SOURCE_IDF)
        _surfaces, _WINDOWS_CACHE = coa.read_geometry(objects)
    sun_vector, altitude, _ = solar_vector_enu(local_time)
    if altitude <= MIN_ALTITUDE_DEG:
        return 0.0
    return sum(sample.beam_shgc for sample in window_samples_for_time(_WINDOWS_CACHE, sun_vector) if sample.facade == "South")


def crosses_tree(point: np.ndarray, direction: np.ndarray, candidate: object) -> bool:
    hr = coa.CROWN_DIAMETER_M / 2.0
    vr = (coa.TREE_HEIGHT_M - coa.CROWN_BOTTOM_M) / 2.0
    cz = (coa.TREE_HEIGHT_M + coa.CROWN_BOTTOM_M) / 2.0

    # Face 1: vertical east-west ellipse, y = candidate.y.
    if abs(direction[1]) > EPS:
        t = (candidate.y - point[1]) / direction[1]
        if t > EPS:
            hit = point + t * direction
            if ((hit[0] - candidate.x) / hr) ** 2 + ((hit[2] - cz) / vr) ** 2 <= 1.0 + 1e-9:
                return True
    # Face 2: vertical north-south ellipse, x = candidate.x.
    if abs(direction[0]) > EPS:
        t = (candidate.x - point[0]) / direction[0]
        if t > EPS:
            hit = point + t * direction
            if ((hit[1] - candidate.y) / hr) ** 2 + ((hit[2] - cz) / vr) ** 2 <= 1.0 + 1e-9:
                return True
    return False


def feature_columns() -> list[str]:
    cols: list[str] = []
    for group in TIME_GROUPS:
        cols.extend(
            [
                f"coa_ray_abs_total_{group}",
                f"coa_ray_available_total_{group}",
                f"coa_ray_ratio_total_{group}",
            ]
        )
        for facade in FACADES:
            f = facade.lower()
            cols.extend(
                [
                    f"coa_ray_abs_{f}_{group}",
                    f"coa_ray_available_{f}_{group}",
                    f"coa_ray_ratio_{f}_{group}",
                ]
            )
        for zone in [f.lower() for f in FACADES]:
            cols.extend(
                [
                    f"coa_ray_zone_abs_{zone}_{group}",
                    f"coa_ray_zone_available_{zone}_{group}",
                    f"coa_ray_zone_ratio_{zone}_{group}",
                ]
            )
    return cols


def build_raytrace_features(layouts: pd.DataFrame) -> pd.DataFrame:
    objects = coa.parse_idf(coa.SOURCE_IDF)
    _surfaces, windows = coa.read_geometry(objects)
    candidates = prep.load_candidates()
    position_ids = [candidate.position_id for candidate in candidates]
    z_matrix = layouts[[f"z_{pid}" for pid in position_ids]].to_numpy(dtype=np.float32)
    entries = time_entries()

    values = {col: np.zeros(len(layouts), dtype=np.float64) for col in feature_columns()}
    for entry_idx, entry in enumerate(entries, start=1):
        sun_vector, altitude, _ = solar_vector_enu(entry.representative_time)
        if altitude <= MIN_ALTITUDE_DEG:
            continue
        samples = window_samples_for_time(windows, sun_vector)
        if not samples:
            continue
        hit = np.zeros((len(samples), len(candidates)), dtype=np.float32)
        for si, sample in enumerate(samples):
            for ci, candidate in enumerate(candidates):
                if crosses_tree(sample.point, sun_vector, candidate):
                    hit[si, ci] = 1.0
        hit_counts = hit @ z_matrix.T
        blocked = 1.0 - np.power(entry.tree_transmittance, hit_counts, dtype=np.float64)
        beam_shgc = np.array([sample.beam_shgc for sample in samples], dtype=np.float64)
        weight = float(entry.hour_count)
        blocked_weight = blocked * beam_shgc[:, None] * weight
        available_weight = beam_shgc[:, None] * weight
        group = entry.time_group
        values[f"coa_ray_abs_total_{group}"] += blocked_weight.sum(axis=0)
        values[f"coa_ray_available_total_{group}"] += available_weight.sum(axis=0)
        facades = np.array([sample.facade for sample in samples], dtype=object)
        zones = np.array([sample.zone_group for sample in samples], dtype=object)
        for facade in FACADES:
            mask = facades == facade
            if mask.any():
                f = facade.lower()
                values[f"coa_ray_abs_{f}_{group}"] += blocked_weight[mask, :].sum(axis=0)
                values[f"coa_ray_available_{f}_{group}"] += available_weight[mask, :].sum(axis=0)
        for zone in [f.lower() for f in FACADES]:
            mask = zones == zone
            if mask.any():
                values[f"coa_ray_zone_abs_{zone}_{group}"] += blocked_weight[mask, :].sum(axis=0)
                values[f"coa_ray_zone_available_{zone}_{group}"] += available_weight[mask, :].sum(axis=0)
        if entry_idx % 20 == 0:
            print(f"raytrace bins {entry_idx}/{len(entries)}")

    for group in TIME_GROUPS:
        abs_col = f"coa_ray_abs_total_{group}"
        avail_col = f"coa_ray_available_total_{group}"
        values[f"coa_ray_ratio_total_{group}"] = np.divide(values[abs_col], values[avail_col], out=np.zeros_like(values[abs_col]), where=values[avail_col] > 0)
        for facade in FACADES:
            f = facade.lower()
            abs_col = f"coa_ray_abs_{f}_{group}"
            avail_col = f"coa_ray_available_{f}_{group}"
            values[f"coa_ray_ratio_{f}_{group}"] = np.divide(values[abs_col], values[avail_col], out=np.zeros_like(values[abs_col]), where=values[avail_col] > 0)
        for zone in [f.lower() for f in FACADES]:
            abs_col = f"coa_ray_zone_abs_{zone}_{group}"
            avail_col = f"coa_ray_zone_available_{zone}_{group}"
            values[f"coa_ray_zone_ratio_{zone}_{group}"] = np.divide(values[abs_col], values[avail_col], out=np.zeros_like(values[abs_col]), where=values[avail_col] > 0)

    return pd.concat([layouts[["layout_id", "layout_name", "sample_type", "N_tree"]].reset_index(drop=True), pd.DataFrame(values)], axis=1)


def numeric_feature_columns(df: pd.DataFrame) -> list[str]:
    descriptor_cols = [
        "N_tree",
        "n_near",
        "n_far",
        "n_outer_envelope",
        "n_recess",
        "n_outer_corner",
        "n_corner",
        "has_corner",
        "has_recess",
        "n_local_south",
        "n_local_east",
        "n_local_west",
        "n_local_north",
        "n_local_corner",
        "n_south",
        "n_east",
        "n_west",
        "n_north",
        "n_envelope_near",
        "n_envelope_far",
        "n_recess_near",
        "n_recess_far",
        "n_corner_near",
        "n_corner_far",
        "tree_centroid_x",
        "tree_centroid_y",
        "tree_spread_x",
        "tree_spread_y",
        "tree_bbox_width",
        "tree_bbox_depth",
        "min_tree_distance",
        "mean_tree_spacing",
        "context_entropy",
        "facade_entropy",
        "distance_entropy",
        "local_orientation_entropy",
        "south_window_potential_index",
        "east_window_potential_index",
        "west_window_potential_index",
        "north_window_potential_index",
    ]
    ray_cols = [col for col in df.columns if col.startswith("coa_ray_")]
    return [col for col in descriptor_cols + ray_cols if col in df.columns]


def make_model(numeric_features: list[str], categorical_features: list[str]) -> Pipeline:
    preprocess = ColumnTransformer(
        [
            ("num", StandardScaler(), numeric_features),
            ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_features),
        ],
        remainder="drop",
    )
    regressor = lgb.LGBMRegressor(
        objective="regression",
        n_estimators=220,
        learning_rate=0.035,
        num_leaves=11,
        min_child_samples=4,
        subsample=0.85,
        colsample_bytree=0.9,
        random_state=RANDOM_STATE,
        verbose=-1,
    )
    return Pipeline([("preprocess", preprocess), ("model", regressor)])


def evaluate(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    return {
        "MAE": float(mean_absolute_error(y_true, y_pred)),
        "RMSE": float(mean_squared_error(y_true, y_pred) ** 0.5),
        "R2": float(r2_score(y_true, y_pred)) if len(y_true) > 1 else np.nan,
    }


def pareto_mask(values: np.ndarray) -> np.ndarray:
    keep = np.ones(values.shape[0], dtype=bool)
    for i in range(values.shape[0]):
        dominated = np.all(values <= values[i], axis=1) & np.any(values < values[i], axis=1)
        dominated[i] = False
        keep[i] = not np.any(dominated)
    return keep


def train_surrogate(df: pd.DataFrame) -> tuple[dict[str, object], pd.DataFrame]:
    random_df = df[df["sample_type"].eq("random_stratified")].sample(frac=1.0, random_state=RANDOM_STATE)
    n_test = max(8, math.ceil(len(random_df) * 0.20))
    test_ids = set(random_df.tail(n_test)["layout_id"])
    train_mask = df["sample_type"].eq("random_stratified") & ~df["layout_id"].isin(test_ids)
    test_mask = df["layout_id"].isin(test_ids)

    numeric = numeric_feature_columns(df)
    categorical = [col for col in ["distance_pattern", "orientation_pattern", "layout_spread_class"] if col in df.columns]
    features = numeric + categorical
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    metrics_rows: list[dict[str, object]] = []
    models: dict[str, object] = {"numeric_features": numeric, "categorical_features": categorical}

    for target in TARGETS:
        model = make_model(numeric, categorical)
        model.fit(df.loc[train_mask, features], df.loc[train_mask, target])
        models[target] = model
        joblib.dump({"target": target, "numeric_features": numeric, "categorical_features": categorical, "pipeline": model}, MODEL_DIR / f"coa_full_m7_{target}.joblib")
        for split_name, mask in [("test", test_mask)]:
            if int(mask.sum()) == 0:
                continue
            y_true = df.loc[mask, target].to_numpy(dtype=float)
            y_pred = model.predict(df.loc[mask, features])
            metrics_rows.append(
                {
                    "target": target,
                    "target_label": TARGET_LABELS[target],
                    "split": split_name,
                    "n_samples": int(mask.sum()),
                    **evaluate(y_true, y_pred),
                }
            )
    metrics = pd.DataFrame(metrics_rows)
    metrics.to_csv(METRICS_CSV, index=False, encoding="utf-8-sig")
    return models, metrics


def generate_candidate_pool(candidates: list[object]) -> pd.DataFrame:
    rng = random.Random(RANDOM_STATE + 17)
    used = {
        tuple(sorted(pid for pid in str(value).split(";") if pid))
        for value in pd.read_csv(LAYOUTS_CSV)["selected_ids"].fillna("")
    }
    records: list[dict[str, object]] = []
    next_id = 1
    for n_tree in prep.TREE_NUMBERS:
        for distance_pattern in prep.DISTANCE_PATTERNS:
            for orientation_pattern in prep.ORIENTATION_PATTERNS:
                generated = 0
                for _ in range(POOL_REPEATS_PER_STRATUM):
                    try:
                        selected = prep.random_layout(candidates, n_tree, distance_pattern, orientation_pattern, used, rng)
                    except RuntimeError:
                        continue
                    key = tuple(sorted(candidate.position_id for candidate in selected))
                    if key in used:
                        continue
                    used.add(key)
                    records.append(
                        prep.base_record(
                            f"CO{next_id:05d}",
                            f"opt_N{n_tree}_{distance_pattern}_{orientation_pattern}_{generated + 1}",
                            "optimization_candidate",
                            selected,
                            candidates,
                            distance_pattern,
                            orientation_pattern,
                        )
                    )
                    next_id += 1
                    generated += 1
    return pd.DataFrame(records)


def predict_pool(pool: pd.DataFrame, pool_features: pd.DataFrame, models: dict[str, object]) -> pd.DataFrame:
    df = pool.merge(pool_features.drop(columns=["layout_name", "sample_type", "N_tree"], errors="ignore"), on="layout_id", how="left")
    numeric = models["numeric_features"]
    categorical = models["categorical_features"]
    features = numeric + categorical
    for col in numeric:
        df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0.0)
    for col in categorical:
        df[col] = df[col].fillna("unknown").astype(str)
    for target in TARGETS:
        df[f"pred_{target}"] = models[target].predict(df[features])
    values = df[OBJECTIVES].to_numpy(dtype=float)
    df["is_pareto"] = pareto_mask(values)
    return df


def choose_representatives(pred: pd.DataFrame) -> pd.DataFrame:
    rows: list[pd.Series] = []

    def tagged(row: pd.Series, representative_type: str) -> pd.Series:
        out = row.copy()
        out["representative_type"] = representative_type
        return out

    rows.append(tagged(pred.loc[pred["pred_annual_total_hvac_kwh_pct_change"].idxmin()], "Total optimum"))
    rows.append(tagged(pred.loc[pred["pred_peak_cooling_kw_pct_change"].idxmin()], "Peak optimum"))
    cost_pool = pred[pred["N_tree"].le(8)]
    rows.append(tagged(cost_pool.loc[cost_pool["pred_annual_total_hvac_kwh_pct_change"].idxmin()], "Cost-balanced"))
    rows.append(tagged(pred.loc[pred["pred_annual_heating_kwh_pct_change"].idxmin()], "Heating-preserving"))
    for n_tree in sorted(pred["N_tree"].unique()):
        sub = pred[pred["N_tree"].eq(n_tree)]
        rows.append(tagged(sub.loc[sub["pred_annual_total_hvac_kwh_pct_change"].idxmin()], f"Best N={int(n_tree)}"))
    reps = pd.DataFrame(rows).drop_duplicates("layout_id")
    return reps


def plot_results(metrics: pd.DataFrame, pred: pd.DataFrame, reps: pd.DataFrame) -> None:
    configure_style()
    fig = plt.figure(figsize=(7.0, 5.6), dpi=300)
    gs = fig.add_gridspec(2, 2, hspace=0.38, wspace=0.34)
    ax_a = fig.add_subplot(gs[0, 0])
    ax_b = fig.add_subplot(gs[0, 1])
    ax_c = fig.add_subplot(gs[1, :])

    test = metrics[metrics["split"].eq("test")]
    x = np.arange(len(test))
    ax_a.bar(x, test["RMSE"], color="#7DAA92", edgecolor="white", linewidth=0.5)
    ax_a.set_xticks(x)
    ax_a.set_xticklabels(test["target_label"], rotation=25, ha="right")
    ax_a.set_ylabel("Test RMSE (percentage points)")
    ax_a.set_title("CoA surrogate accuracy")
    ax_a.grid(axis="y")
    ax_a.text(-0.18, 1.04, "a", transform=ax_a.transAxes, fontweight="bold", fontsize=11)

    scatter = ax_b.scatter(
        pred["pred_annual_total_hvac_kwh_pct_change"],
        pred["pred_peak_cooling_kw_pct_change"],
        c=pred["pred_annual_heating_kwh_pct_change"],
        s=18 + pred["N_tree"].astype(float) * 2.0,
        cmap=plt.matplotlib.colors.LinearSegmentedColormap.from_list("soft_heat", ["#6A8BB8", "#D8C67A", "#B9828A"]),
        alpha=0.78,
        edgecolors="white",
        linewidths=0.25,
    )
    p = pred[pred["is_pareto"]]
    ax_b.scatter(p["pred_annual_total_hvac_kwh_pct_change"], p["pred_peak_cooling_kw_pct_change"], s=28, facecolors="none", edgecolors="#222222", linewidths=0.55)
    ax_b.set_xlabel("Predicted total-HVAC change (%)")
    ax_b.set_ylabel("Predicted peak-cooling change (%)")
    ax_b.set_title("CoA predicted Pareto candidates")
    ax_b.grid(True)
    cbar = fig.colorbar(scatter, ax=ax_b, fraction=0.055, pad=0.02)
    cbar.set_label("Heating change (%)")
    ax_b.text(-0.18, 1.04, "b", transform=ax_b.transAxes, fontweight="bold", fontsize=11)

    y = np.arange(len(reps))
    ax_c.barh(y, -reps["pred_annual_total_hvac_kwh_pct_change"], color="#7DAA92", height=0.55, label="Total HVAC")
    ax_c.barh(y, -reps["pred_peak_cooling_kw_pct_change"], color="#6A8BB8", height=0.25, label="Peak cooling")
    ax_c.set_yticks(y)
    ax_c.set_yticklabels([f"{r.representative_type}: {r.layout_id}, N={int(r.N_tree)}" for r in reps.itertuples()], fontsize=7.1)
    ax_c.invert_yaxis()
    ax_c.set_xlabel("Predicted reduction (%)")
    ax_c.set_title("Representative layouts selected for EnergyPlus verification")
    ax_c.legend(loc="lower right", frameon=False)
    ax_c.grid(axis="x")
    ax_c.text(-0.08, 1.04, "c", transform=ax_c.transAxes, fontweight="bold", fontsize=11)

    FIG_PATH.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG_PATH, dpi=450, bbox_inches="tight")
    fig.savefig(FIG_PATH.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(FIG_PATH.with_suffix(".svg"), bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    layouts = pd.read_csv(LAYOUTS_CSV)
    results = pd.read_csv(RESULTS_CSV)
    train_base = layouts.merge(results.drop(columns=["layout_name", "sample_type", "N_tree", "orientation_pattern", "distance_pattern"], errors="ignore"), on="layout_id", how="left")
    train_features = build_raytrace_features(layouts)
    train_features.to_csv(FEATURES_CSV, index=False, encoding="utf-8-sig")
    train_df = train_base.merge(train_features.drop(columns=["layout_name", "sample_type", "N_tree"], errors="ignore"), on="layout_id", how="left")
    for col in numeric_feature_columns(train_df):
        train_df[col] = pd.to_numeric(train_df[col], errors="coerce").fillna(0.0)
    models, metrics = train_surrogate(train_df)

    candidates = prep.load_candidates()
    pool = generate_candidate_pool(candidates)
    pool.to_csv(POOL_CSV, index=False, encoding="utf-8-sig")
    pool_features = build_raytrace_features(pool)
    pool_features.to_csv(POOL_FEATURES_CSV, index=False, encoding="utf-8-sig")
    pred = predict_pool(pool, pool_features, models)
    pred.to_csv(PREDICTIONS_CSV, index=False, encoding="utf-8-sig")
    pred[pred["is_pareto"]].to_csv(PARETO_CSV, index=False, encoding="utf-8-sig")
    reps = choose_representatives(pred)
    reps.to_csv(REPRESENTATIVES_CSV, index=False, encoding="utf-8-sig")
    plot_results(metrics, pred, reps)
    print(FEATURES_CSV)
    print(METRICS_CSV)
    print(PREDICTIONS_CSV)
    print(REPRESENTATIVES_CSV)
    print(FIG_PATH)


if __name__ == "__main__":
    main()
