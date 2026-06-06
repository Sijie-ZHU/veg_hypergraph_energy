"""Explain the final M7 surrogate and its optimized layouts.

This script builds paper-facing explanation artifacts for the final M7 model:

1. grouped permutation importance by physical feature groups;
2. facade-level and zone-level mechanism importance;
3. EnergyPlus floor/facade zone response summaries;
4. leave-one-tree-out marginal contributions for key optimized layouts;
5. tree-count marginal return summaries.

Outputs:
- outputs/tables/m7_feature_group_importance.csv
- outputs/tables/m7_facade_mechanism_importance.csv
- outputs/tables/m7_zone_mechanism_importance.csv
- outputs/tables/m7_floor_facade_zone_response.csv
- outputs/tables/m7_tree_count_marginal_returns.csv
- outputs/tables/m7_key_layout_tree_marginal_contributions.csv
- outputs/figures/nature_m7_mechanism_explanation.png/pdf/svg/tiff
- outputs/figures/nature_m7_optimization_explanation.png/pdf/svg/tiff
- outputs/reports/m7_mechanism_explanation_summary.md
"""

from __future__ import annotations

import importlib.util
import sys
from collections import OrderedDict
from pathlib import Path

import joblib
import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import mean_squared_error


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
DATA_DIR = PROJECT_ROOT / "data"
TABLE_DIR = PROJECT_ROOT / "outputs" / "tables"
FIG_DIR = PROJECT_ROOT / "outputs" / "figures"
REPORT_DIR = PROJECT_ROOT / "outputs" / "reports"
MODEL_DIR = PROJECT_ROOT / "outputs" / "models"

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
TARGET_ORDER = ["Cooling", "Heating", "Total HVAC", "Peak cooling"]
FACADE_ORDER = ["West", "South", "East", "North"]
ZONE_ORDER = ["west", "south", "east", "north"]
ZONE_LABELS = {"west": "West zone", "south": "South zone", "east": "East zone", "north": "North zone"}
FEATURE_GROUP_ORDER = [
    "Layout descriptors",
    "Whole building window solar blocking indices",
    "Facade window solar blocking indices",
    "Zone linked window solar blocking indices",
]
FEATURE_GROUP_DISPLAY = {
    "Layout descriptors": "Layout\ndescriptors",
    "Whole building window solar blocking indices": "Whole building\nwindow solar blocking",
    "Facade window solar blocking indices": "Facade window\nsolar blocking",
    "Zone linked window solar blocking indices": "Zone linked\nwindow solar blocking",
}
ABLATION_ORDER = ["A0", "A1", "A2", "A3", "A4", "A5"]
ABLATION_DISPLAY = {
    "A0": "Tree-layout\ndescriptors only",
    "A1": "+ Annual\nwindow shading",
    "A2": "+ Cooling and\npeak-hour shading",
    "A3": "+ Heating\nsolar-loss shading",
    "A4": "+ Facade and\nzone links",
    "A5": "+ Transition-\nperiod shading",
}
TIME_GROUP_ORDER = [
    "Annual occupied",
    "Cooling occupied",
    "Heating occupied",
    "Transition occupied",
    "Peak cooling top 5%",
    "Winter south solar top 30%",
]
TIME_GROUP_PATTERNS = OrderedDict(
    [
        ("Annual occupied", "annual_occupied_solar"),
        ("Cooling occupied", "cooling_occupied_solar"),
        ("Heating occupied", "heating_occupied_solar"),
        ("Transition occupied", "transition_occupied_solar"),
        ("Peak cooling top 5%", "peak_cooling_top5"),
        ("Winter south solar top 30%", "heating_solar_south_top30"),
    ]
)

COLORS = {
    "blue": "#6A8BB8",
    "green": "#70A88F",
    "gold": "#D8C67A",
    "red": "#B9828A",
    "purple": "#9B8AB5",
    "orange": "#C99A59",
    "teal": "#73AAA5",
    "gray": "#9AA3AD",
    "light_gray": "#CFD4D9",
    "dark": "#222222",
    "grid": "#E9E9E9",
}
N_COLORS = {4: "#6A8BB8", 8: "#70A88F", 12: "#D8C67A", 16: "#B9828A"}
FACADE_COLORS = {
    "South": "#6A8BB8",
    "East": "#70A88F",
    "West": "#B9828A",
    "North": "#9B8AB5",
    "Corner": "#C99A59",
}


def soft_importance_cmap():
    return mpl.colors.LinearSegmentedColormap.from_list(
        "soft_importance_green",
        ["#F8FBF6", "#E1F0DD", "#B9DDB5", "#76B67A", "#3B8D59", "#155F3F"],
    )


def soft_response_cmap():
    return mpl.colors.LinearSegmentedColormap.from_list(
        "soft_response_green",
        ["#F8FBF6", "#E1F0DD", "#B9DDB5", "#76B67A", "#3B8D59", "#155F3F"],
    )


def load_module(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot import {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


m7_mod = load_module(SRC_DIR / "58_train_current_m7_annual_smoothed_raytrace.py", "m7_explain_train_helpers")
opt_mod = load_module(SRC_DIR / "66_generate_final_m7_optimization_candidates.py", "m7_explain_optimization_helpers")
layout_mod = opt_mod.layout_mod


def configure_style() -> None:
    mpl.rcParams.update(
        {
            "figure.dpi": 300,
            "savefig.dpi": 300,
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "DejaVu Sans", "Liberation Sans"],
            "svg.fonttype": "none",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "font.size": 8.5,
            "axes.titlesize": 10.5,
            "axes.labelsize": 9.2,
            "xtick.labelsize": 8.5,
            "ytick.labelsize": 8.5,
            "legend.fontsize": 8.2,
            "axes.linewidth": 0.8,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "xtick.major.width": 0.8,
            "ytick.major.width": 0.8,
            "xtick.major.size": 3.0,
            "ytick.major.size": 3.0,
        }
    )


def save_figure(fig: plt.Figure, name: str) -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    for ext in ["png", "pdf", "svg"]:
        fig.savefig(FIG_DIR / f"{name}.{ext}", bbox_inches="tight")
    fig.savefig(FIG_DIR / f"{name}.tiff", dpi=600, bbox_inches="tight")


def panel_label(ax: plt.Axes, label: str, x: float = -0.13, y: float = 1.08) -> None:
    ax.text(
        x,
        y,
        label,
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=15,
        fontweight="bold",
        color="black",
    )


def target_slug(target: str) -> str:
    return target.replace("_pct_change", "").replace("_kwh", "").replace("_kw", "")


def read_m7_data() -> tuple[pd.DataFrame, list[str], list[str]]:
    df = m7_mod.read_data()
    numeric, categorical = m7_mod.m7_feature_columns(df)
    for col in numeric:
        df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0.0)
    for col in categorical:
        df[col] = df[col].fillna("none").astype(str)
    return df, numeric, categorical


def feature_groups(numeric: list[str], categorical: list[str]) -> OrderedDict[str, list[str]]:
    annual_total = [c for c in numeric if c.startswith("annual_smooth_") and "_total_" in c]
    annual_zone = [c for c in numeric if c.startswith("annual_smooth_") and "_zone_" in c]
    annual_facade = [
        c
        for c in numeric
        if c.startswith("annual_smooth_") and "_zone_" not in c and "_total_" not in c
    ]
    heating_top30 = [c for c in numeric if c.startswith("heating_solar_count_raytrace_")]
    heating_total = [c for c in heating_top30 if "_total_" in c]
    heating_zone = [c for c in heating_top30 if "_zone_" in c]
    heating_facade = [c for c in heating_top30 if "_total_" not in c and "_zone_" not in c]
    building_shading = annual_total + heating_total
    facade_shading = annual_facade + heating_facade
    zone_shading = annual_zone + heating_zone
    raytrace_features = set(building_shading + facade_shading + zone_shading)
    geometry = [
        c
        for c in numeric + categorical
        if c not in raytrace_features
    ]
    return OrderedDict(
        [
            ("Layout descriptors", geometry),
            ("Whole building window solar blocking indices", building_shading),
            ("Facade window solar blocking indices", facade_shading),
            ("Zone linked window solar blocking indices", zone_shading),
        ]
    )


def grouped_permutation_importance(
    df: pd.DataFrame,
    numeric: list[str],
    categorical: list[str],
    groups: OrderedDict[str, list[str]],
    repeats: int = 24,
    seed: int = 20260529,
) -> tuple[pd.DataFrame, dict[str, object], pd.Index]:
    random_df = df[df["sample_type"].eq("random_stratified")].copy()
    train_idx, _, test_idx = m7_mod.sur.stratified_random_split(random_df)
    features = numeric + categorical
    rng = np.random.default_rng(seed)

    rows: list[dict[str, object]] = []
    fitted_models: dict[str, object] = {}
    for target in TARGETS:
        model = m7_mod.sur.make_model(numeric, categorical)
        model.fit(df.loc[train_idx, features], df.loc[train_idx, target])
        fitted_models[target] = model
        y_true = df.loc[test_idx, target].to_numpy(dtype=float)
        base_pred = model.predict(df.loc[test_idx, features])
        base_rmse = mean_squared_error(y_true, base_pred) ** 0.5
        for group, cols in groups.items():
            cols = [c for c in cols if c in features]
            deltas = []
            if not cols:
                deltas = [0.0] * repeats
            else:
                for _ in range(repeats):
                    x_perm = df.loc[test_idx, features].copy()
                    perm = rng.permutation(len(x_perm))
                    x_perm.loc[:, cols] = x_perm.loc[:, cols].iloc[perm].to_numpy()
                    pred = model.predict(x_perm)
                    rmse = mean_squared_error(y_true, pred) ** 0.5
                    deltas.append(max(0.0, rmse - base_rmse))
            rows.append(
                {
                    "target": target,
                    "target_label": TARGET_LABELS[target],
                    "feature_group": group,
                    "n_features": len(cols),
                    "baseline_rmse": base_rmse,
                    "delta_rmse_mean": float(np.mean(deltas)),
                    "delta_rmse_std": float(np.std(deltas, ddof=1)) if len(deltas) > 1 else 0.0,
                }
            )

    out = pd.DataFrame(rows)
    out["normalized_importance"] = out.groupby("target_label")["delta_rmse_mean"].transform(
        lambda s: s / s.max() if s.max() > 0 else 0.0
    )
    return out, fitted_models, test_idx


def incremental_feature_block_ablation(
    df: pd.DataFrame,
    numeric: list[str],
    categorical: list[str],
) -> pd.DataFrame:
    random_df = df[df["sample_type"].eq("random_stratified")].copy()
    train_idx, _, test_idx = m7_mod.sur.stratified_random_split(random_df)

    annual = [c for c in numeric if c.startswith("annual_smooth_")]
    heating = [c for c in numeric if c.startswith("heating_solar_count_raytrace_")]
    raytrace = set(annual + heating)
    geometry_numeric = [c for c in numeric if c not in raytrace]
    geometry_categorical = list(categorical)

    annual_total = [c for c in annual if "_total_annual_occupied_solar" in c]
    cooling_peak_total = [
        c
        for c in annual
        if "_total_cooling_occupied_solar" in c or "_total_peak_cooling_top5" in c
    ]
    heating_total = [
        c
        for c in annual
        if "_total_heating_occupied_solar" in c
    ] + [c for c in heating if "_total_" in c]
    spatial_delivery = [
        c
        for c in annual + heating
        if "_total_" not in c and "transition_occupied_solar" not in c
    ]

    block_sets: OrderedDict[str, tuple[str, list[str], list[str]]] = OrderedDict()
    a0_num = list(dict.fromkeys(geometry_numeric))
    a0_cat = geometry_categorical
    a1_num = list(dict.fromkeys(a0_num + annual_total))
    a2_num = list(dict.fromkeys(a1_num + cooling_peak_total))
    a3_num = list(dict.fromkeys(a2_num + heating_total))
    a4_num = list(dict.fromkeys(a3_num + spatial_delivery))
    a5_num = list(dict.fromkeys(numeric))
    block_sets["A0"] = ("Layout geometry only", a0_num, a0_cat)
    block_sets["A1"] = ("A0 + annual cumulative shading", a1_num, a0_cat)
    block_sets["A2"] = ("A1 + cooling/peak shading pathway", a2_num, a0_cat)
    block_sets["A3"] = ("A2 + heating penalty pathway", a3_num, a0_cat)
    block_sets["A4"] = ("A3 + facade/zone spatial delivery", a4_num, a0_cat)
    block_sets["A5"] = ("Full M7", a5_num, a0_cat)

    rows: list[dict[str, object]] = []
    for block_id, (block_label, num_cols, cat_cols) in block_sets.items():
        features = num_cols + cat_cols
        for target in TARGETS:
            model = m7_mod.sur.make_model(num_cols, cat_cols)
            model.fit(df.loc[train_idx, features], df.loc[train_idx, target])
            y_true = df.loc[test_idx, target].to_numpy(dtype=float)
            pred = model.predict(df.loc[test_idx, features])
            rmse = mean_squared_error(y_true, pred) ** 0.5
            rows.append(
                {
                    "feature_block": block_id,
                    "feature_block_label": block_label,
                    "target": target,
                    "target_label": TARGET_LABELS[target],
                    "n_numeric_features": len(num_cols),
                    "n_categorical_features": len(cat_cols),
                    "RMSE": float(rmse),
                }
            )

    out = pd.DataFrame(rows)
    a0 = out[out["feature_block"].eq("A0")][["target_label", "RMSE"]].rename(columns={"RMSE": "A0_RMSE"})
    out = out.merge(a0, on="target_label", how="left")
    out["normalized_rmse"] = out["RMSE"] / out["A0_RMSE"]
    return out


def columns_by_facade(features: list[str]) -> OrderedDict[str, list[str]]:
    out: OrderedDict[str, list[str]] = OrderedDict()
    for facade in FACADE_ORDER:
        low = facade.lower()
        out[facade] = [
            c
            for c in features
            if (
                (c.startswith("annual_smooth_") or c.startswith("heating_solar_count_raytrace_"))
                and f"_{low}_" in c
                and "_total_" not in c
                and "_zone_" not in c
            )
        ]
    return out


def columns_by_time_group(features: list[str]) -> OrderedDict[str, list[str]]:
    out: OrderedDict[str, list[str]] = OrderedDict()
    for label, pattern in TIME_GROUP_PATTERNS.items():
        out[label] = [
            c
            for c in features
            if (
                (c.startswith("annual_smooth_") or c.startswith("heating_solar_count_raytrace_"))
                and pattern in c
                and "_zone_" not in c
            )
        ]
    return out


def columns_by_zone(features: list[str]) -> OrderedDict[str, list[str]]:
    out: OrderedDict[str, list[str]] = OrderedDict()
    for zone in ZONE_ORDER:
        out[ZONE_LABELS[zone]] = [
            c
            for c in features
            if (
                (c.startswith("annual_smooth_") or c.startswith("heating_solar_count_raytrace_"))
                and (
                    f"_zone_abs_{zone}_" in c
                    or f"_zone_available_{zone}_" in c
                    or f"_zone_ratio_{zone}_" in c
                )
            )
        ]
    return out


def grouped_importance_from_models(
    df: pd.DataFrame,
    features: list[str],
    group_cols: OrderedDict[str, list[str]],
    models: dict[str, object],
    test_idx: pd.Index,
    repeats: int = 24,
    seed: int = 20260530,
) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows: list[dict[str, object]] = []
    for target, model in models.items():
        y_true = df.loc[test_idx, target].to_numpy(dtype=float)
        base_pred = model.predict(df.loc[test_idx, features])
        base_rmse = mean_squared_error(y_true, base_pred) ** 0.5
        for group, cols in group_cols.items():
            cols = [c for c in cols if c in features]
            deltas = []
            if not cols:
                deltas = [0.0] * repeats
            else:
                for _ in range(repeats):
                    x_perm = df.loc[test_idx, features].copy()
                    perm = rng.permutation(len(x_perm))
                    x_perm.loc[:, cols] = x_perm.loc[:, cols].iloc[perm].to_numpy()
                    pred = model.predict(x_perm)
                    rmse = mean_squared_error(y_true, pred) ** 0.5
                    deltas.append(max(0.0, rmse - base_rmse))
            rows.append(
                {
                    "target": target,
                    "target_label": TARGET_LABELS[target],
                    "group": group,
                    "n_features": len(cols),
                    "baseline_rmse": base_rmse,
                    "delta_rmse_mean": float(np.mean(deltas)),
                    "delta_rmse_std": float(np.std(deltas, ddof=1)) if len(deltas) > 1 else 0.0,
                }
            )
    out = pd.DataFrame(rows)
    out["normalized_importance"] = out.groupby("target_label")["delta_rmse_mean"].transform(
        lambda s: s / s.max() if s.max() > 0 else 0.0
    )
    return out


def zone_name_parts(zone: str) -> tuple[str, str]:
    z = zone.upper()
    if z.startswith("CORE"):
        floor = "Bottom" if "BOTTOM" in z else "Middle" if "MID" in z else "Top"
        return floor, "Core"
    floor = "Bottom" if "_BOT_" in z else "Middle" if "_MID_" in z else "Top"
    if "ZN_1" in z:
        facade = "South"
    elif "ZN_2" in z:
        facade = "East"
    elif "ZN_3" in z:
        facade = "North"
    elif "ZN_4" in z:
        facade = "West"
    else:
        facade = "Unknown"
    return floor, facade


def floor_facade_zone_response() -> pd.DataFrame:
    zone = pd.read_csv(TABLE_DIR / "eplus_zone_results_all_samples.csv")
    zone = zone[zone["sample_type"] != "baseline"].copy()
    zone[["floor", "facade"]] = zone["zone"].apply(lambda z: pd.Series(zone_name_parts(z)))
    zone["cooling_reduction"] = -zone["zone_cooling_kwh_pct_change"]
    zone["heating_penalty"] = zone["zone_heating_kwh_pct_change"]
    summary = (
        zone.groupby(["floor", "facade"], as_index=False)
        .agg(
            median_cooling_reduction_pct=("cooling_reduction", "median"),
            median_heating_penalty_pct=("heating_penalty", "median"),
            n=("layout_id", "nunique"),
        )
        .sort_values(["facade", "floor"])
    )
    return summary


def load_saved_models() -> dict[str, object]:
    models = {}
    for target in TARGETS:
        path = MODEL_DIR / f"current_m7_annual_smoothed_raytrace_{target_slug(target)}.joblib"
        payload = joblib.load(path)
        models[target] = payload["pipeline"]
    return models


def predict_with_models(frame: pd.DataFrame, models: dict[str, object], features: list[str]) -> pd.DataFrame:
    out = frame[["layout_id"]].copy()
    for target, model in models.items():
        out[f"pred_{target}"] = model.predict(frame[features])
    return out


def build_ablation_layout_rows() -> tuple[pd.DataFrame, pd.DataFrame]:
    key = pd.read_csv(TABLE_DIR / "optimization_key_verified_layouts.csv")
    metadata = pd.read_csv(TABLE_DIR / "optimization_representative_prediction_vs_eplus.csv")
    metadata = metadata.drop_duplicates("layout_id").set_index("layout_id")
    candidates = layout_mod.load_candidates()
    candidates_by_id = layout_mod.candidate_lookup(candidates)
    all_position_ids = [c.position_id for c in candidates]

    records: list[dict[str, object]] = []
    map_rows: list[dict[str, object]] = []
    for _, row in key.iterrows():
        layout_id = row["layout_id"]
        selected = [pid for pid in str(row["selected_positions"]).split(";") if pid]
        meta = metadata.loc[layout_id]
        base_record = layout_mod.make_layout_record(
            layout_id=f"{layout_id}__full",
            layout_name=f"{layout_id}_full",
            sample_type="mechanism_ablation",
            selected_ids=selected,
            all_position_ids=all_position_ids,
            candidates_by_id=candidates_by_id,
            orientation_pattern=str(meta["orientation_pattern"]),
            distance_pattern=str(meta["distance_pattern"]),
        )
        base_record["source_layout_id"] = layout_id
        base_record["short_role"] = row["short_role"]
        base_record["removed_tree_id"] = "full"
        base_record["selected_positions"] = ";".join(selected)
        records.append(base_record)
        map_rows.append(
            {
                "layout_id": base_record["layout_id"],
                "source_layout_id": layout_id,
                "short_role": row["short_role"],
                "removed_tree_id": "full",
            }
        )
        for pid in selected:
            remaining = [sid for sid in selected if sid != pid]
            rec = layout_mod.make_layout_record(
                layout_id=f"{layout_id}__minus_{pid}",
                layout_name=f"{layout_id}_minus_{pid}",
                sample_type="mechanism_ablation",
                selected_ids=remaining,
                all_position_ids=all_position_ids,
                candidates_by_id=candidates_by_id,
                orientation_pattern="none",
                distance_pattern="none",
            )
            # Hold the design family label fixed so the marginal contribution is
            # driven by changed counts/ray-tracing weights, not by a categorical
            # reclassification artifact.
            rec["orientation_pattern"] = str(meta["orientation_pattern"])
            rec["distance_pattern"] = str(meta["distance_pattern"])
            rec["source_layout_id"] = layout_id
            rec["short_role"] = row["short_role"]
            rec["removed_tree_id"] = pid
            rec["selected_positions"] = ";".join(remaining)
            records.append(rec)
            map_rows.append(
                {
                    "layout_id": rec["layout_id"],
                    "source_layout_id": layout_id,
                    "short_role": row["short_role"],
                    "removed_tree_id": pid,
                }
            )
    return pd.DataFrame(records), pd.DataFrame(map_rows)


def main_feature_delta(full: pd.Series, minus: pd.Series, prefix_kind: str) -> tuple[str, str, float]:
    if prefix_kind == "facade":
        cols = [
            c
            for c in full.index
            if (
                c.startswith("annual_smooth_overlap_raytrace_abs_")
                and "_zone_" not in c
                and "_total_" not in c
            )
            or (
                c.startswith("heating_solar_count_raytrace_abs_")
                and "_zone_" not in c
                and "_total_" not in c
                and c.endswith("_heating_solar_south_top30")
            )
        ]
        best_facade, best_time, best_value = "none", "none", 0.0
        for c in cols:
            delta = float(full.get(c, 0.0) - minus.get(c, 0.0))
            if delta <= best_value:
                continue
            parts = c.split("_")
            if c.startswith("annual_smooth"):
                # annual_smooth_overlap_raytrace_abs_{facade}_{time_group}
                facade = parts[5].title()
                time_group = "_".join(parts[6:])
            else:
                # heating_solar_count_raytrace_abs_{facade}_{time_group}
                facade = parts[5].title()
                time_group = "_".join(parts[6:])
            best_facade, best_time, best_value = facade, time_group, delta
        return best_facade, best_time, best_value

    cols = [
        c
        for c in full.index
        if (
            c.startswith("annual_smooth_overlap_raytrace_zone_abs_")
            or c.startswith("heating_solar_count_raytrace_zone_abs_")
        )
    ]
    best_zone, best_time, best_value = "none", "none", 0.0
    for c in cols:
        delta = float(full.get(c, 0.0) - minus.get(c, 0.0))
        if delta <= best_value:
            continue
        parts = c.split("_")
        if c.startswith("annual_smooth"):
            # annual_smooth_overlap_raytrace_zone_abs_{zone}_{time_group}
            zone = parts[6]
            time_group = "_".join(parts[7:])
        else:
            # heating_solar_count_raytrace_zone_abs_{zone}_{time_group}
            zone = parts[6]
            time_group = "_".join(parts[7:])
        best_zone, best_time, best_value = zone, time_group, delta
    return best_zone, best_time, best_value


def tree_marginal_contributions(numeric: list[str], categorical: list[str]) -> pd.DataFrame:
    records, _ = build_ablation_layout_rows()
    all_position_ids = [f"P{i:03d}" for i in range(1, 69)]
    frame, _, numeric_features, categorical_features = opt_mod.prepare_prediction_frame(records, all_position_ids)
    features = numeric_features + categorical_features
    models = load_saved_models()
    preds = predict_with_models(frame, models, features)
    full_by_source = frame[frame["removed_tree_id"].eq("full")].set_index("source_layout_id")
    pred_full = preds.merge(frame[["layout_id", "source_layout_id", "removed_tree_id", "short_role"]], on="layout_id")
    pred_full_idx = pred_full[pred_full["removed_tree_id"].eq("full")].set_index("source_layout_id")

    candidates = pd.read_csv(DATA_DIR / "processed" / "candidate_positions.csv").set_index("position_id")
    rows: list[dict[str, object]] = []
    feature_frame = frame.set_index("layout_id")
    pred_frame = pred_full.set_index("layout_id")
    for _, row in pred_full[pred_full["removed_tree_id"].ne("full")].iterrows():
        source = row["source_layout_id"]
        pid = row["removed_tree_id"]
        full_layout_id = f"{source}__full"
        minus_layout_id = row["layout_id"]
        full_pred = pred_full_idx.loc[source]
        pos = candidates.loc[pid]

        cooling_benefit = float(row["pred_annual_cooling_kwh_pct_change"] - full_pred["pred_annual_cooling_kwh_pct_change"])
        total_benefit = float(row["pred_annual_total_hvac_kwh_pct_change"] - full_pred["pred_annual_total_hvac_kwh_pct_change"])
        peak_benefit = float(row["pred_peak_cooling_kw_pct_change"] - full_pred["pred_peak_cooling_kw_pct_change"])
        heating_penalty = float(full_pred["pred_annual_heating_kwh_pct_change"] - row["pred_annual_heating_kwh_pct_change"])
        net_effect = total_benefit

        main_facade, main_time, main_facade_delta = main_feature_delta(
            feature_frame.loc[full_layout_id],
            feature_frame.loc[minus_layout_id],
            "facade",
        )
        main_zone, main_zone_time, main_zone_delta = main_feature_delta(
            feature_frame.loc[full_layout_id],
            feature_frame.loc[minus_layout_id],
            "zone",
        )
        rows.append(
            {
                "source_layout_id": source,
                "short_role": row["short_role"],
                "tree_id": pid,
                "tree_facade": pos["facade"],
                "distance_layer": pos["distance_layer"],
                "position_type": pos["position_type"],
                "x": float(pos["x"]),
                "y": float(pos["y"]),
                "main_contribution_facade": main_facade,
                "main_contribution_time_group": main_time,
                "main_influence_zone": main_zone,
                "main_zone_time_group": main_zone_time,
                "main_facade_weight_delta": main_facade_delta,
                "main_zone_weight_delta": main_zone_delta,
                "cooling_benefit_pct_point": cooling_benefit,
                "heating_penalty_pct_point": heating_penalty,
                "total_hvac_benefit_pct_point": total_benefit,
                "peak_cooling_benefit_pct_point": peak_benefit,
                "net_effect_pct_point": net_effect,
            }
        )
    out = pd.DataFrame(rows)
    out["rank_in_layout_by_total"] = out.groupby("source_layout_id")["total_hvac_benefit_pct_point"].rank(
        ascending=False,
        method="first",
    )
    return out.sort_values(["source_layout_id", "rank_in_layout_by_total"])


def tree_count_marginal_returns() -> pd.DataFrame:
    pool = pd.read_csv(TABLE_DIR / "optimization_candidate_pool_predictions.csv")
    rows: list[dict[str, object]] = []
    for n, group in pool.groupby("N_tree"):
        best_total = group.loc[group["pred_annual_total_hvac_kwh_pct_change"].idxmin()]
        best_peak = group.loc[group["pred_peak_cooling_kw_pct_change"].idxmin()]
        median = group.median(numeric_only=True)
        rows.append(
            {
                "N_tree": int(n),
                "best_total_layout_id": best_total["layout_id"],
                "best_total_hvac_reduction_pct": -float(best_total["pred_annual_total_hvac_kwh_pct_change"]),
                "best_total_peak_reduction_pct": -float(best_total["pred_peak_cooling_kw_pct_change"]),
                "best_total_heating_penalty_pct": float(best_total["pred_annual_heating_kwh_pct_change"]),
                "best_peak_layout_id": best_peak["layout_id"],
                "best_peak_total_hvac_reduction_pct": -float(best_peak["pred_annual_total_hvac_kwh_pct_change"]),
                "best_peak_reduction_pct": -float(best_peak["pred_peak_cooling_kw_pct_change"]),
                "best_peak_heating_penalty_pct": float(best_peak["pred_annual_heating_kwh_pct_change"]),
                "median_total_hvac_reduction_pct": -float(median["pred_annual_total_hvac_kwh_pct_change"]),
                "median_peak_reduction_pct": -float(median["pred_peak_cooling_kw_pct_change"]),
                "median_heating_penalty_pct": float(median["pred_annual_heating_kwh_pct_change"]),
            }
        )
    out = pd.DataFrame(rows).sort_values("N_tree")
    out["best_total_marginal_gain_from_previous"] = out["best_total_hvac_reduction_pct"].diff()
    out["best_total_heating_penalty_gain_from_previous"] = out["best_total_heating_penalty_pct"].diff()
    return out


def heatmap(
    ax: plt.Axes,
    data: pd.DataFrame,
    cmap: str,
    vmin: float | None = None,
    vmax: float | None = None,
    fmt: str = ".2f",
    cbar_label: str | None = None,
) -> None:
    im = ax.imshow(data.to_numpy(dtype=float), cmap=cmap, vmin=vmin, vmax=vmax, aspect="auto")
    ax.set_xticks(np.arange(data.shape[1]))
    ax.set_xticklabels(data.columns, rotation=30, ha="right")
    ax.set_yticks(np.arange(data.shape[0]))
    ax.set_yticklabels(data.index)
    for i in range(data.shape[0]):
        for j in range(data.shape[1]):
            val = data.iloc[i, j]
            threshold = (vmax if vmax is not None else np.nanmax(data.to_numpy(dtype=float))) * 0.62
            text_color = "white" if float(val) >= threshold and threshold > 0 else "#1f1f1f"
            ax.text(j, i, format(val, fmt), ha="center", va="center", fontsize=7.8, color=text_color)
    ax.tick_params(length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)
    cbar = plt.colorbar(im, ax=ax, fraction=0.046, pad=0.02)
    if cbar_label:
        cbar.set_label(cbar_label, labelpad=2)


def make_mechanism_figure(
    feature_ablation: pd.DataFrame,
    facade_imp: pd.DataFrame,
    time_imp: pd.DataFrame,
    floor_zone: pd.DataFrame,
) -> None:
    configure_style()
    fig = plt.figure(figsize=(183 / 25.4, 188 / 25.4), dpi=300)
    gs = fig.add_gridspec(2, 2, left=0.135, right=0.985, top=0.94, bottom=0.11, wspace=0.43, hspace=0.58)
    ax_a = fig.add_subplot(gs[0, 0])
    ax_b = fig.add_subplot(gs[0, 1])
    ax_c = fig.add_subplot(gs[1, 0])
    ax_d = fig.add_subplot(gs[1, 1])

    panel_label(ax_a, "a")
    ablation_pivot = (
        feature_ablation.pivot(index="feature_block", columns="target_label", values="normalized_rmse")
        .reindex(ABLATION_ORDER)[TARGET_ORDER]
    )
    vmax = max(1.05, float(np.nanmax(ablation_pivot.to_numpy(dtype=float))))
    heatmap(
        ax_a,
        ablation_pivot,
        soft_importance_cmap(),
        vmin=0,
        vmax=vmax,
        fmt=".2f",
        cbar_label="Normalized RMSE",
    )
    ax_a.set_yticklabels([ABLATION_DISPLAY.get(str(v), str(v)) for v in ablation_pivot.index])
    ax_a.set_title("Incremental feature-block ablation")

    panel_label(ax_b, "b", x=-0.22, y=1.17)
    facade_pivot = facade_imp.pivot(index="group", columns="target_label", values="normalized_importance").reindex(FACADE_ORDER)[TARGET_ORDER]
    heatmap(ax_b, facade_pivot, soft_importance_cmap(), vmin=0, vmax=1, fmt=".2f", cbar_label="Normalized delta RMSE")
    ax_b.set_title("Facade window solar blocking")

    panel_label(ax_c, "c")
    time_pivot = time_imp.pivot(index="group", columns="target_label", values="normalized_importance").reindex(TIME_GROUP_ORDER)[TARGET_ORDER]
    heatmap(ax_c, time_pivot, soft_importance_cmap(), vmin=0, vmax=1, fmt=".2f", cbar_label="Normalized delta RMSE")
    ax_c.set_title("Time group solar blocking")

    panel_label(ax_d, "d", x=-0.22, y=1.17)
    ff = floor_zone[floor_zone["facade"].isin(["South", "East", "West", "North"])].copy()
    floor_order = ["Bottom", "Middle", "Top"]
    facade_order = ["South", "East", "West", "North"]
    ff_pivot = ff.pivot(index="floor", columns="facade", values="median_cooling_reduction_pct").reindex(floor_order)[facade_order]
    heatmap(ax_d, ff_pivot, soft_response_cmap(), vmin=0, vmax=max(1.0, float(np.nanmax(ff_pivot.to_numpy()))), fmt=".2f", cbar_label="%")
    ax_d.set_title("Zone-level cooling response")

    save_figure(fig, "nature_m7_mechanism_explanation")
    plt.close(fig)


def make_optimization_figure(tree_returns: pd.DataFrame, tree_marginal: pd.DataFrame) -> None:
    configure_style()
    fig = plt.figure(figsize=(183 / 25.4, 170 / 25.4), dpi=300)
    gs = fig.add_gridspec(2, 2, left=0.09, right=0.985, top=0.91, bottom=0.12, wspace=0.42, hspace=0.55)
    ax_a = fig.add_subplot(gs[0, 0])
    ax_b = fig.add_subplot(gs[0, 1])
    ax_c = fig.add_subplot(gs[1, 0])
    ax_d = fig.add_subplot(gs[1, 1])

    panel_label(ax_a, "a")
    ax_a.plot(tree_returns["N_tree"], tree_returns["best_total_hvac_reduction_pct"], "-o", color=COLORS["dark"], label="Total-HVAC reduction")
    ax_a.plot(tree_returns["N_tree"], tree_returns["best_total_peak_reduction_pct"], "-s", color=COLORS["blue"], label="Peak-cooling reduction")
    ax_a.plot(tree_returns["N_tree"], tree_returns["best_total_heating_penalty_pct"], "-^", color=COLORS["red"], label="Heating penalty")
    ax_a.set_xticks(tree_returns["N_tree"])
    ax_a.set_xlabel("Number of trees")
    ax_a.set_ylabel("Predicted change magnitude (%)")
    ax_a.set_title("Best-total layouts by tree number")
    ax_a.grid(color=COLORS["grid"], lw=0.55)
    ax_a.legend(frameon=False, loc="upper left")

    panel_label(ax_b, "b", x=-0.07, y=1.16)
    for facade, group in tree_marginal.groupby("tree_facade"):
        color = FACADE_COLORS.get(str(facade), COLORS["gray"])
        ax_b.scatter(
            group["cooling_benefit_pct_point"],
            group["heating_penalty_pct_point"],
            s=34,
            color=color,
            alpha=0.78,
            edgecolor="white",
            linewidth=0.35,
            label=str(facade),
        )
    ax_b.axhline(0, color="#999999", lw=0.7)
    ax_b.axvline(0, color="#999999", lw=0.7)
    ax_b.set_xlabel("Cooling benefit when tree is present (pp)")
    ax_b.set_ylabel("Heating penalty when tree is present (pp)")
    ax_b.set_title("Leave-one-tree-out trade-off")
    ax_b.grid(color=COLORS["grid"], lw=0.55)
    ax_b.legend(frameon=False, ncol=2, loc="upper left", bbox_to_anchor=(0.00, 1.00), handletextpad=0.2, columnspacing=0.7)

    panel_label(ax_c, "c")
    role_short = {
        "Total optimum": "Total",
        "Peak optimum": "Peak",
        "Cost-balanced": "Cost",
        "Heating-preserving": "Heat",
        "Low-tree efficient": "Low-N",
        "Peak/tree efficient": "Peak/N",
    }
    top = tree_marginal.sort_values("total_hvac_benefit_pct_point", ascending=False).head(10).copy()
    labels = [f"{r.tree_id} ({role_short.get(r.short_role, r.short_role)})" for r in top.itertuples()]
    colors = [FACADE_COLORS.get(str(f), COLORS["gray"]) for f in top["tree_facade"]]
    y = np.arange(len(top))[::-1]
    ax_c.barh(y, top["total_hvac_benefit_pct_point"], color=colors, alpha=0.82)
    ax_c.set_yticks(y)
    ax_c.set_yticklabels(labels, fontsize=7.4)
    ax_c.set_xlabel("Total-HVAC marginal benefit (pp)")
    ax_c.set_title("Highest-value individual trees")
    ax_c.grid(axis="x", color=COLORS["grid"], lw=0.55)

    panel_label(ax_d, "d")
    comp = (
        tree_marginal.groupby(["short_role", "tree_facade"], as_index=False)
        .size()
        .pivot(index="short_role", columns="tree_facade", values="size")
        .fillna(0)
    )
    role_order = ["Total optimum", "Peak optimum", "Cost-balanced", "Heating-preserving", "Low-tree efficient", "Peak/tree efficient"]
    comp = comp.reindex(role_order).fillna(0)
    bottom = np.zeros(len(comp))
    x = np.arange(len(comp))
    for facade in ["South", "East", "West", "North", "Corner"]:
        vals = comp[facade].to_numpy() if facade in comp.columns else np.zeros(len(comp))
        ax_d.bar(x, vals, bottom=bottom, color=FACADE_COLORS.get(facade, COLORS["gray"]), label=facade, alpha=0.86)
        bottom += vals
    ax_d.set_xticks(x)
    ax_d.set_xticklabels([role_short.get(r, r) for r in comp.index], fontsize=7.6)
    ax_d.set_ylabel("Selected trees")
    ax_d.set_title("Facade composition of key layouts")
    ax_d.grid(axis="y", color=COLORS["grid"], lw=0.55)

    save_figure(fig, "nature_m7_optimization_explanation")
    plt.close(fig)


def write_summary(
    group_imp: pd.DataFrame,
    facade_imp: pd.DataFrame,
    zone_imp: pd.DataFrame,
    time_imp: pd.DataFrame,
    floor_zone: pd.DataFrame,
    tree_returns: pd.DataFrame,
    tree_marginal: pd.DataFrame,
) -> None:
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    lines = ["# M7 mechanism and optimization explanation", ""]

    lines.append("## Feature importance by aggregation level")
    for target in TARGET_ORDER:
        sub = group_imp[group_imp["target_label"].eq(target)].sort_values("delta_rmse_mean", ascending=False)
        top = sub.iloc[0]
        lines.append(f"- {target}: strongest group = {top['feature_group']} (Delta RMSE={top['delta_rmse_mean']:.4f}).")

    lines.append("")
    lines.append("## Facade mechanism")
    for target in TARGET_ORDER:
        sub = facade_imp[facade_imp["target_label"].eq(target)].sort_values("delta_rmse_mean", ascending=False)
        top = sub.iloc[0]
        lines.append(f"- {target}: strongest facade group = {top['group']} (Delta RMSE={top['delta_rmse_mean']:.4f}).")

    lines.append("")
    lines.append("## Time-group mechanism")
    for target in TARGET_ORDER:
        sub = time_imp[time_imp["target_label"].eq(target)].sort_values("delta_rmse_mean", ascending=False)
        top = sub.iloc[0]
        lines.append(f"- {target}: strongest time group = {top['group']} (Delta RMSE={top['delta_rmse_mean']:.4f}).")

    lines.append("")
    lines.append("## Tree-count marginal returns")
    for r in tree_returns.itertuples(index=False):
        lines.append(
            f"- N={r.N_tree}: best-total reduction={r.best_total_hvac_reduction_pct:.2f}%, "
            f"peak reduction={r.best_total_peak_reduction_pct:.2f}%, heating penalty={r.best_total_heating_penalty_pct:.2f}%."
        )

    top_tree = tree_marginal.sort_values("total_hvac_benefit_pct_point", ascending=False).iloc[0]
    lines.append("")
    lines.append(
        f"Top marginal tree: {top_tree.tree_id} in {top_tree.short_role}, "
        f"total-HVAC benefit={top_tree.total_hvac_benefit_pct_point:.3f} pp, "
        f"main path={top_tree.main_contribution_facade}/{top_tree.main_contribution_time_group}."
    )
    lines.append("")
    lines.append("## Files")
    for path in [
        TABLE_DIR / "m7_incremental_feature_block_ablation.csv",
        TABLE_DIR / "m7_feature_group_importance.csv",
        TABLE_DIR / "m7_facade_mechanism_importance.csv",
        TABLE_DIR / "m7_zone_mechanism_importance.csv",
        TABLE_DIR / "m7_timegroup_mechanism_importance.csv",
        TABLE_DIR / "m7_floor_facade_zone_response.csv",
        TABLE_DIR / "m7_tree_count_marginal_returns.csv",
        TABLE_DIR / "m7_key_layout_tree_marginal_contributions.csv",
        FIG_DIR / "nature_m7_mechanism_explanation.png",
        FIG_DIR / "nature_m7_optimization_explanation.png",
    ]:
        lines.append(f"- {path.relative_to(PROJECT_ROOT)}")
    (REPORT_DIR / "m7_mechanism_explanation_summary.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    TABLE_DIR.mkdir(parents=True, exist_ok=True)
    configure_style()

    df, numeric, categorical = read_m7_data()
    groups = feature_groups(numeric, categorical)
    print("Computing incremental feature-block ablation...", flush=True)
    feature_ablation = incremental_feature_block_ablation(df, numeric, categorical)
    print("Computing grouped permutation importance...", flush=True)
    group_imp, fitted_models, test_idx = grouped_permutation_importance(df, numeric, categorical, groups)
    features = numeric + categorical

    print("Computing facade, zone, and time-group mechanism importance...", flush=True)
    facade_imp = grouped_importance_from_models(df, features, columns_by_facade(features), fitted_models, test_idx)
    zone_imp = grouped_importance_from_models(df, features, columns_by_zone(features), fitted_models, test_idx)
    time_imp = grouped_importance_from_models(df, features, columns_by_time_group(features), fitted_models, test_idx)

    print("Summarizing EnergyPlus zone response...", flush=True)
    floor_zone = floor_facade_zone_response()

    print("Computing optimization marginal contributions...", flush=True)
    tree_returns = tree_count_marginal_returns()
    tree_marginal = tree_marginal_contributions(numeric, categorical)

    feature_ablation.to_csv(TABLE_DIR / "m7_incremental_feature_block_ablation.csv", index=False, encoding="utf-8-sig")
    group_imp.to_csv(TABLE_DIR / "m7_feature_group_importance.csv", index=False, encoding="utf-8-sig")
    facade_imp.to_csv(TABLE_DIR / "m7_facade_mechanism_importance.csv", index=False, encoding="utf-8-sig")
    zone_imp.to_csv(TABLE_DIR / "m7_zone_mechanism_importance.csv", index=False, encoding="utf-8-sig")
    time_imp.to_csv(TABLE_DIR / "m7_timegroup_mechanism_importance.csv", index=False, encoding="utf-8-sig")
    floor_zone.to_csv(TABLE_DIR / "m7_floor_facade_zone_response.csv", index=False, encoding="utf-8-sig")
    tree_returns.to_csv(TABLE_DIR / "m7_tree_count_marginal_returns.csv", index=False, encoding="utf-8-sig")
    tree_marginal.to_csv(TABLE_DIR / "m7_key_layout_tree_marginal_contributions.csv", index=False, encoding="utf-8-sig")

    print("Drawing explanation figures...", flush=True)
    make_mechanism_figure(feature_ablation, facade_imp, time_imp, floor_zone)
    make_optimization_figure(tree_returns, tree_marginal)
    write_summary(group_imp, facade_imp, zone_imp, time_imp, floor_zone, tree_returns, tree_marginal)
    print("Done.")


if __name__ == "__main__":
    main()
