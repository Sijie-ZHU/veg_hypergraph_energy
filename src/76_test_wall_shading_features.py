"""Test whether opaque-wall shading weights improve the current M7 surrogate.

This is a non-overwriting ablation. It builds approximate facade-level opaque
wall shading features from the same representative ray-tracing time groups used
by the current M7 model, then compares fixed-split predictive performance for:

- current M7
- current M7 + wall shading weights
- current M7 without zone shading weights
- current M7 without zone shading weights + wall shading weights

The wall weights are a proxy for absorbed beam solar on opaque exterior walls.
They are not used to replace the EnergyPlus simulations.
"""

from __future__ import annotations

import importlib.util
import sys
from dataclasses import dataclass
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
DATA_DIR = PROJECT_ROOT / "data"
TABLE_DIR = PROJECT_ROOT / "outputs" / "tables"
FIG_DIR = PROJECT_ROOT / "outputs" / "figures"
REPORT_DIR = PROJECT_ROOT / "outputs" / "reports"

CANDIDATES_CSV = DATA_DIR / "processed" / "candidate_positions.csv"
LAYOUTS_CSV = DATA_DIR / "processed" / "layout_samples.csv"
WALL_FEATURES_CSV = DATA_DIR / "raytrace_hypergraph" / "layout_wall_shading_raytrace_summary.csv"

WALL_ABSORPTANCE = 0.60
WALL_SAMPLES_U = 10
WALL_SAMPLES_V = 6
FACADES = ["South", "East", "West", "North"]
OBJECTIVES = [
    "annual_total_hvac_kwh_pct_change",
    "peak_cooling_kw_pct_change",
    "annual_heating_kwh_pct_change",
]


def load_module(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot import module from {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


m7 = load_module(SRC_DIR / "58_train_current_m7_annual_smoothed_raytrace.py", "wall_test_current_m7")
annual = load_module(SRC_DIR / "52_build_annual_smoothed_raytrace_features.py", "wall_test_annual_raytrace")
heating_count = load_module(SRC_DIR / "61_build_heating_solar_selected_count_raytrace_features.py", "wall_test_heating_count")
ray = annual.ray
viz = ray.viz


@dataclass(frozen=True)
class WallSample:
    point: np.ndarray
    area_weight: float
    beam_absorbed_weight: float
    facade: str
    surface_name: str
    zone: str


def coordinate_u(point: np.ndarray, facade: str) -> float:
    if facade in {"South", "North"}:
        return float(point[0])
    return float(point[1])


def window_uv_bounds(window: viz.Surface, facade: str) -> tuple[float, float, float, float]:
    vertices = np.array(window.vertices, dtype=float)
    if facade in {"South", "North"}:
        u_values = vertices[:, 0]
    else:
        u_values = vertices[:, 1]
    z_values = vertices[:, 2]
    return float(u_values.min()), float(u_values.max()), float(z_values.min()), float(z_values.max())


def point_inside_any_window(point: np.ndarray, facade: str, windows: list[viz.Surface]) -> bool:
    u = coordinate_u(point, facade)
    z = float(point[2])
    for window in windows:
        u_min, u_max, z_min, z_max = window_uv_bounds(window, facade)
        if u_min <= u <= u_max and z_min <= z <= z_max:
            return True
    return False


def sample_wall(surface: viz.Surface, windows: list[viz.Surface], sun_vector: np.ndarray) -> list[WallSample]:
    facade = viz.surface_orientation_from_name(surface.name)
    if facade not in FACADES:
        return []
    incidence = max(0.0, float(np.dot(sun_vector, ray.orientation_normal(facade))))
    if incidence <= 0.0:
        return []

    vertices = np.array(surface.vertices, dtype=float)
    x_min, y_min, z_min = vertices.min(axis=0)
    x_max, y_max, z_max = vertices.max(axis=0)
    n_grid = WALL_SAMPLES_U * WALL_SAMPLES_V
    area_weight = surface.area / n_grid
    beam_absorbed = area_weight * incidence * WALL_ABSORPTANCE
    samples: list[WallSample] = []
    for i in range(WALL_SAMPLES_U):
        u = (i + 0.5) / WALL_SAMPLES_U
        for j in range(WALL_SAMPLES_V):
            v = (j + 0.5) / WALL_SAMPLES_V
            if facade in {"South", "North"}:
                point = np.array([x_min + u * (x_max - x_min), y_min, z_min + v * (z_max - z_min)], dtype=float)
            elif facade in {"East", "West"}:
                point = np.array([x_min, y_min + u * (y_max - y_min), z_min + v * (z_max - z_min)], dtype=float)
            else:
                point = vertices.mean(axis=0)
            if point_inside_any_window(point, facade, windows):
                continue
            samples.append(
                WallSample(
                    point=point,
                    area_weight=area_weight,
                    beam_absorbed_weight=beam_absorbed,
                    facade=facade,
                    surface_name=surface.name,
                    zone=surface.zone,
                )
            )
    return samples


def wall_samples_by_time(sun_vector: np.ndarray) -> list[WallSample]:
    objects = viz.parse_idf(ray.IDF_PATH)
    building_surfaces, fenestration_surfaces = viz.parse_surfaces(objects)
    windows_by_parent: dict[str, list[viz.Surface]] = {}
    for window in fenestration_surfaces:
        if window.surface_type.lower() != "window":
            continue
        windows_by_parent.setdefault(window.parent, []).append(window)

    samples: list[WallSample] = []
    for surface in building_surfaces:
        if surface.surface_type.strip().lower() != "wall":
            continue
        if surface.outside_boundary.strip().lower() != "outdoors":
            continue
        facade = viz.surface_orientation_from_name(surface.name)
        if facade not in FACADES:
            continue
        samples.extend(sample_wall(surface, windows_by_parent.get(surface.name, []), sun_vector))
    return samples


def wall_feature_columns(prefix: str, time_groups: list[str]) -> list[str]:
    cols: list[str] = []
    for group in time_groups:
        cols.extend(
            [
                f"{prefix}_abs_total_{group}",
                f"{prefix}_available_total_{group}",
                f"{prefix}_ratio_total_{group}",
            ]
        )
        for facade in FACADES:
            f = facade.lower()
            cols.extend(
                [
                    f"{prefix}_abs_{f}_{group}",
                    f"{prefix}_available_{f}_{group}",
                    f"{prefix}_ratio_{f}_{group}",
                ]
            )
    return cols


def precompute_wall_geometry(entries, candidates) -> dict[object, dict[str, object]]:
    unique_times = sorted({entry.representative_time for entry in entries})
    cache: dict[object, dict[str, object]] = {}
    for index, local_time in enumerate(unique_times, start=1):
        sun_vector, altitude, _ = ray.solar_vector_enu(local_time)
        samples = wall_samples_by_time(sun_vector)
        n_samples = len(samples)
        hit_trees = np.zeros((n_samples, len(candidates)), dtype=np.int8)
        for c_idx, candidate in enumerate(candidates):
            for s_idx, sample in enumerate(samples):
                if ray.crossed_ellipse_intersections(sample.point, sun_vector, candidate) > 0:
                    hit_trees[s_idx, c_idx] = 1
        cache[local_time] = {
            "hit_trees": hit_trees,
            "beam_absorbed": np.array([sample.beam_absorbed_weight for sample in samples], dtype=np.float64),
            "facades": np.array([sample.facade for sample in samples], dtype=object),
            "altitude": altitude,
            "n_samples": n_samples,
        }
        if index % 12 == 0 or index == len(unique_times):
            print(f"Precomputed wall ray geometry: {index}/{len(unique_times)} times", flush=True)
    return cache


def accumulate_wall_features(layouts: pd.DataFrame, entries, candidates, prefix: str, time_groups: list[str]) -> pd.DataFrame:
    position_ids = [candidate.position_id for candidate in candidates]
    z_matrix = layouts[[f"z_{pid}" for pid in position_ids]].to_numpy(dtype=np.float32)
    cols = wall_feature_columns(prefix, time_groups)
    values = {col: np.zeros(len(layouts), dtype=np.float64) for col in cols}
    cache = precompute_wall_geometry(entries, candidates)

    for entry in entries:
        if entry.time_group not in time_groups:
            continue
        geom = cache[entry.representative_time]
        hit_trees = geom["hit_trees"].astype(np.float32)
        if hit_trees.shape[0] == 0:
            continue
        total_hit_trees = hit_trees @ z_matrix.T
        blocked = 1.0 - np.power(entry.tree_transmittance, total_hit_trees, dtype=np.float64)
        beam_absorbed = geom["beam_absorbed"]
        weight = float(getattr(entry, "actual_hour_count", getattr(entry, "hour_count", 1)))
        blocked_weight = blocked * beam_absorbed[:, None] * weight
        available_weight = beam_absorbed[:, None] * weight
        group = entry.time_group

        values[f"{prefix}_abs_total_{group}"] += blocked_weight.sum(axis=0)
        values[f"{prefix}_available_total_{group}"] += available_weight.sum(axis=0)

        facades = geom["facades"]
        for facade in FACADES:
            if prefix.startswith("wall_heating_solar_count") and "south" in group and facade != "South":
                continue
            mask = facades == facade
            if mask.any():
                f = facade.lower()
                values[f"{prefix}_abs_{f}_{group}"] += blocked_weight[mask, :].sum(axis=0)
                values[f"{prefix}_available_{f}_{group}"] += available_weight[mask, :].sum(axis=0)

    for group in time_groups:
        total_abs = values[f"{prefix}_abs_total_{group}"]
        total_available = values[f"{prefix}_available_total_{group}"]
        values[f"{prefix}_ratio_total_{group}"] = np.divide(
            total_abs,
            total_available,
            out=np.zeros_like(total_abs),
            where=total_available > 0,
        )
        for facade in FACADES:
            f = facade.lower()
            abs_col = f"{prefix}_abs_{f}_{group}"
            avail_col = f"{prefix}_available_{f}_{group}"
            ratio_col = f"{prefix}_ratio_{f}_{group}"
            values[ratio_col] = np.divide(values[abs_col], values[avail_col], out=np.zeros_like(values[abs_col]), where=values[avail_col] > 0)

    return pd.DataFrame(values)


def build_wall_features_for_simulated_layouts(df: pd.DataFrame) -> pd.DataFrame:
    layouts_all = pd.read_csv(LAYOUTS_CSV)
    layouts = layouts_all[layouts_all["layout_id"].isin(df["layout_id"])].copy()
    layouts = layouts.set_index("layout_id").loc[df["layout_id"]].reset_index()
    candidates = ray.trees.load_candidates(CANDIDATES_CSV)

    annual_entries = annual.make_time_entries()
    annual_features = accumulate_wall_features(
        layouts,
        annual_entries,
        candidates,
        "wall_shading",
        annual.TIME_GROUPS,
    )

    heating_entries, _ = heating_count.src.make_time_entries()
    heating_entries = [entry for entry in heating_entries if entry.time_group == "heating_solar_south_top30"]
    heating_features = accumulate_wall_features(
        layouts,
        heating_entries,
        candidates,
        "wall_heating_solar_count",
        ["heating_solar_south_top30"],
    )

    feature_df = pd.concat(
        [
            layouts[["layout_id", "layout_name", "sample_type", "N_tree"]].reset_index(drop=True),
            annual_features,
            heating_features,
        ],
        axis=1,
    )
    return feature_df


def evaluate(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    return {
        "MAE": float(mean_absolute_error(y_true, y_pred)),
        "RMSE": float(mean_squared_error(y_true, y_pred) ** 0.5),
        "R2": float(r2_score(y_true, y_pred)),
        "Top10Overlap": float(m7.sur.topk_overlap(y_true, y_pred, k=10)),
    }


def pareto_mask(values: np.ndarray) -> np.ndarray:
    keep = np.ones(values.shape[0], dtype=bool)
    for i in range(values.shape[0]):
        dominated = np.all(values <= values[i], axis=1) & np.any(values < values[i], axis=1)
        dominated[i] = False
        keep[i] = not np.any(dominated)
    return keep


def without_zone_features(cols: list[str]) -> list[str]:
    return [
        col
        for col in cols
        if not (
            (col.startswith("annual_smooth_") and "_zone_" in col)
            or (col.startswith("heating_solar_count_raytrace_") and "_zone_" in col)
        )
    ]


def train_variant(df: pd.DataFrame, numeric_features: list[str], categorical_features: list[str], model_id: str, model_name: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    random_df = df[df["sample_type"].eq("random_stratified")].copy()
    typical_idx = df[df["sample_type"].eq("typical")].index
    train_idx, val_idx, test_idx = m7.sur.stratified_random_split(random_df)
    features = numeric_features + categorical_features

    metrics_rows: list[dict[str, object]] = []
    objective_predictions: list[np.ndarray] = []
    for target in m7.sur.TARGETS:
        model = m7.sur.make_model(numeric_features, categorical_features)
        model.fit(df.loc[train_idx, features], df.loc[train_idx, target])
        for split_name, split_idx in [("validation", val_idx), ("test", test_idx), ("typical_external", typical_idx)]:
            y_true = df.loc[split_idx, target].to_numpy(dtype=float)
            y_pred = model.predict(df.loc[split_idx, features])
            if split_name == "test" and target in OBJECTIVES:
                objective_predictions.append(y_pred)
            metrics_rows.append(
                {
                    "model_id": model_id,
                    "model": model_name,
                    "target": target,
                    "target_label": m7.sur.TARGET_LABELS[target],
                    "split": split_name,
                    "n_samples": len(split_idx),
                    "n_numeric_features": len(numeric_features),
                    "n_categorical_features": len(categorical_features),
                    **evaluate(y_true, y_pred),
                }
            )

    true_values = df.loc[test_idx, OBJECTIVES].to_numpy(dtype=float)
    pred_values = np.column_stack(objective_predictions)
    true_ids = set(df.loc[test_idx[pareto_mask(true_values)], "layout_id"])
    pred_ids = set(df.loc[test_idx[pareto_mask(pred_values)], "layout_id"])
    intersection = len(true_ids & pred_ids)
    precision = intersection / len(pred_ids) if pred_ids else np.nan
    recall = intersection / len(true_ids) if true_ids else np.nan
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else np.nan
    pareto = pd.DataFrame(
        [
            {
                "model_id": model_id,
                "model": model_name,
                "split": "test",
                "n_true_pareto": len(true_ids),
                "n_pred_pareto": len(pred_ids),
                "intersection_count": intersection,
                "pareto_precision": precision,
                "pareto_recall": recall,
                "pareto_f1": f1,
            }
        ]
    )
    return pd.DataFrame(metrics_rows), pareto


def configure_style() -> None:
    mpl.rcParams.update(
        {
            "figure.dpi": 300,
            "savefig.dpi": 300,
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "DejaVu Sans", "Liberation Sans"],
            "font.size": 8.5,
            "axes.titlesize": 10.5,
            "axes.labelsize": 9.2,
            "xtick.labelsize": 8.2,
            "ytick.labelsize": 8.2,
            "legend.fontsize": 8.0,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.color": "#E9E9E9",
            "grid.linewidth": 0.6,
        }
    )


def plot_results(metrics: pd.DataFrame, pareto: pd.DataFrame) -> None:
    configure_style()
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    test = metrics[metrics["split"].eq("test")].copy()
    pivot = test.pivot(index="model_id", columns="target_label", values="RMSE")
    order = ["M7", "M7+Wall", "M7-noZone", "M7-noZone+Wall"]
    targets = ["Cooling", "Heating", "Total HVAC", "Peak cooling"]
    colors = {
        "M7": "#6A8BB8",
        "M7+Wall": "#70A88F",
        "M7-noZone": "#9AA3AD",
        "M7-noZone+Wall": "#C99A59",
    }
    fig, axes = plt.subplots(1, 2, figsize=(183 / 25.4, 72 / 25.4), constrained_layout=True)
    ax = axes[0]
    x = np.arange(len(targets))
    width = 0.18
    for i, model_id in enumerate(order):
        vals = pivot.loc[model_id, targets].to_numpy(dtype=float)
        ax.bar(x + (i - 1.5) * width, vals, width=width, color=colors[model_id], label=model_id)
    ax.set_xticks(x)
    ax.set_xticklabels(targets, rotation=25, ha="right")
    ax.set_ylabel("Test RMSE")
    ax.set_title("Prediction error")
    ax.legend(frameon=False, ncol=2)

    ax = axes[1]
    pareto = pareto.set_index("model_id").loc[order].reset_index()
    ax.barh(np.arange(len(order)), pareto["pareto_f1"], color=[colors[mid] for mid in order])
    ax.set_yticks(np.arange(len(order)))
    ax.set_yticklabels(order)
    ax.set_xlim(0, 1)
    ax.set_xlabel("Pareto F1")
    ax.set_title("Pareto-set consistency")
    for y, value in enumerate(pareto["pareto_f1"]):
        ax.text(value + 0.015, y, f"{value:.2f}", va="center", ha="left", fontsize=8)
    for label, axis in zip(["a", "b"], axes):
        axis.text(-0.12, 1.08, label, transform=axis.transAxes, fontsize=14, fontweight="bold", va="top")

    for ext in ["png", "pdf", "svg"]:
        fig.savefig(FIG_DIR / f"nature_m7_wall_shading_ablation.{ext}", bbox_inches="tight")
    plt.close(fig)


def write_report(metrics: pd.DataFrame, pareto: pd.DataFrame, wall_features: pd.DataFrame) -> None:
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    test = metrics[metrics["split"].eq("test")].copy()
    current = test[test["model_id"].eq("M7")].set_index("target_label")
    plus = test[test["model_id"].eq("M7+Wall")].set_index("target_label")
    lines = [
        "# Wall-shading feature ablation",
        "",
        f"- Wall feature columns: {sum(c.startswith('wall_') for c in wall_features.columns)}.",
        f"- Wall absorptance proxy: {WALL_ABSORPTANCE}.",
        f"- Wall sampling: {WALL_SAMPLES_U} x {WALL_SAMPLES_V} points per exterior wall, with fenestration rectangles excluded.",
        "",
        "## Fixed-split test RMSE change from current M7",
        "",
    ]
    for target in ["Cooling", "Heating", "Total HVAC", "Peak cooling"]:
        delta = float(plus.loc[target, "RMSE"] - current.loc[target, "RMSE"])
        lines.append(f"- {target}: M7+Wall - M7 RMSE = {delta:+.5f}.")
    lines.extend(["", "## Pareto F1", ""])
    for row in pareto.itertuples(index=False):
        lines.append(f"- {row.model_id}: F1={row.pareto_f1:.3f}, precision={row.pareto_precision:.3f}, recall={row.pareto_recall:.3f}.")
    (REPORT_DIR / "m7_wall_shading_ablation_summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    TABLE_DIR.mkdir(parents=True, exist_ok=True)
    DATA_DIR.joinpath("raytrace_hypergraph").mkdir(parents=True, exist_ok=True)

    df = m7.read_data()
    wall_features = build_wall_features_for_simulated_layouts(df)
    wall_features.to_csv(WALL_FEATURES_CSV, index=False, encoding="utf-8-sig")

    wall = wall_features.drop(columns=["layout_name", "sample_type", "N_tree"], errors="ignore")
    df = df.merge(wall, on="layout_id", how="left")
    wall_cols = sorted(col for col in df.columns if col.startswith("wall_shading_") or col.startswith("wall_heating_solar_count_"))
    for col in wall_cols:
        df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0.0)

    current_numeric, categorical = m7.m7_feature_columns(df)
    no_zone_numeric = without_zone_features(current_numeric)
    variants = [
        ("M7", "Current M7", current_numeric, categorical),
        ("M7+Wall", "Current M7 + opaque-wall shading", current_numeric + wall_cols, categorical),
        ("M7-noZone", "Current M7 without zone shading", no_zone_numeric, categorical),
        ("M7-noZone+Wall", "Current M7 without zone shading + opaque-wall shading", no_zone_numeric + wall_cols, categorical),
    ]

    metrics_all = []
    pareto_all = []
    feature_rows = []
    for model_id, model_name, numeric, cat in variants:
        metrics, pareto = train_variant(df, numeric, cat, model_id, model_name)
        metrics_all.append(metrics)
        pareto_all.append(pareto)
        feature_rows.append(
            {
                "model_id": model_id,
                "model": model_name,
                "n_numeric_features": len(numeric),
                "n_categorical_features": len(cat),
                "n_wall_features": sum(col in wall_cols for col in numeric),
                "numeric_features": ";".join(numeric),
                "categorical_features": ";".join(cat),
            }
        )

    metrics_df = pd.concat(metrics_all, ignore_index=True)
    pareto_df = pd.concat(pareto_all, ignore_index=True)
    feature_df = pd.DataFrame(feature_rows)
    metrics_df.to_csv(TABLE_DIR / "m7_wall_shading_ablation_metrics.csv", index=False, encoding="utf-8-sig")
    pareto_df.to_csv(TABLE_DIR / "m7_wall_shading_ablation_pareto.csv", index=False, encoding="utf-8-sig")
    feature_df.to_csv(TABLE_DIR / "m7_wall_shading_ablation_feature_sets.csv", index=False, encoding="utf-8-sig")
    plot_results(metrics_df, pareto_df)
    write_report(metrics_df, pareto_df, wall_features)

    print("Wall-shading ablation test metrics:")
    test = metrics_df[metrics_df["split"].eq("test")].copy()
    for model_id in ["M7", "M7+Wall", "M7-noZone", "M7-noZone+Wall"]:
        sub = test[test["model_id"].eq(model_id)]
        print(f"\n{model_id}")
        for row in sub.itertuples(index=False):
            print(f"- {row.target_label}: RMSE={row.RMSE:.4f}, R2={row.R2:.4f}, Top10={row.Top10Overlap:.2f}")
        p = pareto_df[pareto_df["model_id"].eq(model_id)].iloc[0]
        print(f"- Pareto F1={p.pareto_f1:.4f}")


if __name__ == "__main__":
    main()
