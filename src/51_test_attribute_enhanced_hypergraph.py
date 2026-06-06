"""Test an attribute-enhanced ray-traced dynamic hypergraph readout.

This script is an experimental, non-overwriting check motivated by the
manuscript discussion: can layout geometry be absorbed into the hypergraph as
tree-node and hyperedge attributes, rather than appended as a separate flat M1
feature block?

The new readout uses active tree-window-zone-time raytrace edges and constructs:

- raytrace weights by time, facade, zone, floor, distance layer, and their
  selected interactions;
- weighted tree-node attributes, such as weighted centroid, weighted spread,
  distance-to-facade, near/far share, and corner share;
- overlap-aware raytrace summaries and zone-by-time overlap readouts;
- efficiency/overlap ratios, such as raytraced weight per tree and retained
  overlap weight relative to the single-tree cumulative raytrace weight.

Outputs are written to attribute_hypergraph_* files and do not replace the
main M0-M8 surrogate tables.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


PROJECT_ROOT = Path(__file__).resolve().parents[1]
BASELINE_SCRIPT = PROJECT_ROOT / "src" / "25_train_surrogate_baselines.py"
CANDIDATES_CSV = PROJECT_ROOT / "data" / "processed" / "candidate_positions.csv"
RAYTRACE_EDGES_CSV = PROJECT_ROOT / "data" / "raytrace_hypergraph" / "tree_window_time_raytrace_edges.csv"
OVERLAP_ZONE_TIME_CSV = (
    PROJECT_ROOT / "data" / "raytrace_hypergraph" / "layout_overlap_tree_raytrace_zone_time_summary.csv"
)
TABLE_DIR = PROJECT_ROOT / "outputs" / "tables"
REPORT_DIR = PROJECT_ROOT / "outputs" / "reports"

OBJECTIVES = [
    "annual_total_hvac_kwh_pct_change",
    "peak_cooling_kw_pct_change",
    "annual_heating_kwh_pct_change",
]

VARIANT_ORDER = [
    "M1_flat_geometry",
    "M7_geometric_potential_hg",
    "M8_current_raytrace_hg",
    "attribute_raytrace_hg_compact",
    "attribute_raytrace_hg_readout",
    "attribute_raytrace_hg_plus_geometry",
]

VARIANT_LABELS = {
    "M1_flat_geometry": "M1 flat geometry",
    "M7_geometric_potential_hg": "M7 geometric-potential HG",
    "M8_current_raytrace_hg": "Current ray-traced HG",
    "attribute_raytrace_hg_compact": "Compact attribute-enhanced HG",
    "attribute_raytrace_hg_readout": "Attribute-enhanced HG readout",
    "attribute_raytrace_hg_plus_geometry": "Attribute-enhanced HG + flat geometry",
}

N_REPEATS = 30
SEED_BASE = 2200
EPS = 1e-9


def load_baseline_module():
    spec = importlib.util.spec_from_file_location("surrogate_baselines_for_attr_hg", BASELINE_SCRIPT)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot load {BASELINE_SCRIPT}")
    module = importlib.util.module_from_spec(spec)
    sys.modules["surrogate_baselines_for_attr_hg"] = module
    spec.loader.exec_module(module)
    return module


sur = load_baseline_module()


def clean_token(value: object) -> str:
    text = str(value).strip().replace(" ", "_")
    keep = []
    for char in text:
        if char.isalnum() or char in {"_", "-"}:
            keep.append(char)
        else:
            keep.append("_")
    return "".join(keep)


def read_base_data() -> pd.DataFrame:
    df = sur.read_data().copy()
    for col in [f"z_P{i:03d}" for i in range(1, 69)]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0.0)
    return df


def active_tree_table(df: pd.DataFrame) -> pd.DataFrame:
    z_cols = [col for col in df.columns if col.startswith("z_P")]
    active = df[["layout_id", *z_cols]].melt(
        id_vars="layout_id",
        value_vars=z_cols,
        var_name="z_col",
        value_name="active",
    )
    active = active[active["active"] > 0.5].copy()
    active["position_id"] = active["z_col"].str.replace("z_", "", regex=False)
    return active[["layout_id", "position_id"]]


def pivot_weight(
    edges: pd.DataFrame,
    group_cols: list[str],
    value_col: str,
    prefix: str,
) -> pd.DataFrame:
    grouped = edges.groupby(["layout_id", *group_cols], dropna=False)[value_col].sum().reset_index()
    grouped["feature"] = grouped[group_cols].apply(
        lambda row: "__".join(clean_token(value) for value in row),
        axis=1,
    )
    pivot = grouped.pivot_table(index="layout_id", columns="feature", values=value_col, fill_value=0.0, aggfunc="sum")
    pivot.columns = [f"{prefix}{col}" for col in pivot.columns]
    return pivot.reset_index()


def weighted_attribute_features(edges: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, float | str]] = []
    continuous_cols = ["x", "y", "distance_to_facade"]
    binary_cols = [
        "influence_south",
        "influence_east",
        "influence_west",
        "influence_north",
    ]
    for layout_id, group in edges.groupby("layout_id"):
        weight = group["raytrace_weight"].to_numpy(dtype=float)
        total = float(weight.sum())
        row: dict[str, float | str] = {"layout_id": layout_id}
        row["ahg_raw_edge_count"] = float(len(group))
        row["ahg_nonzero_edge_count"] = float((weight > 0).sum())
        row["ahg_raw_total_weight"] = total
        row["ahg_raw_beam_blocked"] = float(group["beam_blocked"].sum())
        row["ahg_raw_area_blocked"] = float(group["area_blocked"].sum())
        row["ahg_raw_hit_sample_count"] = float(group["hit_sample_count"].sum())
        row["ahg_raw_window_count"] = float(group["window_name"].nunique())
        row["ahg_raw_zone_count"] = float(group["zone"].nunique())
        row["ahg_raw_position_count"] = float(group["position_id"].nunique())
        if total <= EPS:
            for col in continuous_cols:
                row[f"ahg_wmean_{col}"] = 0.0
                row[f"ahg_wstd_{col}"] = 0.0
            for col in binary_cols:
                row[f"ahg_wshare_{col}"] = 0.0
            row["ahg_wshare_near"] = 0.0
            row["ahg_wshare_far"] = 0.0
            row["ahg_wshare_corner"] = 0.0
        else:
            for col in continuous_cols:
                values = group[col].to_numpy(dtype=float)
                mean = float(np.average(values, weights=weight))
                variance = float(np.average((values - mean) ** 2, weights=weight))
                row[f"ahg_wmean_{col}"] = mean
                row[f"ahg_wstd_{col}"] = variance**0.5
            for col in binary_cols:
                row[f"ahg_wshare_{col}"] = float(np.average(group[col].to_numpy(dtype=float), weights=weight))
            distance_layer = group["distance_layer"].astype(str)
            position_type = group["position_type"].astype(str)
            row["ahg_wshare_near"] = float(weight[distance_layer.eq("near").to_numpy()].sum() / total)
            row["ahg_wshare_far"] = float(weight[distance_layer.eq("far").to_numpy()].sum() / total)
            row["ahg_wshare_corner"] = float(weight[position_type.eq("Corner").to_numpy()].sum() / total)
        rows.append(row)
    return pd.DataFrame(rows)


def add_share_columns(df: pd.DataFrame, cols: list[str], total_col: str, prefix: str) -> pd.DataFrame:
    out = df.copy()
    denominator = out[total_col].replace(0, np.nan)
    for col in cols:
        out[f"{prefix}{col}"] = (out[col] / denominator).replace([np.inf, -np.inf], np.nan).fillna(0.0)
    return out


def build_attribute_hypergraph_features(base: pd.DataFrame) -> pd.DataFrame:
    candidates = pd.read_csv(CANDIDATES_CSV)
    edges = pd.read_csv(RAYTRACE_EDGES_CSV)
    active = active_tree_table(base)

    candidate_keep = [
        "position_id",
        "facade",
        "facade_primary",
        "distance_layer",
        "x",
        "y",
        "distance_to_facade",
        "position_type",
        "influence_south",
        "influence_east",
        "influence_west",
        "influence_north",
    ]
    selected = (
        active.merge(edges, on="position_id", how="left")
        .merge(candidates[candidate_keep], on="position_id", how="left", suffixes=("", "_candidate"))
    )
    selected["candidate_facade"] = selected["facade_candidate"].fillna(selected["facade_primary"])
    for col in ["raytrace_weight", "beam_blocked", "area_blocked", "hit_sample_count"]:
        selected[col] = pd.to_numeric(selected[col], errors="coerce").fillna(0.0)
    for col in ["x", "y", "distance_to_facade", "influence_south", "influence_east", "influence_west", "influence_north"]:
        selected[col] = pd.to_numeric(selected[col], errors="coerce").fillna(0.0)
    selected["distance_layer"] = selected["distance_layer"].fillna("unknown")
    selected["position_type"] = selected["position_type"].fillna("unknown")
    selected["candidate_facade"] = selected["candidate_facade"].fillna("unknown")

    attr = weighted_attribute_features(selected)
    pivots = [
        pivot_weight(selected, ["time_group"], "raytrace_weight", "ahg_raw_time__"),
        pivot_weight(selected, ["facade"], "raytrace_weight", "ahg_raw_window_facade__"),
        pivot_weight(selected, ["zone"], "raytrace_weight", "ahg_raw_zone__"),
        pivot_weight(selected, ["floor"], "raytrace_weight", "ahg_raw_floor__"),
        pivot_weight(selected, ["distance_layer"], "raytrace_weight", "ahg_raw_distance__"),
        pivot_weight(selected, ["position_type"], "raytrace_weight", "ahg_raw_position_type__"),
        pivot_weight(selected, ["candidate_facade"], "raytrace_weight", "ahg_raw_tree_facade__"),
        pivot_weight(selected, ["time_group", "facade"], "raytrace_weight", "ahg_raw_time_facade__"),
        pivot_weight(selected, ["time_group", "zone"], "raytrace_weight", "ahg_raw_time_zone__"),
        pivot_weight(selected, ["time_group", "distance_layer"], "raytrace_weight", "ahg_raw_time_distance__"),
    ]
    for pivot in pivots:
        attr = attr.merge(pivot, on="layout_id", how="left")

    zt = pd.read_csv(OVERLAP_ZONE_TIME_CSV)
    zt["zt_feature"] = zt["zone"].map(clean_token) + "__" + zt["time_group"].map(clean_token)
    zt_pivot = zt.pivot_table(
        index="layout_id",
        columns="zt_feature",
        values="overlap_raytrace_weight",
        fill_value=0.0,
        aggfunc="sum",
    )
    zt_pivot.columns = [f"ahg_overlap_zone_time__{col}" for col in zt_pivot.columns]
    zt_pivot = zt_pivot.reset_index()
    attr = attr.merge(zt_pivot, on="layout_id", how="left")

    out = base.merge(attr, on="layout_id", how="left")
    ahg_cols = [col for col in out.columns if col.startswith("ahg_")]
    for col in ahg_cols:
        out[col] = pd.to_numeric(out[col], errors="coerce").fillna(0.0)

    out["ahg_graph_tree_count"] = pd.to_numeric(out["N_tree"], errors="coerce").fillna(0.0)
    out["ahg_raw_total_per_tree"] = out["ahg_raw_total_weight"] / out["ahg_graph_tree_count"].clip(lower=1)
    out["ahg_overlap_total_per_tree"] = out.get("overlap_raytrace_total_weight", 0.0) / out["ahg_graph_tree_count"].clip(lower=1)
    out["ahg_overlap_retention_ratio"] = (
        out.get("overlap_raytrace_total_weight", 0.0) / out["ahg_raw_total_weight"].replace(0, np.nan)
    ).replace([np.inf, -np.inf], np.nan).fillna(0.0)
    out["ahg_overlap_loss_ratio"] = 1.0 - out["ahg_overlap_retention_ratio"]
    out["ahg_raw_edge_per_tree"] = out["ahg_raw_edge_count"] / out["ahg_graph_tree_count"].clip(lower=1)

    raw_time_cols = [col for col in out.columns if col.startswith("ahg_raw_time__")]
    raw_facade_cols = [col for col in out.columns if col.startswith("ahg_raw_window_facade__")]
    raw_distance_cols = [col for col in out.columns if col.startswith("ahg_raw_distance__")]
    raw_tree_facade_cols = [col for col in out.columns if col.startswith("ahg_raw_tree_facade__")]
    out = add_share_columns(out, raw_time_cols, "ahg_raw_total_weight", "ahg_share_")
    out = add_share_columns(out, raw_facade_cols, "ahg_raw_total_weight", "ahg_share_")
    out = add_share_columns(out, raw_distance_cols, "ahg_raw_total_weight", "ahg_share_")
    out = add_share_columns(out, raw_tree_facade_cols, "ahg_raw_total_weight", "ahg_share_")

    overlap_total_col = "overlap_raytrace_total_weight"
    overlap_cols = [col for col in out.columns if col.startswith("overlap_raytrace_weight_time_")]
    if overlap_total_col in out.columns:
        out = add_share_columns(out, overlap_cols, overlap_total_col, "ahg_share_")
        zt_cols = [col for col in out.columns if col.startswith("ahg_overlap_zone_time__")]
        out = add_share_columns(out, zt_cols, overlap_total_col, "ahg_share_")

    return out


def variant_feature_sets(df: pd.DataFrame) -> dict[str, tuple[list[str], list[str]]]:
    m1_num, m1_cat = sur.feature_set_columns("layout_geometry", df)
    m7_num, m7_cat = sur.feature_set_columns("geometry_plus_dynamic_hypergraph", df)
    m8_num, m8_cat = sur.feature_set_columns("raytrace_dynamic_hypergraph", df)

    ahg_numeric = sorted(
        col
        for col in df.columns
        if col.startswith("ahg_") or col.startswith("overlap_raytrace_")
    )
    ahg_numeric = [col for col in ahg_numeric if col not in {"overlap_raytrace_layout_name"}]
    compact_exact = {
        "ahg_raw_edge_count",
        "ahg_nonzero_edge_count",
        "ahg_raw_total_weight",
        "ahg_raw_beam_blocked",
        "ahg_raw_area_blocked",
        "ahg_raw_hit_sample_count",
        "ahg_raw_window_count",
        "ahg_raw_zone_count",
        "ahg_raw_position_count",
        "ahg_graph_tree_count",
        "ahg_raw_total_per_tree",
        "ahg_overlap_total_per_tree",
        "ahg_overlap_retention_ratio",
        "ahg_overlap_loss_ratio",
        "ahg_raw_edge_per_tree",
    }
    compact_prefixes = (
        "ahg_wmean_",
        "ahg_wstd_",
        "ahg_wshare_",
        "ahg_raw_time__",
        "ahg_raw_window_facade__",
        "ahg_raw_zone__",
        "ahg_raw_floor__",
        "ahg_raw_distance__",
        "ahg_raw_position_type__",
        "ahg_raw_tree_facade__",
        "ahg_raw_time_facade__",
        "ahg_raw_time_distance__",
        "ahg_share_ahg_raw_time__",
        "ahg_share_ahg_raw_window_facade__",
        "ahg_share_ahg_raw_distance__",
        "ahg_share_ahg_raw_tree_facade__",
        "ahg_share_overlap_raytrace_weight_time_",
        "overlap_raytrace_hyperedge_count",
        "overlap_raytrace_total_weight",
        "overlap_raytrace_weight_time_",
        "overlap_raytrace_weight_facade_",
        "overlap_raytrace_weight_zone_",
    )
    ahg_compact = sorted(
        col
        for col in ahg_numeric
        if col in compact_exact or any(col.startswith(prefix) for prefix in compact_prefixes)
    )
    ahg_plus_geometry = list(dict.fromkeys(ahg_numeric + [col for col in sur.GEOMETRY_NUMERIC if col in df.columns]))
    return {
        "M1_flat_geometry": (m1_num, m1_cat),
        "M7_geometric_potential_hg": (m7_num, m7_cat),
        "M8_current_raytrace_hg": (m8_num, m8_cat),
        "attribute_raytrace_hg_compact": (ahg_compact, []),
        "attribute_raytrace_hg_readout": (ahg_numeric, []),
        "attribute_raytrace_hg_plus_geometry": (ahg_plus_geometry, m1_cat),
    }


def evaluate(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    return {
        "MAE": float(mean_absolute_error(y_true, y_pred)),
        "RMSE": float(mean_squared_error(y_true, y_pred) ** 0.5),
        "R2": float(r2_score(y_true, y_pred)),
        "Top10Overlap": float(sur.topk_overlap(y_true, y_pred, k=10)),
    }


def pareto_mask(values: np.ndarray) -> np.ndarray:
    mask = np.ones(values.shape[0], dtype=bool)
    for i in range(values.shape[0]):
        dominated = np.all(values <= values[i], axis=1) & np.any(values < values[i], axis=1)
        dominated[i] = False
        if dominated.any():
            mask[i] = False
    return mask


def pareto_f1(df: pd.DataFrame, predictions: dict[str, list[np.ndarray]], split_idx: pd.Index) -> list[dict[str, object]]:
    true_values = df.loc[split_idx, OBJECTIVES].to_numpy(dtype=float)
    true_ids = set(df.loc[split_idx[pareto_mask(true_values)], "layout_id"])
    rows = []
    for variant, pred_columns in predictions.items():
        pred_values = np.column_stack(pred_columns)
        pred_ids = set(df.loc[split_idx[pareto_mask(pred_values)], "layout_id"])
        intersection = len(true_ids & pred_ids)
        precision = intersection / len(pred_ids) if pred_ids else np.nan
        recall = intersection / len(true_ids) if true_ids else np.nan
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else np.nan
        rows.append(
            {
                "feature_set": variant,
                "feature_label": VARIANT_LABELS[variant],
                "n_true_pareto": len(true_ids),
                "n_pred_pareto": len(pred_ids),
                "intersection_count": intersection,
                "pareto_precision": precision,
                "pareto_recall": recall,
                "pareto_f1": f1,
            }
        )
    return rows


def fixed_split_evaluation(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    random_df = df[df["sample_type"] == "random_stratified"].copy()
    typical_idx = df[df["sample_type"] == "typical"].index
    train_idx, val_idx, test_idx = sur.stratified_random_split(random_df)
    feature_sets = variant_feature_sets(df)

    metrics_rows: list[dict[str, object]] = []
    pred_rows: list[dict[str, object]] = []
    feature_rows: list[dict[str, object]] = []
    test_objective_predictions: dict[str, list[np.ndarray]] = {variant: [] for variant in VARIANT_ORDER}

    for variant in VARIANT_ORDER:
        numeric_features, categorical_features = feature_sets[variant]
        features = numeric_features + categorical_features
        feature_rows.append(
            {
                "feature_set": variant,
                "feature_label": VARIANT_LABELS[variant],
                "n_numeric_features": len(numeric_features),
                "n_categorical_features": len(categorical_features),
                "numeric_features": ";".join(numeric_features),
                "categorical_features": ";".join(categorical_features),
            }
        )
        for target in sur.TARGETS:
            model = sur.make_model(numeric_features, categorical_features)
            model.fit(df.loc[train_idx, features], df.loc[train_idx, target])
            for split_name, split_idx in [
                ("validation", val_idx),
                ("test", test_idx),
                ("typical_external", typical_idx),
            ]:
                y_true = df.loc[split_idx, target].to_numpy(dtype=float)
                y_pred = model.predict(df.loc[split_idx, features])
                if split_name == "test" and target in OBJECTIVES:
                    test_objective_predictions[variant].append(y_pred)
                metrics_rows.append(
                    {
                        "feature_set": variant,
                        "feature_label": VARIANT_LABELS[variant],
                        "target": target,
                        "target_label": sur.TARGET_LABELS[target],
                        "split": split_name,
                        "n_samples": len(split_idx),
                        "n_numeric_features": len(numeric_features),
                        "n_categorical_features": len(categorical_features),
                        **evaluate(y_true, y_pred),
                    }
                )
                for idx, true, pred in zip(split_idx, y_true, y_pred):
                    pred_rows.append(
                        {
                            "layout_id": df.loc[idx, "layout_id"],
                            "layout_name": df.loc[idx, "layout_name"],
                            "sample_type": df.loc[idx, "sample_type"],
                            "N_tree": df.loc[idx, "N_tree"],
                            "orientation_pattern": df.loc[idx, "orientation_pattern"],
                            "distance_pattern": df.loc[idx, "distance_pattern"],
                            "split": split_name,
                            "feature_set": variant,
                            "feature_label": VARIANT_LABELS[variant],
                            "target": target,
                            "target_label": sur.TARGET_LABELS[target],
                            "y_true": float(true),
                            "y_pred": float(pred),
                            "residual": float(pred - true),
                        }
                    )

    pareto = pd.DataFrame(pareto_f1(df, test_objective_predictions, test_idx))
    pareto["split"] = "test"
    return pd.DataFrame(metrics_rows), pd.DataFrame(pred_rows), pareto, pd.DataFrame(feature_rows)


def stratified_split(random_df: pd.DataFrame, seed: int) -> tuple[pd.Index, pd.Index, pd.Index]:
    rng = np.random.default_rng(seed)
    train_idx: list[int] = []
    val_idx: list[int] = []
    test_idx: list[int] = []
    group_cols = ["N_tree", "orientation_pattern", "distance_pattern"]
    for _, group in random_df.groupby(group_cols, sort=True):
        indices = group.index.to_numpy(copy=True)
        rng.shuffle(indices)
        test_idx.extend(indices[:1].tolist())
        val_idx.extend(indices[1:2].tolist())
        train_idx.extend(indices[2:].tolist())
    return pd.Index(train_idx), pd.Index(val_idx), pd.Index(test_idx)


def repeated_pareto_evaluation(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    random_df = df[df["sample_type"] == "random_stratified"].copy()
    feature_sets = variant_feature_sets(df)
    rows: list[dict[str, object]] = []

    for repeat in range(N_REPEATS):
        train_idx, _, test_idx = stratified_split(random_df, SEED_BASE + repeat)
        true_values = df.loc[test_idx, OBJECTIVES].to_numpy(dtype=float)
        true_ids = set(df.loc[test_idx[pareto_mask(true_values)], "layout_id"])
        for variant in VARIANT_ORDER:
            numeric_features, categorical_features = feature_sets[variant]
            features = numeric_features + categorical_features
            pred_columns = []
            rmse_by_target: dict[str, float] = {}
            for target in OBJECTIVES:
                model = sur.make_model(numeric_features, categorical_features)
                model.named_steps["model"].set_params(random_state=sur.RANDOM_STATE + repeat)
                model.fit(df.loc[train_idx, features], df.loc[train_idx, target])
                y_pred = model.predict(df.loc[test_idx, features])
                pred_columns.append(y_pred)
                rmse_by_target[target] = float(mean_squared_error(df.loc[test_idx, target], y_pred) ** 0.5)
            pred_values = np.column_stack(pred_columns)
            pred_ids = set(df.loc[test_idx[pareto_mask(pred_values)], "layout_id"])
            intersection = len(true_ids & pred_ids)
            precision = intersection / len(pred_ids) if pred_ids else np.nan
            recall = intersection / len(true_ids) if true_ids else np.nan
            f1 = 2 * precision * recall / (precision + recall) if precision + recall else np.nan
            rows.append(
                {
                    "repeat": repeat,
                    "seed": SEED_BASE + repeat,
                    "feature_set": variant,
                    "feature_label": VARIANT_LABELS[variant],
                    "n_true_pareto": len(true_ids),
                    "n_pred_pareto": len(pred_ids),
                    "intersection_count": intersection,
                    "pareto_precision": precision,
                    "pareto_recall": recall,
                    "pareto_f1": f1,
                    "rmse_total_hvac": rmse_by_target["annual_total_hvac_kwh_pct_change"],
                    "rmse_peak_cooling": rmse_by_target["peak_cooling_kw_pct_change"],
                    "rmse_heating": rmse_by_target["annual_heating_kwh_pct_change"],
                }
            )

    results = pd.DataFrame(rows)
    summary = (
        results.groupby(["feature_set", "feature_label"], as_index=False)
        .agg(
            repeats=("repeat", "count"),
            pareto_precision_mean=("pareto_precision", "mean"),
            pareto_precision_std=("pareto_precision", "std"),
            pareto_recall_mean=("pareto_recall", "mean"),
            pareto_recall_std=("pareto_recall", "std"),
            pareto_f1_mean=("pareto_f1", "mean"),
            pareto_f1_std=("pareto_f1", "std"),
            n_pred_pareto_mean=("n_pred_pareto", "mean"),
            n_pred_pareto_std=("n_pred_pareto", "std"),
            rmse_total_hvac_mean=("rmse_total_hvac", "mean"),
            rmse_total_hvac_std=("rmse_total_hvac", "std"),
            rmse_peak_cooling_mean=("rmse_peak_cooling", "mean"),
            rmse_peak_cooling_std=("rmse_peak_cooling", "std"),
            rmse_heating_mean=("rmse_heating", "mean"),
            rmse_heating_std=("rmse_heating", "std"),
        )
    )
    order = {name: idx for idx, name in enumerate(VARIANT_ORDER)}
    summary["model_order"] = summary["feature_set"].map(order)
    summary = summary.sort_values("model_order")
    return results, summary


def markdown_table(df: pd.DataFrame, floatfmt: str = ".4f") -> str:
    flat = df.copy()
    flat.columns = [str(col) for col in flat.columns]

    def format_value(value: object) -> str:
        if isinstance(value, (float, np.floating)):
            return format(float(value), floatfmt)
        return str(value)

    rows = [[format_value(value) for value in row] for row in flat.to_numpy()]
    header = [str(col) for col in flat.columns]
    widths = [len(col) for col in header]
    for row in rows:
        widths = [max(width, len(cell)) for width, cell in zip(widths, row)]
    header_line = "| " + " | ".join(col.ljust(width) for col, width in zip(header, widths)) + " |"
    rule_line = "| " + " | ".join("-" * width for width in widths) + " |"
    body_lines = [
        "| " + " | ".join(cell.ljust(width) for cell, width in zip(row, widths)) + " |"
        for row in rows
    ]
    return "\n".join([header_line, rule_line, *body_lines])


def write_report(metrics: pd.DataFrame, pareto: pd.DataFrame, repeat_summary: pd.DataFrame, features: pd.DataFrame) -> None:
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    test = metrics[metrics["split"] == "test"].copy()
    rmse_table = test.pivot_table(index=["feature_set", "feature_label"], columns="target_label", values="RMSE")
    best_total = test[test["target"] == "annual_total_hvac_kwh_pct_change"].sort_values("RMSE").iloc[0]
    best_peak = test[test["target"] == "peak_cooling_kw_pct_change"].sort_values("RMSE").iloc[0]
    best_pareto = repeat_summary.sort_values("pareto_f1_mean", ascending=False).iloc[0]

    lines = [
        "# Attribute-enhanced ray-traced hypergraph experiment",
        "",
        "## Purpose",
        "",
        "This non-overwriting experiment tests whether the flat M1 geometry block can be represented as hypergraph readouts. The attribute-enhanced model aggregates active tree-window-zone-time raytrace edges, weighted tree-node attributes, overlap-aware zone-time weights, and efficiency ratios.",
        "",
        "## Fixed-split test RMSE",
        "",
        markdown_table(rmse_table.reset_index(), ".4f"),
        "",
        "## Fixed-split Pareto consistency",
        "",
        markdown_table(
            pareto[["feature_label", "pareto_precision", "pareto_recall", "pareto_f1", "n_pred_pareto"]],
            ".3f",
        ),
        "",
        "## Repeated-split Pareto consistency",
        "",
        markdown_table(
            repeat_summary[
                [
                    "feature_label",
                    "pareto_f1_mean",
                    "pareto_f1_std",
                    "rmse_total_hvac_mean",
                    "rmse_peak_cooling_mean",
                    "rmse_heating_mean",
                ]
            ],
            ".4f",
        ),
        "",
        "## Short interpretation",
        "",
        f"- Best fixed-split total-HVAC RMSE: {best_total['feature_label']} ({best_total['RMSE']:.4f} percentage points).",
        f"- Best fixed-split peak-cooling RMSE: {best_peak['feature_label']} ({best_peak['RMSE']:.4f} percentage points).",
        f"- Best repeated Pareto F1: {best_pareto['feature_label']} ({best_pareto['pareto_f1_mean']:.3f} +/- {best_pareto['pareto_f1_std']:.3f}).",
        "- If the attribute-enhanced readout approaches or exceeds the current ray-traced HG, it supports the paper argument that geometry can be absorbed into hypergraph node and edge attributes instead of being treated as a separate external feature block.",
        "",
        "## Feature counts",
        "",
        markdown_table(features[["feature_label", "n_numeric_features", "n_categorical_features"]]),
    ]
    (REPORT_DIR / "attribute_hypergraph_model_summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    TABLE_DIR.mkdir(parents=True, exist_ok=True)
    base = read_base_data()
    df = build_attribute_hypergraph_features(base)

    metrics, predictions, pareto, features = fixed_split_evaluation(df)
    repeated, repeat_summary = repeated_pareto_evaluation(df)

    metrics.to_csv(TABLE_DIR / "attribute_hypergraph_model_metrics.csv", index=False, encoding="utf-8-sig")
    predictions.to_csv(TABLE_DIR / "attribute_hypergraph_model_predictions.csv", index=False, encoding="utf-8-sig")
    pareto.to_csv(TABLE_DIR / "attribute_hypergraph_fixed_pareto.csv", index=False, encoding="utf-8-sig")
    features.to_csv(TABLE_DIR / "attribute_hypergraph_model_features.csv", index=False, encoding="utf-8-sig")
    repeated.to_csv(TABLE_DIR / "attribute_hypergraph_repeated_pareto_results.csv", index=False, encoding="utf-8-sig")
    repeat_summary.to_csv(TABLE_DIR / "attribute_hypergraph_repeated_pareto_summary.csv", index=False, encoding="utf-8-sig")
    write_report(metrics, pareto, repeat_summary, features)

    test = metrics[metrics["split"] == "test"].copy()
    print("Fixed-split test RMSE:")
    print(test.pivot_table(index="feature_label", columns="target_label", values="RMSE").round(4).to_string())
    print("\nRepeated Pareto F1:")
    print(repeat_summary[["feature_label", "pareto_f1_mean", "pareto_f1_std"]].round(4).to_string(index=False))
    print(f"\nWrote report: {REPORT_DIR / 'attribute_hypergraph_model_summary.md'}")


if __name__ == "__main__":
    main()
