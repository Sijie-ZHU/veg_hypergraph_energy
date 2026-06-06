"""Train LightGBM surrogate-model baselines for EnergyPlus outputs.

The script compares increasingly informative feature sets:

M0. conventional_counts
M1. layout_geometry
M2. position_vector
M3. static_hypergraph_summary
M4. dynamic_hypergraph_summary
M5. conventional_plus_static_hypergraph
M6. conventional_plus_dynamic_hypergraph
M7. geometry_plus_dynamic_hypergraph
M8. raytrace_dynamic_hypergraph

Primary train/validation/test split uses the 576 stratified-random layouts.
The 41 typical layouts are evaluated as an external mechanism-oriented set.

Outputs:
- outputs/tables/surrogate_lgbm_metrics.csv
- outputs/tables/surrogate_lgbm_predictions.csv
- outputs/tables/surrogate_lgbm_feature_importance.csv
- outputs/figures/surrogate_lgbm_metric_comparison.png/pdf
- outputs/figures/surrogate_lgbm_prediction_scatter.png/pdf
- outputs/reports/surrogate_lgbm_baseline_summary.md
"""

from __future__ import annotations

import json
import warnings
from pathlib import Path

import lightgbm as lgb
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


PROJECT_ROOT = Path(__file__).resolve().parents[1]
LAYOUTS_CSV = PROJECT_ROOT / "data" / "processed" / "layout_samples.csv"
RESULTS_CSV = PROJECT_ROOT / "outputs" / "tables" / "eplus_results_all_samples.csv"
HYPERGRAPH_SUMMARY_CSV = PROJECT_ROOT / "data" / "hypergraph" / "layout_hyperedge_summary.csv"
OVERLAP_RAYTRACE_SUMMARY_CSV = (
    PROJECT_ROOT / "data" / "raytrace_hypergraph" / "layout_overlap_tree_raytrace_summary.csv"
)
TABLE_DIR = PROJECT_ROOT / "outputs" / "tables"
FIG_DIR = PROJECT_ROOT / "outputs" / "figures"
REPORT_DIR = PROJECT_ROOT / "outputs" / "reports"

RANDOM_STATE = 42

warnings.filterwarnings(
    "ignore",
    message="X does not have valid feature names, but LGBMRegressor was fitted with feature names",
    category=UserWarning,
)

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

CONVENTIONAL_NUMERIC = [
    "N_tree",
    "n_south",
    "n_east",
    "n_west",
    "n_north",
    "n_corner",
    "n_near",
    "n_far",
]
CONVENTIONAL_CATEGORICAL = ["orientation_pattern", "distance_pattern"]

GEOMETRY_NUMERIC = CONVENTIONAL_NUMERIC + [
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
    "n_south_corner",
    "n_north_corner",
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
]
GEOMETRY_CATEGORICAL = CONVENTIONAL_CATEGORICAL

POSITION_VECTOR = [f"z_P{i:03d}" for i in range(1, 69)]

STATIC_HYPERGRAPH_NUMERIC = [
    "hyperedge_count",
    "total_weight",
    "weight_facade_south",
    "weight_facade_east",
    "weight_facade_west",
    "weight_facade_north",
]

DYNAMIC_HYPERGRAPH_NUMERIC = STATIC_HYPERGRAPH_NUMERIC + [
    "weight_time_cooling_daytime",
    "weight_time_summer_afternoon",
    "weight_time_peak_cooling_hours",
    "weight_time_heating_daytime",
    "weight_time_winter_sunny_hours",
    "weight_time_occupied_hours",
]

ZONE_WEIGHT_PREFIX = "weight_zone_"
OVERLAP_RAYTRACE_PREFIX = "overlap_raytrace_"

FEATURE_SETS = {
    "conventional_counts": {
        "numeric": CONVENTIONAL_NUMERIC,
        "categorical": CONVENTIONAL_CATEGORICAL,
    },
    "layout_geometry": {
        "numeric": GEOMETRY_NUMERIC,
        "categorical": GEOMETRY_CATEGORICAL,
    },
    "position_vector": {
        "numeric": POSITION_VECTOR,
        "categorical": [],
    },
    "static_hypergraph_summary": {
        "numeric": STATIC_HYPERGRAPH_NUMERIC,
        "categorical": [],
    },
    "dynamic_hypergraph_summary": {
        "numeric": DYNAMIC_HYPERGRAPH_NUMERIC,
        "categorical": [],
    },
    "conventional_plus_static_hypergraph": {
        "numeric": CONVENTIONAL_NUMERIC + STATIC_HYPERGRAPH_NUMERIC,
        "categorical": CONVENTIONAL_CATEGORICAL,
    },
    "conventional_plus_dynamic_hypergraph": {
        "numeric": CONVENTIONAL_NUMERIC + DYNAMIC_HYPERGRAPH_NUMERIC,
        "categorical": CONVENTIONAL_CATEGORICAL,
    },
    "geometry_plus_dynamic_hypergraph": {
        "numeric": GEOMETRY_NUMERIC + DYNAMIC_HYPERGRAPH_NUMERIC,
        "categorical": GEOMETRY_CATEGORICAL,
    },
    "raytrace_dynamic_hypergraph": {
        "numeric": GEOMETRY_NUMERIC + DYNAMIC_HYPERGRAPH_NUMERIC,
        "categorical": GEOMETRY_CATEGORICAL,
    },
}


def configure_style() -> None:
    plt.rcParams.update(
        {
            "figure.dpi": 300,
            "savefig.dpi": 300,
            "font.family": "DejaVu Sans",
            "axes.titlesize": 11,
            "axes.labelsize": 9.5,
            "xtick.labelsize": 8.3,
            "ytick.labelsize": 8.3,
            "legend.fontsize": 8.0,
            "axes.grid": True,
            "grid.color": "#e5e7eb",
            "grid.linewidth": 0.6,
        }
    )


def read_data() -> pd.DataFrame:
    layouts = pd.read_csv(LAYOUTS_CSV)
    results = pd.read_csv(RESULTS_CSV)
    hyper = pd.read_csv(HYPERGRAPH_SUMMARY_CSV)

    # Keep layout-derived fields without duplicating columns already present in
    # the EnergyPlus result table. This avoids pandas' automatic _x/_y suffixes.
    result_columns = set(results.columns)
    layout_feature_columns = [
        "orientation_pattern",
        "distance_pattern",
        *GEOMETRY_NUMERIC,
        *POSITION_VECTOR,
    ]
    layout_feature_columns = list(dict.fromkeys(layout_feature_columns))
    layout_keep = [
        "layout_id",
        *[col for col in layout_feature_columns if col not in result_columns],
    ]
    hyper_cols = [
        "layout_id",
        "hyperedge_count",
        "total_weight",
        *[col for col in hyper.columns if col.startswith("weight_time_")],
        *[col for col in hyper.columns if col.startswith("weight_facade_")],
        *[col for col in hyper.columns if col.startswith(ZONE_WEIGHT_PREFIX)],
    ]

    df = results.merge(layouts[layout_keep], on="layout_id", how="left").merge(hyper[hyper_cols], on="layout_id", how="left")
    if OVERLAP_RAYTRACE_SUMMARY_CSV.exists():
        ray = pd.read_csv(OVERLAP_RAYTRACE_SUMMARY_CSV)
        drop_cols = [col for col in ["layout_name", "sample_type", "N_tree"] if col in ray.columns]
        df = df.merge(ray.drop(columns=drop_cols, errors="ignore"), on="layout_id", how="left")
    df = df[df["sample_type"].isin(["random_stratified", "typical"])].copy()
    overlap_cols = [col for col in df.columns if col.startswith(OVERLAP_RAYTRACE_PREFIX)]
    numeric_cols = set(GEOMETRY_NUMERIC + POSITION_VECTOR + list(hyper_cols[1:]) + overlap_cols + TARGETS)
    for col in numeric_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0.0)
    for col in CONVENTIONAL_CATEGORICAL:
        df[col] = df[col].fillna("none")
    return df


def feature_set_columns(name: str, df: pd.DataFrame) -> tuple[list[str], list[str]]:
    config = FEATURE_SETS[name]
    numeric = [col for col in config["numeric"] if col in df.columns]
    categorical = [col for col in config["categorical"] if col in df.columns]
    if name in {
        "static_hypergraph_summary",
        "dynamic_hypergraph_summary",
        "conventional_plus_static_hypergraph",
            "conventional_plus_dynamic_hypergraph",
            "geometry_plus_dynamic_hypergraph",
            "raytrace_dynamic_hypergraph",
        }:
        zone_cols = sorted(col for col in df.columns if col.startswith(ZONE_WEIGHT_PREFIX))
        if name in {
            "static_hypergraph_summary",
            "dynamic_hypergraph_summary",
            "conventional_plus_static_hypergraph",
            "conventional_plus_dynamic_hypergraph",
            "geometry_plus_dynamic_hypergraph",
            "raytrace_dynamic_hypergraph",
        }:
            numeric = numeric + zone_cols
    if name == "raytrace_dynamic_hypergraph":
        overlap_cols = sorted(col for col in df.columns if col.startswith(OVERLAP_RAYTRACE_PREFIX))
        numeric = numeric + overlap_cols
    return list(dict.fromkeys(numeric)), categorical


def stratified_random_split(random_df: pd.DataFrame) -> tuple[pd.Index, pd.Index, pd.Index]:
    """Split the 576 random layouts by the designed sampling strata.

    Each stratum has six repeats after the 4 x 8 x 3 x 6 sampling update.
    We therefore use a deterministic 4/1/1 repeat split per stratum:
    384 train, 96 validation, and 96 test layouts.
    """

    rng = np.random.default_rng(RANDOM_STATE)
    train_idx: list[int] = []
    val_idx: list[int] = []
    test_idx: list[int] = []
    group_cols = ["N_tree", "orientation_pattern", "distance_pattern"]
    for _, group in random_df.groupby(group_cols, sort=True):
        indices = group.index.to_numpy(copy=True)
        rng.shuffle(indices)
        if len(indices) < 6:
            raise ValueError(f"Expected at least 6 repeats per stratum, found {len(indices)}.")
        test_idx.extend(indices[:1].tolist())
        val_idx.extend(indices[1:2].tolist())
        train_idx.extend(indices[2:].tolist())
    return pd.Index(train_idx), pd.Index(val_idx), pd.Index(test_idx)


def make_model(numeric_features: list[str], categorical_features: list[str]) -> Pipeline:
    transformers = []
    if numeric_features:
        transformers.append(("num", StandardScaler(), numeric_features))
    if categorical_features:
        transformers.append(
            (
                "cat",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                categorical_features,
            )
        )
    preprocessor = ColumnTransformer(transformers=transformers, remainder="drop", verbose_feature_names_out=False)
    regressor = lgb.LGBMRegressor(
        objective="regression",
        n_estimators=450,
        learning_rate=0.035,
        num_leaves=15,
        min_child_samples=8,
        subsample=0.85,
        colsample_bytree=0.9,
        reg_alpha=0.05,
        reg_lambda=0.2,
        random_state=RANDOM_STATE,
        verbose=-1,
    )
    return Pipeline([("preprocess", preprocessor), ("model", regressor)])


def evaluate_predictions(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    rmse = mean_squared_error(y_true, y_pred) ** 0.5
    mae = mean_absolute_error(y_true, y_pred)
    r2 = r2_score(y_true, y_pred)
    return {"MAE": mae, "RMSE": rmse, "R2": r2}


def topk_overlap(y_true: np.ndarray, y_pred: np.ndarray, k: int = 10) -> float:
    k = min(k, len(y_true))
    true_best = set(np.argsort(y_true)[:k])
    pred_best = set(np.argsort(y_pred)[:k])
    return len(true_best & pred_best) / k if k else np.nan


def train_and_evaluate(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    random_df = df[df["sample_type"] == "random_stratified"].copy()
    typical_df = df[df["sample_type"] == "typical"].copy()
    train_idx, val_idx, test_idx = stratified_random_split(random_df)

    metrics_rows = []
    pred_rows = []
    importance_rows = []

    split_by_index = {idx: "train" for idx in train_idx}
    split_by_index.update({idx: "validation" for idx in val_idx})
    split_by_index.update({idx: "test" for idx in test_idx})
    split_by_index.update({idx: "typical_external" for idx in typical_df.index})

    for feature_set in FEATURE_SETS:
        numeric_features, categorical_features = feature_set_columns(feature_set, df)
        features = numeric_features + categorical_features
        for target in TARGETS:
            model = make_model(numeric_features, categorical_features)
            model.fit(df.loc[train_idx, features], df.loc[train_idx, target])

            fitted_lgbm = model.named_steps["model"]
            feature_names = model.named_steps["preprocess"].get_feature_names_out()
            importances = fitted_lgbm.feature_importances_
            for feature_name, importance in sorted(zip(feature_names, importances), key=lambda pair: pair[1], reverse=True):
                importance_rows.append(
                    {
                        "feature_set": feature_set,
                        "target": target,
                        "feature": feature_name,
                        "importance": float(importance),
                    }
                )

            for split_name, split_idx in [
                ("validation", val_idx),
                ("test", test_idx),
                ("typical_external", typical_df.index),
            ]:
                if len(split_idx) == 0:
                    continue
                y_true = df.loc[split_idx, target].to_numpy()
                y_pred = model.predict(df.loc[split_idx, features])
                eval_metrics = evaluate_predictions(y_true, y_pred)
                eval_metrics["Top10Overlap"] = topk_overlap(y_true, y_pred, k=10)
                metrics_rows.append(
                    {
                        "feature_set": feature_set,
                        "target": target,
                        "target_label": TARGET_LABELS[target],
                        "split": split_name,
                        "n_samples": len(split_idx),
                        "n_numeric_features": len(numeric_features),
                        "n_categorical_features": len(categorical_features),
                        **eval_metrics,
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
                            "feature_set": feature_set,
                            "target": target,
                            "target_label": TARGET_LABELS[target],
                            "y_true": true,
                            "y_pred": pred,
                            "residual": pred - true,
                        }
                    )

    return pd.DataFrame(metrics_rows), pd.DataFrame(pred_rows), pd.DataFrame(importance_rows)


def plot_metric_comparison(metrics: pd.DataFrame) -> None:
    test = metrics[metrics["split"] == "test"].copy()
    feature_order = list(FEATURE_SETS.keys())
    target_order = TARGETS
    fig, axes = plt.subplots(2, 2, figsize=(12.4, 7.8), dpi=300, sharex=True)
    colors = {
        "conventional_counts": "#9CA3AF",
        "layout_geometry": "#4A90D9",
        "position_vector": "#D4A252",
        "static_hypergraph_summary": "#7B8794",
        "dynamic_hypergraph_summary": "#5BA58B",
        "conventional_plus_static_hypergraph": "#8F6AAE",
        "conventional_plus_dynamic_hypergraph": "#2F7F73",
        "geometry_plus_dynamic_hypergraph": "#BF616A",
        "raytrace_dynamic_hypergraph": "#72B7B2",
    }
    for ax, target in zip(axes.ravel(), target_order):
        subset = test[test["target"] == target].set_index("feature_set").reindex(feature_order)
        x = np.arange(len(feature_order))
        ax.bar(x, subset["RMSE"], color=[colors[name] for name in feature_order], width=0.72)
        ax.set_title(TARGET_LABELS[target])
        ax.set_ylabel("Test RMSE (percentage points)")
        ax.set_xticks(x)
        ax.set_xticklabels([name.replace("_", "\n") for name in feature_order], rotation=0)
        for i, value in enumerate(subset["RMSE"]):
            ax.text(i, value + max(subset["RMSE"]) * 0.025, f"{value:.2f}", ha="center", va="bottom", fontsize=7.4)
    fig.tight_layout()
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG_DIR / "surrogate_lgbm_metric_comparison.png", bbox_inches="tight")
    fig.savefig(FIG_DIR / "surrogate_lgbm_metric_comparison.pdf", bbox_inches="tight")
    plt.close(fig)


def plot_prediction_scatter(predictions: pd.DataFrame) -> None:
    feature_sets = ["conventional_counts", "dynamic_hypergraph_summary", "geometry_plus_dynamic_hypergraph"]
    if "raytrace_dynamic_hypergraph" in FEATURE_SETS:
        feature_sets = ["conventional_counts", "geometry_plus_dynamic_hypergraph", "raytrace_dynamic_hypergraph"]
    target = "annual_total_hvac_kwh_pct_change"
    subset = predictions[
        (predictions["split"] == "test")
        & (predictions["target"] == target)
        & (predictions["feature_set"].isin(feature_sets))
    ].copy()

    fig, axes = plt.subplots(1, 3, figsize=(11.4, 3.8), dpi=300, sharex=True, sharey=True)
    y_min = min(subset["y_true"].min(), subset["y_pred"].min()) - 0.15
    y_max = max(subset["y_true"].max(), subset["y_pred"].max()) + 0.15
    for ax, feature_set in zip(axes, feature_sets):
        data = subset[subset["feature_set"] == feature_set]
        ax.scatter(data["y_true"], data["y_pred"], s=24, alpha=0.72, color="#4A90D9", edgecolor="white", linewidth=0.35)
        ax.plot([y_min, y_max], [y_min, y_max], color="#111827", linestyle="--", linewidth=0.9)
        rmse = mean_squared_error(data["y_true"], data["y_pred"]) ** 0.5
        r2 = r2_score(data["y_true"], data["y_pred"])
        ax.set_title(f"{feature_set.replace('_', ' ')}\nRMSE={rmse:.2f}, R2={r2:.2f}")
        ax.set_xlabel("EnergyPlus true (%)")
        ax.set_xlim(y_min, y_max)
        ax.set_ylim(y_min, y_max)
    axes[0].set_ylabel("Predicted (%)")
    fig.suptitle("Annual total HVAC prediction on random-layout test set", fontsize=12.2, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG_DIR / "surrogate_lgbm_prediction_scatter.png", bbox_inches="tight")
    fig.savefig(FIG_DIR / "surrogate_lgbm_prediction_scatter.pdf", bbox_inches="tight")
    plt.close(fig)


def write_report(metrics: pd.DataFrame) -> None:
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    test = metrics[metrics["split"] == "test"].copy()
    typical = metrics[metrics["split"] == "typical_external"].copy()
    best_by_target = (
        test.sort_values(["target", "RMSE"])
        .groupby("target", as_index=False)
        .first()[["target", "target_label", "feature_set", "MAE", "RMSE", "R2", "Top10Overlap"]]
    )
    lines = [
        "# LightGBM Surrogate Baseline Summary",
        "",
        "## Data Split",
        "",
        "- Main training/evaluation uses 576 stratified-random layouts.",
        "- Split: 384 train, 96 validation, and 96 test layouts using a fixed 4/1/1 repeat split within each tree-count, orientation, and distance stratum.",
        "- 41 typical layouts are evaluated as an external mechanism-oriented set.",
        "",
        "## Best Test Models by Target",
        "",
    ]
    for row in best_by_target.itertuples(index=False):
        lines.append(
            f"- {row.target_label}: {row.feature_set}, "
            f"MAE={row.MAE:.3f}, RMSE={row.RMSE:.3f}, R2={row.R2:.3f}, "
            f"Top10Overlap={row.Top10Overlap:.2f}"
        )

    dynamic = test[test["feature_set"] == "dynamic_hypergraph_summary"]
    conventional = test[test["feature_set"] == "conventional_counts"]
    lines.extend(["", "## Dynamic Hypergraph vs Conventional Counts", ""])
    for target in TARGETS:
        dyn = dynamic[dynamic["target"] == target].iloc[0]
        conv = conventional[conventional["target"] == target].iloc[0]
        improvement = (conv["RMSE"] - dyn["RMSE"]) / conv["RMSE"] * 100.0 if conv["RMSE"] else 0.0
        lines.append(
            f"- {TARGET_LABELS[target]}: RMSE {conv['RMSE']:.3f} -> {dyn['RMSE']:.3f} "
            f"({improvement:+.1f}% improvement)."
        )

    typical_best = typical.sort_values(["target", "RMSE"]).groupby("target", as_index=False).first()
    lines.extend(["", "## Best External Typical-Layout Models", ""])
    for row in typical_best.itertuples(index=False):
        lines.append(f"- {row.target_label}: {row.feature_set}, RMSE={row.RMSE:.3f}, R2={row.R2:.3f}.")

    lines.extend(
        [
            "",
            "## Output Files",
            "",
            "- `outputs/tables/surrogate_lgbm_metrics.csv`",
            "- `outputs/tables/surrogate_lgbm_predictions.csv`",
            "- `outputs/tables/surrogate_lgbm_feature_importance.csv`",
            "- `outputs/figures/surrogate_lgbm_metric_comparison.png`",
            "- `outputs/figures/surrogate_lgbm_prediction_scatter.png`",
        ]
    )
    (REPORT_DIR / "surrogate_lgbm_baseline_summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    configure_style()
    df = read_data()
    metrics, predictions, importance = train_and_evaluate(df)
    TABLE_DIR.mkdir(parents=True, exist_ok=True)
    metrics.to_csv(TABLE_DIR / "surrogate_lgbm_metrics.csv", index=False, encoding="utf-8-sig")
    predictions.to_csv(TABLE_DIR / "surrogate_lgbm_predictions.csv", index=False, encoding="utf-8-sig")
    importance.to_csv(TABLE_DIR / "surrogate_lgbm_feature_importance.csv", index=False, encoding="utf-8-sig")
    plot_metric_comparison(metrics)
    plot_prediction_scatter(predictions)
    write_report(metrics)
    print(f"Wrote metrics: {TABLE_DIR / 'surrogate_lgbm_metrics.csv'}")
    print(f"Wrote predictions: {TABLE_DIR / 'surrogate_lgbm_predictions.csv'}")
    print(f"Wrote report: {REPORT_DIR / 'surrogate_lgbm_baseline_summary.md'}")


if __name__ == "__main__":
    main()
