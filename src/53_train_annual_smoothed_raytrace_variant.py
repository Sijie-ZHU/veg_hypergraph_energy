"""Train annual-smoothed raytrace surrogate variants without overwriting M0-M8.

This script compares the current ray-traced dynamic hypergraph with cleaner
annual-smoothed raytrace branches. The clean branches do not use the cumulative
geometric-potential hypergraph columns from M7; they use only flat layout
attributes and/or ray-traced overlap features.

Outputs:
- outputs/tables/annual_smoothed_raytrace_variant_metrics.csv
- outputs/tables/annual_smoothed_raytrace_variant_predictions.csv
- outputs/tables/annual_smoothed_raytrace_variant_fixed_pareto.csv
- outputs/tables/annual_smoothed_raytrace_variant_repeated_pareto_summary.csv
- outputs/reports/annual_smoothed_raytrace_variant_summary.md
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
ANNUAL_SMOOTH_CSV = (
    PROJECT_ROOT / "data" / "raytrace_hypergraph" / "layout_annual_smoothed_overlap_raytrace_summary.csv"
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
    "clean_representative_raytrace_hg",
    "annual_smoothed_raytrace_only",
    "annual_smoothed_raytrace_hg",
    "clean_current_plus_annual_smoothed_raytrace_hg",
]

VARIANT_LABELS = {
    "M1_flat_geometry": "M1 flat geometry",
    "M7_geometric_potential_hg": "M7 geometric-potential HG",
    "M8_current_raytrace_hg": "Current M8 reference",
    "clean_representative_raytrace_hg": "Clean representative ray-traced HG",
    "annual_smoothed_raytrace_only": "Annual-smoothed raytrace only",
    "annual_smoothed_raytrace_hg": "Clean annual-smoothed ray-traced HG",
    "clean_current_plus_annual_smoothed_raytrace_hg": "Clean representative + annual-smoothed HG",
}

N_REPEATS = 30
SEED_BASE = 2600


def load_baseline_module():
    spec = importlib.util.spec_from_file_location("surrogate_baselines_for_annual_smooth", BASELINE_SCRIPT)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot load {BASELINE_SCRIPT}")
    module = importlib.util.module_from_spec(spec)
    sys.modules["surrogate_baselines_for_annual_smooth"] = module
    spec.loader.exec_module(module)
    return module


sur = load_baseline_module()


def read_data() -> pd.DataFrame:
    if not ANNUAL_SMOOTH_CSV.exists():
        raise FileNotFoundError(
            f"Missing {ANNUAL_SMOOTH_CSV}. Run src/52_build_annual_smoothed_raytrace_features.py first."
        )
    base = sur.read_data().copy()
    annual = pd.read_csv(ANNUAL_SMOOTH_CSV)
    drop_cols = [col for col in ["layout_name", "sample_type", "N_tree"] if col in annual.columns]
    annual = annual.drop(columns=drop_cols, errors="ignore")
    df = base.merge(annual, on="layout_id", how="left")
    annual_cols = [col for col in df.columns if col.startswith("annual_smooth_")]
    for col in annual_cols:
        df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0.0)
    return df


def annual_feature_columns(df: pd.DataFrame) -> list[str]:
    return sorted(col for col in df.columns if col.startswith("annual_smooth_"))


def variant_feature_sets(df: pd.DataFrame) -> dict[str, tuple[list[str], list[str]]]:
    m1_num, m1_cat = sur.feature_set_columns("layout_geometry", df)
    m7_num, m7_cat = sur.feature_set_columns("geometry_plus_dynamic_hypergraph", df)
    m8_num, m8_cat = sur.feature_set_columns("raytrace_dynamic_hypergraph", df)
    annual_cols = annual_feature_columns(df)
    geometry_numeric = [col for col in sur.GEOMETRY_NUMERIC if col in df.columns]
    geometry_categorical = [col for col in sur.GEOMETRY_CATEGORICAL if col in df.columns]
    overlap_cols = sorted(col for col in df.columns if col.startswith(sur.OVERLAP_RAYTRACE_PREFIX))
    return {
        "M1_flat_geometry": (m1_num, m1_cat),
        "M7_geometric_potential_hg": (m7_num, m7_cat),
        "M8_current_raytrace_hg": (m8_num, m8_cat),
        "clean_representative_raytrace_hg": (
            list(dict.fromkeys(geometry_numeric + overlap_cols)),
            geometry_categorical,
        ),
        "annual_smoothed_raytrace_only": (annual_cols, []),
        "annual_smoothed_raytrace_hg": (
            list(dict.fromkeys(geometry_numeric + annual_cols)),
            geometry_categorical,
        ),
        "clean_current_plus_annual_smoothed_raytrace_hg": (
            list(dict.fromkeys(geometry_numeric + overlap_cols + annual_cols)),
            geometry_categorical,
        ),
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


def pareto_f1(df: pd.DataFrame, predictions: dict[str, list[np.ndarray]], split_idx: pd.Index) -> pd.DataFrame:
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
    return pd.DataFrame(rows)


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
                            "y_pred": float(y_pred[list(split_idx).index(idx)]),
                            "residual": float(y_pred[list(split_idx).index(idx)] - true),
                        }
                    )

    fixed_pareto = pareto_f1(df, test_objective_predictions, test_idx)
    fixed_pareto["split"] = "test"
    return pd.DataFrame(metrics_rows), pd.DataFrame(pred_rows), fixed_pareto, pd.DataFrame(feature_rows)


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

    def fmt(value: object) -> str:
        if isinstance(value, (float, np.floating)):
            return format(float(value), floatfmt)
        return str(value)

    rows = [[fmt(value) for value in row] for row in flat.to_numpy()]
    header = [str(col) for col in flat.columns]
    widths = [len(col) for col in header]
    for row in rows:
        widths = [max(width, len(cell)) for width, cell in zip(widths, row)]
    lines = [
        "| " + " | ".join(col.ljust(width) for col, width in zip(header, widths)) + " |",
        "| " + " | ".join("-" * width for width in widths) + " |",
    ]
    lines.extend("| " + " | ".join(cell.ljust(width) for cell, width in zip(row, widths)) + " |" for row in rows)
    return "\n".join(lines)


def write_report(metrics: pd.DataFrame, fixed_pareto: pd.DataFrame, repeat_summary: pd.DataFrame, features: pd.DataFrame) -> None:
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    test = metrics[metrics["split"].eq("test")].copy()
    rmse_table = test.pivot_table(index=["feature_set", "feature_label"], columns="target_label", values="RMSE").reset_index()
    best_total = test[test["target"].eq("annual_total_hvac_kwh_pct_change")].sort_values("RMSE").iloc[0]
    best_peak = test[test["target"].eq("peak_cooling_kw_pct_change")].sort_values("RMSE").iloc[0]
    best_pareto = repeat_summary.sort_values("pareto_f1_mean", ascending=False).iloc[0]

    lines = [
        "# Annual-smoothed raytrace surrogate variant",
        "",
        "## Purpose",
        "",
        "This non-overwriting experiment tests whether annual-smoothed ray-tracing features improve the current representative-time ray-traced dynamic hypergraph. The new features summarize occupied solar hours, cooling/heating/transition seasons, and the no-tree baseline top 5% cooling-load hours.",
        "",
        "## Fixed-split test RMSE",
        "",
        markdown_table(rmse_table, ".4f"),
        "",
        "## Fixed-split Pareto consistency",
        "",
        markdown_table(fixed_pareto[["feature_label", "pareto_precision", "pareto_recall", "pareto_f1", "n_pred_pareto"]], ".3f"),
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
        "",
        "## Feature counts",
        "",
        markdown_table(features[["feature_label", "n_numeric_features", "n_categorical_features"]]),
    ]
    (REPORT_DIR / "annual_smoothed_raytrace_variant_summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    TABLE_DIR.mkdir(parents=True, exist_ok=True)
    df = read_data()
    metrics, predictions, fixed_pareto, features = fixed_split_evaluation(df)
    repeated, repeat_summary = repeated_pareto_evaluation(df)

    metrics.to_csv(TABLE_DIR / "annual_smoothed_raytrace_variant_metrics.csv", index=False, encoding="utf-8-sig")
    predictions.to_csv(TABLE_DIR / "annual_smoothed_raytrace_variant_predictions.csv", index=False, encoding="utf-8-sig")
    fixed_pareto.to_csv(TABLE_DIR / "annual_smoothed_raytrace_variant_fixed_pareto.csv", index=False, encoding="utf-8-sig")
    features.to_csv(TABLE_DIR / "annual_smoothed_raytrace_variant_features.csv", index=False, encoding="utf-8-sig")
    repeated.to_csv(TABLE_DIR / "annual_smoothed_raytrace_variant_repeated_pareto_results.csv", index=False, encoding="utf-8-sig")
    repeat_summary.to_csv(TABLE_DIR / "annual_smoothed_raytrace_variant_repeated_pareto_summary.csv", index=False, encoding="utf-8-sig")
    write_report(metrics, fixed_pareto, repeat_summary, features)

    print("Fixed-split test RMSE:")
    print(metrics[metrics["split"].eq("test")].pivot_table(index="feature_label", columns="target_label", values="RMSE").round(4).to_string())
    print("\nRepeated Pareto F1:")
    print(repeat_summary[["feature_label", "pareto_f1_mean", "pareto_f1_std"]].round(4).to_string(index=False))
    print(f"\nWrote report: {REPORT_DIR / 'annual_smoothed_raytrace_variant_summary.md'}")


if __name__ == "__main__":
    main()
