"""Repeated-split Pareto consistency diagnostics for M0-M8.

The single fixed 4/1/1 split is useful for reproducible predictions, but
Pareto-set F1 can move noticeably when only a few nondominated layouts change.
This script repeats the stratified split with different seeds and reports the
mean and standard deviation of Pareto precision, recall, and F1.

Outputs:
- outputs/tables/surrogate_pareto_repeated_split_results.csv
- outputs/tables/surrogate_pareto_repeated_split_summary.csv
- outputs/reports/surrogate_pareto_repeated_split_summary.md
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import mean_squared_error


PROJECT_ROOT = Path(__file__).resolve().parents[1]
BASELINE_SCRIPT = PROJECT_ROOT / "src" / "25_train_surrogate_baselines.py"
TABLE_DIR = PROJECT_ROOT / "outputs" / "tables"
REPORT_DIR = PROJECT_ROOT / "outputs" / "reports"

FEATURE_ORDER = [
    "conventional_counts",
    "layout_geometry",
    "position_vector",
    "static_hypergraph_summary",
    "dynamic_hypergraph_summary",
    "conventional_plus_static_hypergraph",
    "conventional_plus_dynamic_hypergraph",
    "geometry_plus_dynamic_hypergraph",
    "raytrace_dynamic_hypergraph",
]

MODEL_IDS = {
    "conventional_counts": "M0",
    "layout_geometry": "M1",
    "position_vector": "M2",
    "static_hypergraph_summary": "M3",
    "dynamic_hypergraph_summary": "M4",
    "conventional_plus_static_hypergraph": "M5",
    "conventional_plus_dynamic_hypergraph": "M6",
    "geometry_plus_dynamic_hypergraph": "M7",
    "raytrace_dynamic_hypergraph": "M8",
}

MODEL_NAMES = {
    "conventional_counts": "Conventional layout descriptors",
    "layout_geometry": "Geometry-enhanced layout descriptors",
    "position_vector": "Fixed candidate-position encoding",
    "static_hypergraph_summary": "Static hypergraph descriptors",
    "dynamic_hypergraph_summary": "Dynamic hypergraph descriptors",
    "conventional_plus_static_hypergraph": "Conventional descriptors + static hypergraph",
    "conventional_plus_dynamic_hypergraph": "Conventional descriptors + dynamic hypergraph",
    "geometry_plus_dynamic_hypergraph": "Geometric-potential dynamic hypergraph",
    "raytrace_dynamic_hypergraph": "Ray-traced dynamic hypergraph",
}

OBJECTIVES = [
    "annual_total_hvac_kwh_pct_change",
    "peak_cooling_kw_pct_change",
    "annual_heating_kwh_pct_change",
]

N_REPEATS = 30
SEED_BASE = 1000


def load_baseline_module():
    spec = importlib.util.spec_from_file_location("surrogate_baselines_repeated_pareto", BASELINE_SCRIPT)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot load {BASELINE_SCRIPT}")
    module = importlib.util.module_from_spec(spec)
    sys.modules["surrogate_baselines_repeated_pareto"] = module
    spec.loader.exec_module(module)
    return module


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


def pareto_mask(values: np.ndarray) -> np.ndarray:
    keep = np.ones(values.shape[0], dtype=bool)
    for i in range(values.shape[0]):
        dominated = np.all(values <= values[i], axis=1) & np.any(values < values[i], axis=1)
        dominated[i] = False
        keep[i] = not np.any(dominated)
    return keep


def run_repeated_diagnostics() -> tuple[pd.DataFrame, pd.DataFrame]:
    baseline = load_baseline_module()
    df = baseline.read_data()
    random_df = df[df["sample_type"] == "random_stratified"].copy()
    rows: list[dict[str, object]] = []

    for repeat in range(N_REPEATS):
        train_idx, _, test_idx = stratified_split(random_df, SEED_BASE + repeat)
        true_values = df.loc[test_idx, OBJECTIVES].to_numpy(dtype=float)
        true_ids = set(df.loc[test_idx[pareto_mask(true_values)], "layout_id"])

        for feature_set in FEATURE_ORDER:
            numeric_features, categorical_features = baseline.feature_set_columns(feature_set, df)
            features = numeric_features + categorical_features
            pred_columns = []
            rmse_by_target = {}

            for target in OBJECTIVES:
                model = baseline.make_model(numeric_features, categorical_features)
                model.named_steps["model"].set_params(random_state=baseline.RANDOM_STATE + repeat)
                model.fit(df.loc[train_idx, features], df.loc[train_idx, target])
                prediction = model.predict(df.loc[test_idx, features])
                pred_columns.append(prediction)
                rmse_by_target[target] = mean_squared_error(df.loc[test_idx, target], prediction) ** 0.5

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
                    "feature_set": feature_set,
                    "model_id": MODEL_IDS[feature_set],
                    "model": MODEL_NAMES[feature_set],
                    "n_test": len(test_idx),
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
        results.groupby(["feature_set", "model_id", "model"], as_index=False)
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
    order = {name: i for i, name in enumerate(FEATURE_ORDER)}
    summary["model_order"] = summary["feature_set"].map(order)
    summary = summary.sort_values("model_order")
    return results, summary


def write_report(summary: pd.DataFrame) -> None:
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    best = summary.sort_values("pareto_f1_mean", ascending=False).iloc[0]
    lines = [
        "# Repeated-split Pareto consistency",
        "",
        f"- Repeats: {N_REPEATS}.",
        "- Each repeat uses the same stratified 4/1/1 split logic, but a different random seed within every sampling stratum.",
        "- Pareto objectives: annual total HVAC change, peak cooling change, and heating-energy change.",
        f"- Best mean Pareto F1: {best['model_id']} ({best['model']}), {best['pareto_f1_mean']:.3f} +/- {best['pareto_f1_std']:.3f}.",
        "",
        "## Model summary",
        "",
    ]
    for row in summary.itertuples(index=False):
        lines.append(
            f"- {row.model_id}: F1={row.pareto_f1_mean:.3f} +/- {row.pareto_f1_std:.3f}, "
            f"precision={row.pareto_precision_mean:.3f}, recall={row.pareto_recall_mean:.3f}."
        )
    lines.extend(
        [
            "",
            "## Files",
            "",
            "- outputs/tables/surrogate_pareto_repeated_split_results.csv",
            "- outputs/tables/surrogate_pareto_repeated_split_summary.csv",
        ]
    )
    (REPORT_DIR / "surrogate_pareto_repeated_split_summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    TABLE_DIR.mkdir(parents=True, exist_ok=True)
    results, summary = run_repeated_diagnostics()
    results.to_csv(TABLE_DIR / "surrogate_pareto_repeated_split_results.csv", index=False, encoding="utf-8-sig")
    summary.to_csv(TABLE_DIR / "surrogate_pareto_repeated_split_summary.csv", index=False, encoding="utf-8-sig")
    write_report(summary)
    print(f"Wrote repeated Pareto results: {TABLE_DIR / 'surrogate_pareto_repeated_split_results.csv'}")
    print(f"Wrote repeated Pareto summary: {TABLE_DIR / 'surrogate_pareto_repeated_split_summary.csv'}")


if __name__ == "__main__":
    main()
