"""Train M7 variants with heating-solar-contribution ray-tracing features.

This is a non-overwriting diagnostic branch. It compares the current M7 with
the older heating-load-weighted features and the new heating-solar contribution
features, where winter hours are emphasized only when they have both baseline
heating demand and substantial available solar gains.

Outputs:
- outputs/tables/heating_solar_contribution_variant_metrics.csv
- outputs/tables/heating_solar_contribution_variant_fixed_pareto.csv
- outputs/tables/heating_solar_contribution_variant_features.csv
- outputs/tables/heating_solar_contribution_variant_repeated_pareto_summary.csv
- outputs/reports/heating_solar_contribution_variant_summary.md
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


PROJECT_ROOT = Path(__file__).resolve().parents[1]
REP_SCRIPT = PROJECT_ROOT / "src" / "54_representative_model_comparison.py"
HEATING_WEIGHTED_CSV = (
    PROJECT_ROOT / "data" / "raytrace_hypergraph" / "layout_heating_weighted_overlap_raytrace_summary.csv"
)
HEATING_SOLAR_CSV = (
    PROJECT_ROOT / "data" / "raytrace_hypergraph" / "layout_heating_solar_contribution_raytrace_summary.csv"
)
TABLE_DIR = PROJECT_ROOT / "outputs" / "tables"
REPORT_DIR = PROJECT_ROOT / "outputs" / "reports"

OBJECTIVES = [
    "annual_total_hvac_kwh_pct_change",
    "peak_cooling_kw_pct_change",
    "annual_heating_kwh_pct_change",
]

VARIANT_ORDER = [
    "M7_annual_smoothed",
    "M7_heating_load_plus",
    "M7_heating_solar_plus",
    "M7_multiscale_solar_plus",
]

VARIANT_LABELS = {
    "M7_annual_smoothed": "M7 annual-smoothed ray-traced HG",
    "M7_heating_load_plus": "M7 + heating-load-weighted winter HG",
    "M7_heating_solar_plus": "M7 + heating-solar-contribution HG",
    "M7_multiscale_solar_plus": "M7 + representative + heating-solar HG",
}

N_REPEATS = 30
SEED_BASE = 4300


def load_rep_module():
    spec = importlib.util.spec_from_file_location("representative_models_for_heating_solar_plus", REP_SCRIPT)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot load {REP_SCRIPT}")
    module = importlib.util.module_from_spec(spec)
    sys.modules["representative_models_for_heating_solar_plus"] = module
    spec.loader.exec_module(module)
    return module


rep = load_rep_module()


def read_data() -> pd.DataFrame:
    if not HEATING_SOLAR_CSV.exists():
        raise FileNotFoundError(
            f"Missing {HEATING_SOLAR_CSV}. Run src/59_build_heating_solar_contribution_raytrace_features.py first."
        )
    df = rep.read_data().copy()

    if HEATING_WEIGHTED_CSV.exists():
        weighted = pd.read_csv(HEATING_WEIGHTED_CSV)
        drop_cols = [col for col in ["layout_name", "sample_type", "N_tree"] if col in weighted.columns]
        df = df.merge(weighted.drop(columns=drop_cols, errors="ignore"), on="layout_id", how="left")

    solar = pd.read_csv(HEATING_SOLAR_CSV)
    drop_cols = [col for col in ["layout_name", "sample_type", "N_tree"] if col in solar.columns]
    df = df.merge(solar.drop(columns=drop_cols, errors="ignore"), on="layout_id", how="left")

    for prefix in ["heating_weighted_", "heating_solar_"]:
        for col in [col for col in df.columns if col.startswith(prefix)]:
            df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0.0)
    return df


def variant_feature_sets(df: pd.DataFrame) -> dict[str, tuple[list[str], list[str]]]:
    fs = rep.feature_sets(df)
    geometry_numeric = [col for col in rep.sur.GEOMETRY_NUMERIC if col in df.columns]
    geometry_categorical = [col for col in rep.sur.GEOMETRY_CATEGORICAL if col in df.columns]
    overlap_cols = sorted(col for col in df.columns if col.startswith(rep.sur.OVERLAP_RAYTRACE_PREFIX))
    annual_cols = sorted(col for col in df.columns if col.startswith("annual_smooth_"))
    heating_weighted_cols = sorted(col for col in df.columns if col.startswith("heating_weighted_"))
    heating_solar_cols = sorted(col for col in df.columns if col.startswith("heating_solar_"))
    return {
        "M7_annual_smoothed": fs["annual_smoothed_raytrace_hg"],
        "M7_heating_load_plus": (
            list(dict.fromkeys(geometry_numeric + annual_cols + heating_weighted_cols)),
            geometry_categorical,
        ),
        "M7_heating_solar_plus": (
            list(dict.fromkeys(geometry_numeric + annual_cols + heating_solar_cols)),
            geometry_categorical,
        ),
        "M7_multiscale_solar_plus": (
            list(dict.fromkeys(geometry_numeric + overlap_cols + annual_cols + heating_solar_cols)),
            geometry_categorical,
        ),
    }


def evaluate(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    return {
        "MAE": float(mean_absolute_error(y_true, y_pred)),
        "RMSE": float(mean_squared_error(y_true, y_pred) ** 0.5),
        "R2": float(r2_score(y_true, y_pred)),
        "Top10Overlap": float(rep.sur.topk_overlap(y_true, y_pred, k=10)),
    }


def pareto_mask(values: np.ndarray) -> np.ndarray:
    keep = np.ones(values.shape[0], dtype=bool)
    for i in range(values.shape[0]):
        dominated = np.all(values <= values[i], axis=1) & np.any(values < values[i], axis=1)
        dominated[i] = False
        keep[i] = not np.any(dominated)
    return keep


def fixed_split_evaluation(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    random_df = df[df["sample_type"].eq("random_stratified")].copy()
    train_idx, val_idx, test_idx = rep.sur.stratified_random_split(random_df)
    fs = variant_feature_sets(df)
    metrics_rows: list[dict[str, object]] = []
    feature_rows: list[dict[str, object]] = []
    test_preds: dict[str, list[np.ndarray]] = {variant: [] for variant in VARIANT_ORDER}

    for variant in VARIANT_ORDER:
        numeric_features, categorical_features = fs[variant]
        features = numeric_features + categorical_features
        feature_rows.append(
            {
                "feature_set": variant,
                "feature_label": VARIANT_LABELS[variant],
                "n_numeric_features": len(numeric_features),
                "n_categorical_features": len(categorical_features),
            }
        )
        for target in rep.sur.TARGETS:
            model = rep.sur.make_model(numeric_features, categorical_features)
            model.fit(df.loc[train_idx, features], df.loc[train_idx, target])
            for split_name, split_idx in [("validation", val_idx), ("test", test_idx)]:
                y_true = df.loc[split_idx, target].to_numpy(dtype=float)
                y_pred = model.predict(df.loc[split_idx, features])
                if split_name == "test" and target in OBJECTIVES:
                    test_preds[variant].append(y_pred)
                metrics_rows.append(
                    {
                        "feature_set": variant,
                        "feature_label": VARIANT_LABELS[variant],
                        "target": target,
                        "target_label": rep.sur.TARGET_LABELS[target],
                        "split": split_name,
                        "n_samples": len(split_idx),
                        "n_numeric_features": len(numeric_features),
                        "n_categorical_features": len(categorical_features),
                        **evaluate(y_true, y_pred),
                    }
                )

    true_values = df.loc[test_idx, OBJECTIVES].to_numpy(dtype=float)
    true_ids = set(df.loc[test_idx[pareto_mask(true_values)], "layout_id"])
    pareto_rows: list[dict[str, object]] = []
    for variant, pred_columns in test_preds.items():
        pred_values = np.column_stack(pred_columns)
        pred_ids = set(df.loc[test_idx[pareto_mask(pred_values)], "layout_id"])
        intersection = len(true_ids & pred_ids)
        precision = intersection / len(pred_ids) if pred_ids else np.nan
        recall = intersection / len(true_ids) if true_ids else np.nan
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else np.nan
        pareto_rows.append(
            {
                "feature_set": variant,
                "feature_label": VARIANT_LABELS[variant],
                "pareto_precision": precision,
                "pareto_recall": recall,
                "pareto_f1": f1,
            }
        )
    return pd.DataFrame(metrics_rows), pd.DataFrame(pareto_rows), pd.DataFrame(feature_rows)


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
    random_df = df[df["sample_type"].eq("random_stratified")].copy()
    fs = variant_feature_sets(df)
    rows: list[dict[str, object]] = []
    for repeat in range(N_REPEATS):
        train_idx, _, test_idx = stratified_split(random_df, SEED_BASE + repeat)
        true_values = df.loc[test_idx, OBJECTIVES].to_numpy(dtype=float)
        true_ids = set(df.loc[test_idx[pareto_mask(true_values)], "layout_id"])
        for variant in VARIANT_ORDER:
            numeric_features, categorical_features = fs[variant]
            features = numeric_features + categorical_features
            pred_columns = []
            rmse_by_target: dict[str, float] = {}
            for target in OBJECTIVES:
                model = rep.sur.make_model(numeric_features, categorical_features)
                model.named_steps["model"].set_params(random_state=rep.sur.RANDOM_STATE + repeat)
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
    order = {variant: idx for idx, variant in enumerate(VARIANT_ORDER)}
    summary["model_order"] = summary["feature_set"].map(order)
    return results, summary.sort_values("model_order")


def markdown_table(df: pd.DataFrame, floatfmt: str = ".4f") -> str:
    flat = df.copy()
    flat.columns = [str(col) for col in flat.columns]
    rows = []
    for row in flat.to_numpy():
        formatted = []
        for value in row:
            if isinstance(value, (float, np.floating)):
                formatted.append(format(float(value), floatfmt))
            else:
                formatted.append(str(value))
        rows.append(formatted)
    header = list(flat.columns)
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
    rmse = test.pivot_table(index=["feature_set", "feature_label"], columns="target_label", values="RMSE").reset_index()
    best_heating = repeat_summary.sort_values("rmse_heating_mean").iloc[0]
    lines = [
        "# Heating-solar-contribution raytrace variant",
        "",
        "## Fixed-split test RMSE",
        "",
        markdown_table(rmse, ".4f"),
        "",
        "## Fixed-split Pareto",
        "",
        markdown_table(fixed_pareto, ".3f"),
        "",
        "## Repeated-split summary",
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
                    "rmse_heating_std",
                ]
            ],
            ".4f",
        ),
        "",
        "## Feature counts",
        "",
        markdown_table(features),
        "",
        "## Interpretation",
        "",
        f"- Best repeated heating RMSE: {best_heating['feature_label']} ({best_heating['rmse_heating_mean']:.4f} +/- {best_heating['rmse_heating_std']:.4f}).",
    ]
    (REPORT_DIR / "heating_solar_contribution_variant_summary.md").write_text(
        "\n".join(lines) + "\n", encoding="utf-8"
    )


def main() -> None:
    TABLE_DIR.mkdir(parents=True, exist_ok=True)
    df = read_data()
    metrics, fixed_pareto, features = fixed_split_evaluation(df)
    repeated, repeat_summary = repeated_pareto_evaluation(df)

    metrics.to_csv(TABLE_DIR / "heating_solar_contribution_variant_metrics.csv", index=False, encoding="utf-8-sig")
    fixed_pareto.to_csv(TABLE_DIR / "heating_solar_contribution_variant_fixed_pareto.csv", index=False, encoding="utf-8-sig")
    features.to_csv(TABLE_DIR / "heating_solar_contribution_variant_features.csv", index=False, encoding="utf-8-sig")
    repeated.to_csv(TABLE_DIR / "heating_solar_contribution_variant_repeated_pareto_results.csv", index=False, encoding="utf-8-sig")
    repeat_summary.to_csv(TABLE_DIR / "heating_solar_contribution_variant_repeated_pareto_summary.csv", index=False, encoding="utf-8-sig")
    write_report(metrics, fixed_pareto, repeat_summary, features)

    print("Fixed-split test RMSE:")
    print(metrics[metrics["split"].eq("test")].pivot_table(index="feature_label", columns="target_label", values="RMSE").round(4).to_string())
    print("\nRepeated summary:")
    print(
        repeat_summary[
            ["feature_label", "rmse_heating_mean", "rmse_heating_std", "rmse_total_hvac_mean", "rmse_peak_cooling_mean", "pareto_f1_mean"]
        ]
        .round(4)
        .to_string(index=False)
    )
    print(f"\nWrote report: {REPORT_DIR / 'heating_solar_contribution_variant_summary.md'}")


if __name__ == "__main__":
    main()
