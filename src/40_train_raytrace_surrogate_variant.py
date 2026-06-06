"""Train non-overwriting raytrace-feature surrogate variants.

This script compares the current cumulative-geometric dynamic-hypergraph model
with two raytrace branches:

- M7_cumulative_geometric: existing geometry + cumulative dynamic hypergraph.
- M8_raytrace_only: layout geometry + representative-time raytrace features.
- M9_overlap_raytrace: layout geometry + tree-count overlap raytrace features.

Outputs are written with raytrace_variant names and do not overwrite the main
surrogate tables or optimization results.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAYTRACE_SUMMARY_CSV = PROJECT_ROOT / "data" / "raytrace_hypergraph" / "layout_raytrace_summary.csv"
OVERLAP_RAYTRACE_SUMMARY_CSV = PROJECT_ROOT / "data" / "raytrace_hypergraph" / "layout_overlap_tree_raytrace_summary.csv"
TABLE_DIR = PROJECT_ROOT / "outputs" / "tables"
FIG_DIR = PROJECT_ROOT / "outputs" / "figures"
REPORT_DIR = PROJECT_ROOT / "outputs" / "reports"


def load_surrogate_module():
    path = PROJECT_ROOT / "src" / "25_train_surrogate_baselines.py"
    spec = importlib.util.spec_from_file_location("surrogate_baselines_for_raytrace", path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot import {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules["surrogate_baselines_for_raytrace"] = module
    spec.loader.exec_module(module)
    return module


sur = load_surrogate_module()

OBJECTIVE_TARGETS = [
    "annual_total_hvac_kwh_pct_change",
    "peak_cooling_kw_pct_change",
    "annual_heating_kwh_pct_change",
]

VARIANT_LABELS = {
    "M7_cumulative_geometric": "M7 cumulative geometric",
    "M8_raytrace_only": "M8 raytrace only",
    "M9_overlap_raytrace": "M9 tree-overlap raytrace",
}


def configure_style() -> None:
    plt.rcParams.update(
        {
            "figure.dpi": 300,
            "savefig.dpi": 300,
            "font.family": "DejaVu Sans",
            "axes.titlesize": 12,
            "axes.labelsize": 10.5,
            "xtick.labelsize": 9.5,
            "ytick.labelsize": 9.5,
            "legend.fontsize": 9.5,
            "axes.grid": True,
            "grid.color": "#e5e7eb",
            "grid.linewidth": 0.6,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )


def read_data() -> pd.DataFrame:
    if not RAYTRACE_SUMMARY_CSV.exists():
        raise FileNotFoundError(RAYTRACE_SUMMARY_CSV)
    if not OVERLAP_RAYTRACE_SUMMARY_CSV.exists():
        raise FileNotFoundError(OVERLAP_RAYTRACE_SUMMARY_CSV)
    base = sur.read_data().copy()
    ray = pd.read_csv(RAYTRACE_SUMMARY_CSV)
    drop_cols = [col for col in ["layout_name", "sample_type", "N_tree"] if col in ray.columns]
    ray_features = ray.drop(columns=drop_cols, errors="ignore")
    df = base.merge(ray_features, on="layout_id", how="left")
    overlap = pd.read_csv(OVERLAP_RAYTRACE_SUMMARY_CSV)
    overlap_features = overlap.drop(columns=drop_cols, errors="ignore")
    df = df.merge(overlap_features, on="layout_id", how="left")
    ray_cols = [col for col in df.columns if col.startswith("raytrace_")]
    overlap_cols = [col for col in df.columns if col.startswith("overlap_raytrace_")]
    for col in ray_cols + overlap_cols:
        df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0.0)
    return df


def variant_feature_sets(df: pd.DataFrame) -> dict[str, tuple[list[str], list[str]]]:
    main_numeric, main_categorical = sur.feature_set_columns("geometry_plus_dynamic_hypergraph", df)
    ray_numeric = sorted(col for col in df.columns if col.startswith("raytrace_"))
    overlap_numeric = sorted(col for col in df.columns if col.startswith("overlap_raytrace_"))
    geometry_numeric = [col for col in sur.GEOMETRY_NUMERIC if col in df.columns]
    geometry_categorical = [col for col in sur.GEOMETRY_CATEGORICAL if col in df.columns]
    return {
        "M7_cumulative_geometric": (main_numeric, main_categorical),
        "M8_raytrace_only": (list(dict.fromkeys(geometry_numeric + ray_numeric)), geometry_categorical),
        "M9_overlap_raytrace": (list(dict.fromkeys(geometry_numeric + overlap_numeric)), geometry_categorical),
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


def pareto_scores(df: pd.DataFrame, pred_df: pd.DataFrame, split_name: str, split_idx: pd.Index) -> list[dict[str, object]]:
    rows = []
    true_values = df.loc[split_idx, OBJECTIVE_TARGETS].to_numpy(dtype=float)
    true_mask = pareto_mask(true_values)
    true_ids = set(df.loc[split_idx[true_mask], "layout_id"])
    for variant in pred_df["feature_set"].unique():
        pivot = (
            pred_df[
                (pred_df["feature_set"] == variant)
                & (pred_df["target"].isin(OBJECTIVE_TARGETS))
                & (pred_df["split"] == split_name)
            ]
            .pivot(index="layout_id", columns="target", values="y_pred")
            .reindex(df.loc[split_idx, "layout_id"])
        )
        pred_mask = pareto_mask(pivot[OBJECTIVE_TARGETS].to_numpy(dtype=float))
        pred_ids = set(pivot.index[pred_mask])
        intersection = len(true_ids & pred_ids)
        precision = intersection / len(pred_ids) if pred_ids else np.nan
        recall = intersection / len(true_ids) if true_ids else np.nan
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else np.nan
        rows.append(
            {
                "feature_set": variant,
                "split": split_name,
                "n_true_pareto": len(true_ids),
                "n_pred_pareto": len(pred_ids),
                "precision": precision,
                "recall": recall,
                "f1": f1,
            }
        )
    return rows


def train_variants(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    random_df = df[df["sample_type"] == "random_stratified"].copy()
    typical_idx = df[df["sample_type"] == "typical"].index
    train_idx, val_idx, test_idx = sur.stratified_random_split(random_df)
    split_items = [
        ("validation", val_idx),
        ("test", test_idx),
        ("typical_external", typical_idx),
    ]

    metrics_rows: list[dict[str, object]] = []
    pred_rows: list[dict[str, object]] = []
    feature_rows: list[dict[str, object]] = []

    for variant, (numeric_features, categorical_features) in variant_feature_sets(df).items():
        features = numeric_features + categorical_features
        feature_rows.append(
            {
                "feature_set": variant,
                "n_numeric_features": len(numeric_features),
                "n_categorical_features": len(categorical_features),
                "numeric_features": ";".join(numeric_features),
                "categorical_features": ";".join(categorical_features),
            }
        )
        for target in sur.TARGETS:
            model = sur.make_model(numeric_features, categorical_features)
            model.fit(df.loc[train_idx, features], df.loc[train_idx, target])
            for split_name, split_idx in split_items:
                if len(split_idx) == 0:
                    continue
                y_true = df.loc[split_idx, target].to_numpy(dtype=float)
                y_pred = model.predict(df.loc[split_idx, features])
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

    predictions = pd.DataFrame(pred_rows)
    pareto_rows = []
    pareto_rows.extend(pareto_scores(df, predictions, "test", test_idx))
    pareto_rows.extend(pareto_scores(df, predictions, "typical_external", typical_idx))
    return pd.DataFrame(metrics_rows), predictions, pd.DataFrame(pareto_rows), pd.DataFrame(feature_rows)


def plot_variant_comparison(metrics: pd.DataFrame, pareto: pd.DataFrame) -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    colors = {
        "M7_cumulative_geometric": "#4C78A8",
        "M8_raytrace_only": "#72B7B2",
        "M9_overlap_raytrace": "#E45756",
    }
    order = list(VARIANT_LABELS)
    fig, axes = plt.subplots(1, 3, figsize=(10.8, 3.3), dpi=300)

    for ax, target, title in [
        (axes[0], "annual_total_hvac_kwh_pct_change", "Total HVAC"),
        (axes[1], "peak_cooling_kw_pct_change", "Peak cooling"),
    ]:
        sub = metrics[(metrics["split"] == "test") & (metrics["target"] == target)].set_index("feature_set").reindex(order)
        x = np.arange(len(order))
        ax.bar(x, sub["RMSE"], color=[colors[name] for name in order], width=0.68)
        ax.set_title(title)
        ax.set_ylabel("Test RMSE (percentage points)")
        ax.set_xticks(x)
        ax.set_xticklabels(["M7", "M8", "M9"])
        for i, value in enumerate(sub["RMSE"]):
            ax.text(i, value + max(sub["RMSE"]) * 0.035, f"{value:.3f}", ha="center", va="bottom", fontsize=8.5)

    sub = pareto[pareto["split"] == "test"].set_index("feature_set").reindex(order)
    x = np.arange(len(order))
    axes[2].bar(x, sub["f1"], color=[colors[name] for name in order], width=0.68)
    axes[2].set_title("Pareto-set consistency")
    axes[2].set_ylabel("Test Pareto F1")
    axes[2].set_ylim(0, 1.0)
    axes[2].set_xticks(x)
    axes[2].set_xticklabels(["M7", "M8", "M9"])
    for i, value in enumerate(sub["f1"]):
        axes[2].text(i, value + 0.025, f"{value:.2f}", ha="center", va="bottom", fontsize=8.5)

    handles = [plt.Rectangle((0, 0), 1, 1, color=colors[name]) for name in order]
    labels = [VARIANT_LABELS[name] for name in order]
    fig.legend(handles, labels, loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.5, -0.05))
    fig.tight_layout(rect=(0, 0.12, 1, 1))
    fig.savefig(FIG_DIR / "nature_surrogate_raytrace_variant_comparison.png", bbox_inches="tight")
    fig.savefig(FIG_DIR / "nature_surrogate_raytrace_variant_comparison.pdf", bbox_inches="tight")
    plt.close(fig)


def write_report(metrics: pd.DataFrame, pareto: pd.DataFrame, features: pd.DataFrame) -> None:
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    test = metrics[metrics["split"] == "test"].copy()
    targets = ["annual_total_hvac_kwh_pct_change", "peak_cooling_kw_pct_change"]
    lines = [
        "# Raytrace surrogate variant summary",
        "",
        "This is a non-overwriting experimental branch. M9 uses tree-count layout-level overlap raytrace features rather than additive single-tree raytrace sums.",
        "",
        "## Feature variants",
        "",
    ]
    for row in features.itertuples(index=False):
        lines.append(
            f"- {row.feature_set}: {row.n_numeric_features} numeric features and "
            f"{row.n_categorical_features} categorical features."
        )
    lines.extend(["", "## Test performance", ""])
    for target in targets:
        lines.append(f"### {sur.TARGET_LABELS[target]}")
        sub = test[test["target"] == target].sort_values("RMSE")
        for row in sub.itertuples(index=False):
            lines.append(f"- {row.feature_set}: RMSE={row.RMSE:.3f}, R2={row.R2:.3f}, Top10={row.Top10Overlap:.2f}.")
        lines.append("")
    lines.append("## Pareto consistency")
    for row in pareto[pareto["split"] == "test"].sort_values("f1", ascending=False).itertuples(index=False):
        lines.append(
            f"- {row.feature_set}: F1={row.f1:.3f}, precision={row.precision:.3f}, recall={row.recall:.3f}."
        )
    lines.extend(
        [
            "",
            "## Files",
            "",
            "- data/raytrace_hypergraph/layout_raytrace_summary.csv",
            "- data/raytrace_hypergraph/layout_overlap_tree_raytrace_summary.csv",
            "- outputs/tables/surrogate_raytrace_variant_metrics.csv",
            "- outputs/tables/surrogate_raytrace_variant_predictions.csv",
            "- outputs/tables/surrogate_raytrace_variant_pareto.csv",
            "- outputs/tables/surrogate_raytrace_variant_features.csv",
            "- outputs/figures/nature_surrogate_raytrace_variant_comparison.png",
        ]
    )
    (REPORT_DIR / "surrogate_raytrace_variant_summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    configure_style()
    df = read_data()
    metrics, predictions, pareto, features = train_variants(df)
    TABLE_DIR.mkdir(parents=True, exist_ok=True)
    metrics.to_csv(TABLE_DIR / "surrogate_raytrace_variant_metrics.csv", index=False, encoding="utf-8-sig")
    predictions.to_csv(TABLE_DIR / "surrogate_raytrace_variant_predictions.csv", index=False, encoding="utf-8-sig")
    pareto.to_csv(TABLE_DIR / "surrogate_raytrace_variant_pareto.csv", index=False, encoding="utf-8-sig")
    features.to_csv(TABLE_DIR / "surrogate_raytrace_variant_features.csv", index=False, encoding="utf-8-sig")
    plot_variant_comparison(metrics, pareto)
    write_report(metrics, pareto, features)
    print(f"Wrote metrics: {TABLE_DIR / 'surrogate_raytrace_variant_metrics.csv'}")
    print(f"Wrote Pareto: {TABLE_DIR / 'surrogate_raytrace_variant_pareto.csv'}")
    print(f"Wrote figure: {FIG_DIR / 'nature_surrogate_raytrace_variant_comparison.png'}")


if __name__ == "__main__":
    main()
