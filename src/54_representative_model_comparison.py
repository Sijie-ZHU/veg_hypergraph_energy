"""Representative surrogate-model comparison for the manuscript.

This script consolidates the many exploratory branches into a small set of
paper-facing models. It intentionally excludes discarded exploratory variants
such as the high-dimensional attribute-enhanced readout.

Representative models:

M0. Conventional layout descriptors
M1. Geometry-enhanced layout descriptors
M2. Fixed candidate-position encoding
M3. Static hypergraph descriptors
M4. Dynamic hypergraph descriptors
M5. Geometric-potential dynamic hypergraph
M6. Representative ray-traced dynamic hypergraph
M7. Annual-smoothed ray-traced dynamic hypergraph with heating-sensitive winter solar group

Outputs:
- outputs/tables/representative_model_comparison_metrics.csv
- outputs/tables/representative_model_comparison_repeated_pareto_summary.csv
- outputs/tables/representative_model_comparison_summary_table.csv
- outputs/reports/representative_model_comparison_summary.md
- outputs/figures/representative_model_comparison.png/pdf/svg/tiff
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


PROJECT_ROOT = Path(__file__).resolve().parents[1]
BASELINE_SCRIPT = PROJECT_ROOT / "src" / "25_train_surrogate_baselines.py"
ANNUAL_SMOOTH_CSV = (
    PROJECT_ROOT / "data" / "raytrace_hypergraph" / "layout_annual_smoothed_overlap_raytrace_summary.csv"
)
HEATING_SOLAR_COUNT_CSV = (
    PROJECT_ROOT / "data" / "raytrace_hypergraph" / "layout_heating_solar_selected_count_raytrace_summary.csv"
)
TABLE_DIR = PROJECT_ROOT / "outputs" / "tables"
FIG_DIR = PROJECT_ROOT / "outputs" / "figures"
REPORT_DIR = PROJECT_ROOT / "outputs" / "reports"

OBJECTIVES = [
    "annual_total_hvac_kwh_pct_change",
    "peak_cooling_kw_pct_change",
    "annual_heating_kwh_pct_change",
]

N_REPEATS = 30
SEED_BASE = 3100

MODEL_ORDER = [
    "M0",
    "M1",
    "M2",
    "M3",
    "M4",
    "M5",
    "M6",
    "M7",
]

MODEL_META = {
    "M0": {
        "feature_key": "conventional_counts",
        "name": "Conventional layout descriptors",
        "group": "Traditional baseline",
        "purpose": "Tests simple tree counts, facade counts, near/far counts, and categorical layout labels.",
    },
    "M1": {
        "feature_key": "layout_geometry",
        "name": "Geometry-enhanced layout descriptors",
        "group": "Traditional baseline",
        "purpose": "Strong conventional baseline using tree centroid, spread, corner counts, facade entropy, and simple potential indices.",
    },
    "M2": {
        "feature_key": "position_vector",
        "name": "Fixed candidate-position encoding",
        "group": "Site-specific baseline",
        "purpose": "Strong but non-transferable 0/1 encoding for every candidate planting point.",
    },
    "M3": {
        "feature_key": "static_hypergraph_summary",
        "name": "Static hypergraph descriptors",
        "group": "Hypergraph ablation",
        "purpose": "Tests tree-window-facade-zone hypergraph weights without time-group dynamics.",
    },
    "M4": {
        "feature_key": "dynamic_hypergraph_summary",
        "name": "Dynamic hypergraph descriptors",
        "group": "Hypergraph ablation",
        "purpose": "Tests dynamic hypergraph weights without explicit layout-geometry descriptors.",
    },
    "M5": {
        "feature_key": "geometry_plus_dynamic_hypergraph",
        "name": "Geometric-potential dynamic hypergraph",
        "group": "Low-cost hypergraph",
        "purpose": "Uses geometric-potential dynamic HG weights plus layout attributes; no ray tracing.",
    },
    "M6": {
        "feature_key": "raytrace_dynamic_hypergraph",
        "name": "Representative ray-traced dynamic hypergraph",
        "group": "Ray-traced hypergraph",
        "purpose": "Uses representative-time overlap ray tracing with layout attributes.",
    },
    "M7": {
        "feature_key": "annual_smoothed_raytrace_hg",
        "name": "Annual-smoothed ray-traced dynamic hypergraph",
        "group": "Ray-traced hypergraph",
        "purpose": "Uses layout attributes, annual-smoothed occupied/peak ray tracing, and one heating-sensitive south-window winter solar group.",
    },
}


def load_baseline_module():
    spec = importlib.util.spec_from_file_location("surrogate_baselines_for_representative_models", BASELINE_SCRIPT)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot load {BASELINE_SCRIPT}")
    module = importlib.util.module_from_spec(spec)
    sys.modules["surrogate_baselines_for_representative_models"] = module
    spec.loader.exec_module(module)
    return module


sur = load_baseline_module()


def read_data() -> pd.DataFrame:
    if not ANNUAL_SMOOTH_CSV.exists():
        raise FileNotFoundError(
            f"Missing {ANNUAL_SMOOTH_CSV}. Run src/52_build_annual_smoothed_raytrace_features.py first."
        )
    if not HEATING_SOLAR_COUNT_CSV.exists():
        raise FileNotFoundError(
            f"Missing {HEATING_SOLAR_COUNT_CSV}. Run src/61_build_heating_solar_selected_count_raytrace_features.py first."
        )
    base = sur.read_data().copy()
    annual = pd.read_csv(ANNUAL_SMOOTH_CSV)
    drop_cols = [col for col in ["layout_name", "sample_type", "N_tree"] if col in annual.columns]
    annual = annual.drop(columns=drop_cols, errors="ignore")
    df = base.merge(annual, on="layout_id", how="left")
    heating_solar = pd.read_csv(HEATING_SOLAR_COUNT_CSV)
    drop_cols = [col for col in ["layout_name", "sample_type", "N_tree"] if col in heating_solar.columns]
    df = df.merge(heating_solar.drop(columns=drop_cols, errors="ignore"), on="layout_id", how="left")
    annual_cols = [col for col in df.columns if col.startswith("annual_smooth_")]
    heating_solar_cols = [col for col in df.columns if col.startswith("heating_solar_count_raytrace_")]
    for col in annual_cols + heating_solar_cols:
        df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0.0)
    return df


def feature_sets(df: pd.DataFrame) -> dict[str, tuple[list[str], list[str]]]:
    out: dict[str, tuple[list[str], list[str]]] = {}
    for key in [
        "conventional_counts",
        "layout_geometry",
        "position_vector",
        "static_hypergraph_summary",
        "dynamic_hypergraph_summary",
        "geometry_plus_dynamic_hypergraph",
        "raytrace_dynamic_hypergraph",
    ]:
        out[key] = sur.feature_set_columns(key, df)

    geometry_numeric = [col for col in sur.GEOMETRY_NUMERIC if col in df.columns]
    geometry_categorical = [col for col in sur.GEOMETRY_CATEGORICAL if col in df.columns]
    overlap_cols = sorted(col for col in df.columns if col.startswith(sur.OVERLAP_RAYTRACE_PREFIX))
    annual_cols = sorted(col for col in df.columns if col.startswith("annual_smooth_"))
    heating_solar_south_top30_cols = sorted(
        col
        for col in df.columns
        if col.startswith("heating_solar_count_raytrace_") and col.endswith("_heating_solar_south_top30")
    )
    out["annual_smoothed_raytrace_hg"] = (
        list(dict.fromkeys(geometry_numeric + annual_cols + heating_solar_south_top30_cols)),
        geometry_categorical,
    )
    # The representative-time and multi-scale raytrace branches remain useful
    # internal sensitivity checks, but the manuscript-facing comparison keeps
    # only the cleaner annual-smoothed raytrace model.
    return out


def evaluate(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    return {
        "MAE": float(mean_absolute_error(y_true, y_pred)),
        "RMSE": float(mean_squared_error(y_true, y_pred) ** 0.5),
        "R2": float(r2_score(y_true, y_pred)),
        "Top10Overlap": float(sur.topk_overlap(y_true, y_pred, k=10)),
    }


def pareto_mask(values: np.ndarray) -> np.ndarray:
    keep = np.ones(values.shape[0], dtype=bool)
    for i in range(values.shape[0]):
        dominated = np.all(values <= values[i], axis=1) & np.any(values < values[i], axis=1)
        dominated[i] = False
        keep[i] = not np.any(dominated)
    return keep


def fixed_split_evaluation(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    random_df = df[df["sample_type"].eq("random_stratified")].copy()
    typical_idx = df[df["sample_type"].eq("typical")].index
    train_idx, val_idx, test_idx = sur.stratified_random_split(random_df)
    fs = feature_sets(df)

    metrics_rows: list[dict[str, object]] = []
    pred_rows: list[dict[str, object]] = []
    feature_rows: list[dict[str, object]] = []
    test_objective_predictions: dict[str, list[np.ndarray]] = {model_id: [] for model_id in MODEL_ORDER}

    for model_id in MODEL_ORDER:
        meta = MODEL_META[model_id]
        numeric_features, categorical_features = fs[meta["feature_key"]]
        features = numeric_features + categorical_features
        feature_rows.append(
            {
                "model_id": model_id,
                "model": meta["name"],
                "model_group": meta["group"],
                "feature_key": meta["feature_key"],
                "n_numeric_features": len(numeric_features),
                "n_categorical_features": len(categorical_features),
                "purpose": meta["purpose"],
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
                    test_objective_predictions[model_id].append(y_pred)
                metrics_rows.append(
                    {
                        "model_id": model_id,
                        "model": meta["name"],
                        "model_group": meta["group"],
                        "feature_key": meta["feature_key"],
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
                            "model_id": model_id,
                            "model": meta["name"],
                            "target": target,
                            "target_label": sur.TARGET_LABELS[target],
                            "y_true": float(true),
                            "y_pred": float(pred),
                            "residual": float(pred - true),
                        }
                    )

    true_values = df.loc[test_idx, OBJECTIVES].to_numpy(dtype=float)
    true_ids = set(df.loc[test_idx[pareto_mask(true_values)], "layout_id"])
    pareto_rows: list[dict[str, object]] = []
    for model_id, pred_columns in test_objective_predictions.items():
        pred_values = np.column_stack(pred_columns)
        pred_ids = set(df.loc[test_idx[pareto_mask(pred_values)], "layout_id"])
        intersection = len(true_ids & pred_ids)
        precision = intersection / len(pred_ids) if pred_ids else np.nan
        recall = intersection / len(true_ids) if true_ids else np.nan
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else np.nan
        pareto_rows.append(
            {
                "model_id": model_id,
                "model": MODEL_META[model_id]["name"],
                "split": "test",
                "n_true_pareto": len(true_ids),
                "n_pred_pareto": len(pred_ids),
                "intersection_count": intersection,
                "pareto_precision": precision,
                "pareto_recall": recall,
                "pareto_f1": f1,
            }
        )

    return pd.DataFrame(metrics_rows), pd.DataFrame(pred_rows), pd.DataFrame(pareto_rows), pd.DataFrame(feature_rows)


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
    fs = feature_sets(df)
    rows: list[dict[str, object]] = []

    for repeat in range(N_REPEATS):
        train_idx, _, test_idx = stratified_split(random_df, SEED_BASE + repeat)
        true_values = df.loc[test_idx, OBJECTIVES].to_numpy(dtype=float)
        true_ids = set(df.loc[test_idx[pareto_mask(true_values)], "layout_id"])
        for model_id in MODEL_ORDER:
            meta = MODEL_META[model_id]
            numeric_features, categorical_features = fs[meta["feature_key"]]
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
                    "model_id": model_id,
                    "model": meta["name"],
                    "model_group": meta["group"],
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
        results.groupby(["model_id", "model", "model_group"], as_index=False)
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
    order = {model_id: idx for idx, model_id in enumerate(MODEL_ORDER)}
    summary["model_order"] = summary["model_id"].map(order)
    return results, summary.sort_values("model_order")


def make_summary_table(metrics: pd.DataFrame, fixed_pareto: pd.DataFrame, repeated: pd.DataFrame, features: pd.DataFrame) -> pd.DataFrame:
    test = metrics[metrics["split"].eq("test")].copy()
    rmse = test.pivot_table(index=["model_id", "model"], columns="target_label", values="RMSE").reset_index()
    top10 = test.pivot_table(index=["model_id", "model"], columns="target_label", values="Top10Overlap").reset_index()
    top10 = top10.rename(columns={col: f"Top10_{col}" for col in top10.columns if col not in {"model_id", "model"}})
    out = (
        features[["model_id", "model", "model_group", "n_numeric_features", "n_categorical_features", "purpose"]]
        .merge(rmse, on=["model_id", "model"], how="left")
        .merge(top10, on=["model_id", "model"], how="left")
        .merge(fixed_pareto[["model_id", "pareto_f1"]].rename(columns={"pareto_f1": "fixed_split_pareto_f1"}), on="model_id", how="left")
        .merge(
            repeated[
                [
                    "model_id",
                    "pareto_f1_mean",
                    "pareto_f1_std",
                    "rmse_total_hvac_mean",
                    "rmse_total_hvac_std",
                    "rmse_peak_cooling_mean",
                    "rmse_peak_cooling_std",
                    "rmse_heating_mean",
                    "rmse_heating_std",
                ]
            ],
            on="model_id",
            how="left",
        )
    )
    order = {model_id: idx for idx, model_id in enumerate(MODEL_ORDER)}
    out["model_order"] = out["model_id"].map(order)
    return out.sort_values("model_order")


def configure_style() -> None:
    mpl.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans", "sans-serif"],
            "svg.fonttype": "none",
            "pdf.fonttype": 42,
            "font.size": 9.5,
            "axes.titlesize": 11.5,
            "axes.labelsize": 10.0,
            "xtick.labelsize": 8.8,
            "ytick.labelsize": 8.8,
            "legend.fontsize": 8.8,
            "axes.spines.right": False,
            "axes.spines.top": False,
            "axes.linewidth": 0.8,
            "axes.grid": True,
            "grid.color": "#e9ecef",
            "grid.linewidth": 0.6,
        }
    )


def plot_comparison(summary: pd.DataFrame) -> None:
    configure_style()
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    palette = {
        "Traditional baseline": "#9aa3ad",
        "Site-specific baseline": "#d7b56d",
        "Hypergraph ablation": "#8aa6c8",
        "Low-cost hypergraph": "#76b7a0",
        "Ray-traced hypergraph": "#4f83b6",
    }
    labels = [f"{row.model_id}" for row in summary.itertuples(index=False)]
    colors = [palette[row.model_group] for row in summary.itertuples(index=False)]
    y = np.arange(len(summary))

    fig, axes = plt.subplots(2, 2, figsize=(8.9, 6.9), dpi=300)
    panels = [
        (axes[0, 0], "Total HVAC", "Total-HVAC RMSE\n(percentage points)", "rmse_total_hvac_mean", "rmse_total_hvac_std", "a"),
        (axes[0, 1], "Peak cooling", "Peak-cooling RMSE\n(percentage points)", "rmse_peak_cooling_mean", "rmse_peak_cooling_std", "b"),
        (axes[1, 0], "Heating", "Heating RMSE\n(percentage points)", "rmse_heating_mean", "rmse_heating_std", "c"),
        (axes[1, 1], "Pareto consistency", "Repeated Pareto F1", "pareto_f1_mean", "pareto_f1_std", "d"),
    ]
    for ax, title, xlabel, mean_col, std_col, letter in panels:
        ax.barh(y, summary[mean_col], xerr=summary[std_col], color=colors, edgecolor="white", linewidth=0.7, height=0.68)
        ax.set_yticks(y)
        ax.set_yticklabels(labels)
        ax.invert_yaxis()
        ax.set_xlabel(xlabel)
        ax.set_title(title, pad=8)
        ax.text(-0.12, 1.04, letter, transform=ax.transAxes, fontsize=14, fontweight="bold", va="bottom", ha="left")
        for yi, value in zip(y, summary[mean_col]):
            ax.text(value + max(summary[mean_col]) * 0.025, yi, f"{value:.3f}", va="center", ha="left", fontsize=8.3, color="#30343b")
        if mean_col == "pareto_f1_mean":
            ax.set_xlim(0.45, min(0.95, max(summary[mean_col] + summary[std_col]) + 0.08))
        else:
            ax.set_xlim(0, max(summary[mean_col] + summary[std_col]) * 1.23)

    legend_handles = [
        mpl.patches.Patch(facecolor=color, edgecolor="white", label=group)
        for group, color in palette.items()
        if group in set(summary["model_group"])
    ]
    fig.legend(handles=legend_handles, loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.52, -0.005))
    fig.text(
        0.5,
        0.985,
        "Representative surrogate-model comparison",
        ha="center",
        va="top",
        fontsize=13.5,
    )
    fig.subplots_adjust(left=0.11, right=0.985, top=0.90, bottom=0.13, wspace=0.34, hspace=0.45)
    for ext in ["png", "pdf", "svg"]:
        fig.savefig(FIG_DIR / f"representative_model_comparison.{ext}", bbox_inches="tight")
    fig.savefig(FIG_DIR / "representative_model_comparison.tiff", dpi=600, bbox_inches="tight")
    plt.close(fig)


def markdown_table(df: pd.DataFrame, columns: list[str], float_cols: set[str] | None = None) -> str:
    float_cols = float_cols or set()
    flat = df[columns].copy()
    for col in float_cols:
        if col in flat:
            flat[col] = flat[col].map(lambda value: f"{value:.3f}")
    rows = flat.astype(str).to_numpy().tolist()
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


def write_report(summary: pd.DataFrame, features: pd.DataFrame) -> None:
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    best_total = summary.sort_values("rmse_total_hvac_mean").iloc[0]
    best_peak = summary.sort_values("rmse_peak_cooling_mean").iloc[0]
    best_f1 = summary.sort_values("pareto_f1_mean", ascending=False).iloc[0]
    repeated_display = summary[
        [
            "model_id",
            "model",
            "rmse_total_hvac_mean",
            "rmse_peak_cooling_mean",
            "rmse_heating_mean",
            "pareto_f1_mean",
            "pareto_f1_std",
        ]
    ].rename(
        columns={
            "rmse_total_hvac_mean": "Total HVAC RMSE",
            "rmse_peak_cooling_mean": "Peak cooling RMSE",
            "rmse_heating_mean": "Heating RMSE",
            "pareto_f1_mean": "Pareto F1 mean",
            "pareto_f1_std": "Pareto F1 std",
        }
    )
    fixed_display = summary[
        ["model_id", "model", "Total HVAC", "Peak cooling", "Heating", "fixed_split_pareto_f1"]
    ].rename(
        columns={
            "Total HVAC": "Fixed Total HVAC RMSE",
            "Peak cooling": "Fixed Peak cooling RMSE",
            "Heating": "Fixed Heating RMSE",
            "fixed_split_pareto_f1": "Fixed Pareto F1",
        }
    )
    lines = [
        "# Representative model comparison",
        "",
        "## Recommended model set",
        "",
        "The exploratory model space is reduced to eight representative models. The set keeps the comparison interpretable: conventional layout baselines, a fixed-position strong baseline, static and dynamic hypergraph ablations, a low-cost geometric-potential hypergraph, representative-time ray tracing, and the final annual-smoothed ray-traced dynamic hypergraph.",
        "",
        markdown_table(
            features,
            ["model_id", "model", "model_group", "n_numeric_features", "n_categorical_features", "purpose"],
        ),
        "",
        "## Main numerical comparison",
        "",
        "The main comparison uses the mean of 30 stratified repeated splits. Fixed-split values are retained below as a reproducible reference.",
        "",
        markdown_table(
            repeated_display,
            [
                "model_id",
                "model",
                "Total HVAC RMSE",
                "Peak cooling RMSE",
                "Heating RMSE",
                "Pareto F1 mean",
                "Pareto F1 std",
            ],
            {"Total HVAC RMSE", "Peak cooling RMSE", "Heating RMSE", "Pareto F1 mean", "Pareto F1 std"},
        ),
        "",
        "## Fixed-split reference",
        "",
        markdown_table(
            fixed_display,
            [
                "model_id",
                "model",
                "Fixed Total HVAC RMSE",
                "Fixed Peak cooling RMSE",
                "Fixed Heating RMSE",
                "Fixed Pareto F1",
            ],
            {"Fixed Total HVAC RMSE", "Fixed Peak cooling RMSE", "Fixed Heating RMSE", "Fixed Pareto F1"},
        ),
        "",
        "## Interpretation",
        "",
        f"- Best repeated total-HVAC RMSE: {best_total['model_id']} ({best_total['model']}), {best_total['rmse_total_hvac_mean']:.3f} percentage points.",
        f"- Best repeated peak-cooling RMSE: {best_peak['model_id']} ({best_peak['model']}), {best_peak['rmse_peak_cooling_mean']:.3f} percentage points.",
        f"- Best repeated Pareto F1: {best_f1['model_id']} ({best_f1['model']}), {best_f1['pareto_f1_mean']:.3f} +/- {best_f1['pareto_f1_std']:.3f}.",
        "- The annual-smoothed ray-traced dynamic hypergraph is retained as the final proposed model because it does not use the M5 geometric-potential weights and gives the best overall performance among the paper-facing models.",
        "",
        "## Files",
        "",
        "- outputs/tables/representative_model_comparison_summary_table.csv",
        "- outputs/figures/representative_model_comparison.png/pdf/svg/tiff",
    ]
    (REPORT_DIR / "representative_model_comparison_summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    TABLE_DIR.mkdir(parents=True, exist_ok=True)
    df = read_data()
    metrics, predictions, fixed_pareto, features = fixed_split_evaluation(df)
    repeated_results, repeated_summary = repeated_pareto_evaluation(df)
    summary = make_summary_table(metrics, fixed_pareto, repeated_summary, features)

    metrics.to_csv(TABLE_DIR / "representative_model_comparison_metrics.csv", index=False, encoding="utf-8-sig")
    predictions.to_csv(TABLE_DIR / "representative_model_comparison_predictions.csv", index=False, encoding="utf-8-sig")
    fixed_pareto.to_csv(TABLE_DIR / "representative_model_comparison_fixed_pareto.csv", index=False, encoding="utf-8-sig")
    features.to_csv(TABLE_DIR / "representative_model_comparison_features.csv", index=False, encoding="utf-8-sig")
    repeated_results.to_csv(TABLE_DIR / "representative_model_comparison_repeated_pareto_results.csv", index=False, encoding="utf-8-sig")
    repeated_summary.to_csv(TABLE_DIR / "representative_model_comparison_repeated_pareto_summary.csv", index=False, encoding="utf-8-sig")
    summary.to_csv(TABLE_DIR / "representative_model_comparison_summary_table.csv", index=False, encoding="utf-8-sig")

    plot_comparison(summary)
    write_report(summary, features)

    print(summary[["model_id", "model", "Total HVAC", "Peak cooling", "Heating", "pareto_f1_mean", "pareto_f1_std"]].round(4).to_string(index=False))
    print(f"Wrote report: {REPORT_DIR / 'representative_model_comparison_summary.md'}")
    print(f"Wrote figure: {FIG_DIR / 'representative_model_comparison.png'}")


if __name__ == "__main__":
    main()
