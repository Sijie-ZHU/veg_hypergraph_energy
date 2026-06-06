"""Diagnose LightGBM surrogate ranking and Pareto consistency.

This script uses the predictions produced by
``25_train_surrogate_baselines.py`` and evaluates whether the surrogate is
useful for layout optimization, not only point prediction.

Outputs:
- outputs/tables/surrogate_topk_ranking_diagnostics.csv
- outputs/tables/surrogate_pareto_consistency.csv
- outputs/tables/surrogate_best_layout_consistency.csv
- outputs/figures/surrogate_top10_overlap_heatmap.png/pdf
- outputs/figures/surrogate_pareto_consistency.png/pdf
- outputs/reports/surrogate_ranking_pareto_diagnostics.md
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr


PROJECT_ROOT = Path(__file__).resolve().parents[1]
PREDICTIONS_CSV = PROJECT_ROOT / "outputs" / "tables" / "surrogate_lgbm_predictions.csv"
TABLE_DIR = PROJECT_ROOT / "outputs" / "tables"
FIG_DIR = PROJECT_ROOT / "outputs" / "figures"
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

FEATURE_LABELS = {
    "conventional_counts": "Conventional\nlayout",
    "layout_geometry": "Geometry-\nenhanced",
    "position_vector": "Position\nencoding",
    "static_hypergraph_summary": "Static\nHG",
    "dynamic_hypergraph_summary": "Dynamic\nHG",
    "conventional_plus_static_hypergraph": "Conventional +\nstatic HG",
    "conventional_plus_dynamic_hypergraph": "Conventional +\ndynamic HG",
    "geometry_plus_dynamic_hypergraph": "Geometric-potential\ndynamic HG",
    "raytrace_dynamic_hypergraph": "Ray-traced\ndynamic HG",
}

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

PARETO_OBJECTIVES = [
    "annual_total_hvac_kwh_pct_change",
    "peak_cooling_kw_pct_change",
    "annual_heating_kwh_pct_change",
]


def configure_style() -> None:
    plt.rcParams.update(
        {
            "figure.dpi": 300,
            "savefig.dpi": 300,
            "font.family": "DejaVu Sans",
            "axes.titlesize": 11,
            "axes.labelsize": 9.6,
            "xtick.labelsize": 8.2,
            "ytick.labelsize": 8.6,
            "legend.fontsize": 8.4,
            "axes.grid": False,
        }
    )


def topk_overlap(y_true: np.ndarray, y_pred: np.ndarray, k: int) -> float:
    k = min(k, len(y_true))
    if k <= 0:
        return np.nan
    true_best = set(np.argsort(y_true)[:k])
    pred_best = set(np.argsort(y_pred)[:k])
    return len(true_best & pred_best) / k


def pareto_mask(values: np.ndarray) -> np.ndarray:
    """Return a boolean mask for nondominated rows under minimization."""

    n = values.shape[0]
    is_pareto = np.ones(n, dtype=bool)
    for i in range(n):
        if not is_pareto[i]:
            continue
        dominates_i = np.all(values <= values[i], axis=1) & np.any(values < values[i], axis=1)
        if np.any(dominates_i):
            is_pareto[i] = False
    return is_pareto


def make_wide(predictions: pd.DataFrame, feature_set: str, split: str) -> pd.DataFrame:
    subset = predictions[(predictions["feature_set"] == feature_set) & (predictions["split"] == split)].copy()
    id_cols = ["layout_id", "layout_name", "sample_type", "N_tree", "orientation_pattern", "distance_pattern"]
    true = subset.pivot_table(index=id_cols, columns="target", values="y_true", aggfunc="first")
    pred = subset.pivot_table(index=id_cols, columns="target", values="y_pred", aggfunc="first")
    true.columns = [f"true__{col}" for col in true.columns]
    pred.columns = [f"pred__{col}" for col in pred.columns]
    wide = true.join(pred).reset_index()
    return wide


def ranking_diagnostics(predictions: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for split in ["validation", "test", "typical_external"]:
        for feature_set in FEATURE_ORDER:
            for target in TARGETS:
                data = predictions[
                    (predictions["split"] == split)
                    & (predictions["feature_set"] == feature_set)
                    & (predictions["target"] == target)
                ]
                if data.empty:
                    continue
                y_true = data["y_true"].to_numpy()
                y_pred = data["y_pred"].to_numpy()
                rho = spearmanr(y_true, y_pred).correlation
                row = {
                    "split": split,
                    "feature_set": feature_set,
                    "target": target,
                    "target_label": TARGET_LABELS[target],
                    "n_samples": len(data),
                    "spearman_rho": rho,
                }
                for k in [5, 10, 20]:
                    row[f"top{k}_overlap"] = topk_overlap(y_true, y_pred, k)
                rows.append(row)
    return pd.DataFrame(rows)


def pareto_consistency(predictions: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    pareto_rows = []
    best_rows = []
    for split in ["validation", "test", "typical_external"]:
        for feature_set in FEATURE_ORDER:
            wide = make_wide(predictions, feature_set, split)
            required = [f"true__{target}" for target in PARETO_OBJECTIVES] + [f"pred__{target}" for target in PARETO_OBJECTIVES]
            if wide.empty or any(col not in wide.columns for col in required):
                continue

            true_values = wide[[f"true__{target}" for target in PARETO_OBJECTIVES]].to_numpy()
            pred_values = wide[[f"pred__{target}" for target in PARETO_OBJECTIVES]].to_numpy()
            true_ids = set(wide.loc[pareto_mask(true_values), "layout_id"])
            pred_ids = set(wide.loc[pareto_mask(pred_values), "layout_id"])
            intersection = true_ids & pred_ids
            precision = len(intersection) / len(pred_ids) if pred_ids else np.nan
            recall = len(intersection) / len(true_ids) if true_ids else np.nan
            f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else np.nan
            pareto_rows.append(
                {
                    "split": split,
                    "feature_set": feature_set,
                    "n_samples": len(wide),
                    "true_pareto_count": len(true_ids),
                    "pred_pareto_count": len(pred_ids),
                    "intersection_count": len(intersection),
                    "pareto_precision": precision,
                    "pareto_recall": recall,
                    "pareto_f1": f1,
                    "true_pareto_layouts": ";".join(sorted(true_ids)),
                    "pred_pareto_layouts": ";".join(sorted(pred_ids)),
                    "matched_pareto_layouts": ";".join(sorted(intersection)),
                }
            )

            for target in TARGETS:
                true_col = f"true__{target}"
                pred_col = f"pred__{target}"
                true_order = wide.sort_values(true_col).reset_index(drop=True)
                pred_order = wide.sort_values(pred_col).reset_index(drop=True)
                true_rank = {layout_id: rank for rank, layout_id in enumerate(true_order["layout_id"], start=1)}
                pred_rank = {layout_id: rank for rank, layout_id in enumerate(pred_order["layout_id"], start=1)}
                true_best = true_order.iloc[0]
                pred_best = pred_order.iloc[0]
                regret = float(pred_best[true_col] - true_best[true_col])
                best_rows.append(
                    {
                        "split": split,
                        "feature_set": feature_set,
                        "target": target,
                        "target_label": TARGET_LABELS[target],
                        "true_best_layout_id": true_best["layout_id"],
                        "true_best_layout_name": true_best["layout_name"],
                        "true_best_value": float(true_best[true_col]),
                        "true_best_pred_rank": pred_rank[true_best["layout_id"]],
                        "pred_best_layout_id": pred_best["layout_id"],
                        "pred_best_layout_name": pred_best["layout_name"],
                        "pred_best_pred_value": float(pred_best[pred_col]),
                        "pred_best_true_value": float(pred_best[true_col]),
                        "pred_best_true_rank": true_rank[pred_best["layout_id"]],
                        "regret_percentage_points": regret,
                    }
                )
    return pd.DataFrame(pareto_rows), pd.DataFrame(best_rows)


def plot_top10_heatmap(ranking: pd.DataFrame) -> None:
    test = ranking[ranking["split"] == "test"].copy()
    matrix = (
        test.pivot(index="target_label", columns="feature_set", values="top10_overlap")
        .reindex(["Cooling", "Heating", "Total HVAC", "Peak cooling"])
        .reindex(FEATURE_ORDER, axis=1)
    )
    fig, ax = plt.subplots(figsize=(12.2, 3.9), dpi=300)
    im = ax.imshow(matrix.to_numpy(), cmap="YlGnBu", vmin=0.0, vmax=1.0, aspect="auto")
    ax.set_xticks(np.arange(len(FEATURE_ORDER)))
    ax.set_xticklabels([FEATURE_LABELS[name] for name in FEATURE_ORDER])
    ax.set_yticks(np.arange(len(matrix.index)))
    ax.set_yticklabels(matrix.index)
    ax.set_title("Top-10 Layout Overlap on Random Test Set")
    for i in range(matrix.shape[0]):
        for j in range(matrix.shape[1]):
            value = matrix.iloc[i, j]
            color = "white" if value >= 0.72 else "#111827"
            ax.text(j, i, f"{value:.2f}", ha="center", va="center", color=color, fontsize=8.4, fontweight="bold")
    cbar = fig.colorbar(im, ax=ax, fraction=0.035, pad=0.02)
    cbar.set_label("Overlap with EnergyPlus top-10")
    fig.tight_layout()
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG_DIR / "surrogate_top10_overlap_heatmap.png", bbox_inches="tight")
    fig.savefig(FIG_DIR / "surrogate_top10_overlap_heatmap.pdf", bbox_inches="tight")
    plt.close(fig)


def plot_pareto_consistency(pareto: pd.DataFrame) -> None:
    data = pareto[pareto["split"].isin(["test", "typical_external"])].copy()
    metrics = ["pareto_precision", "pareto_recall", "pareto_f1"]
    colors = ["#4A90D9", "#5BA58B", "#BF616A"]
    fig, axes = plt.subplots(1, 2, figsize=(14.6, 4.2), dpi=300, sharey=True)
    for ax, split in zip(axes, ["test", "typical_external"]):
        subset = data[data["split"] == split].set_index("feature_set").reindex(FEATURE_ORDER)
        x = np.arange(len(FEATURE_ORDER))
        width = 0.24
        for offset, metric, color in zip([-width, 0.0, width], metrics, colors):
            ax.bar(x + offset, subset[metric], width=width, label=metric.replace("pareto_", "").title(), color=color)
        ax.set_xticks(x)
        ax.set_xticklabels([FEATURE_LABELS[name] for name in FEATURE_ORDER])
        ax.set_ylim(0.0, 1.05)
        ax.set_title("Random test set" if split == "test" else "Typical external set")
        ax.grid(axis="y", color="#e5e7eb", linewidth=0.7)
    axes[0].set_ylabel("Pareto set agreement")
    axes[1].legend(frameon=False, loc="lower right")
    fig.suptitle("Pareto Consistency for Total HVAC, Peak Cooling, and Heating", fontsize=12.0, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG_DIR / "surrogate_pareto_consistency.png", bbox_inches="tight")
    fig.savefig(FIG_DIR / "surrogate_pareto_consistency.pdf", bbox_inches="tight")
    plt.close(fig)


def write_report(ranking: pd.DataFrame, pareto: pd.DataFrame, best: pd.DataFrame) -> None:
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    focus = "geometry_plus_dynamic_hypergraph"
    focus_rank = ranking[(ranking["split"] == "test") & (ranking["feature_set"] == focus)]
    focus_pareto = pareto[(pareto["split"] == "test") & (pareto["feature_set"] == focus)].iloc[0]
    focus_best = best[(best["split"] == "test") & (best["feature_set"] == focus)]
    best_pareto_test = pareto[pareto["split"] == "test"].sort_values("pareto_f1", ascending=False).iloc[0]

    lines = [
        "# Surrogate Ranking and Pareto Diagnostics",
        "",
        "## Purpose",
        "",
        "This diagnostic checks whether the LightGBM surrogate can support optimization, not only point prediction.",
        "All ranking and Pareto calculations treat lower percentage change as better. The Pareto objective set is annual total HVAC change, peak cooling change, and heating change.",
        "",
        "## Geometry + Dynamic Hypergraph on Random Test Set",
        "",
    ]
    for row in focus_rank.sort_values("target").itertuples(index=False):
        lines.append(
            f"- {row.target_label}: Spearman rho={row.spearman_rho:.3f}, "
            f"Top-5={row.top5_overlap:.2f}, Top-10={row.top10_overlap:.2f}, Top-20={row.top20_overlap:.2f}."
        )

    lines.extend(
        [
            "",
            "## Pareto Consistency",
            "",
            f"- Best test-set Pareto F1: {best_pareto_test.feature_set}, F1={best_pareto_test.pareto_f1:.3f}, "
            f"precision={best_pareto_test.pareto_precision:.3f}, recall={best_pareto_test.pareto_recall:.3f}.",
            f"- Geometry + dynamic hypergraph: F1={focus_pareto.pareto_f1:.3f}, "
            f"precision={focus_pareto.pareto_precision:.3f}, recall={focus_pareto.pareto_recall:.3f}; "
            f"true Pareto={int(focus_pareto.true_pareto_count)}, predicted Pareto={int(focus_pareto.pred_pareto_count)}, matched={int(focus_pareto.intersection_count)}.",
            "",
            "## Predicted-Best Regret on Random Test Set",
            "",
        ]
    )
    for row in focus_best.sort_values("target").itertuples(index=False):
        lines.append(
            f"- {row.target_label}: predicted-best layout {row.pred_best_layout_id} has true rank "
            f"{int(row.pred_best_true_rank)} with regret {row.regret_percentage_points:.3f} percentage points."
        )
    lines.extend(
        [
            "",
            "## Decision",
            "",
            "The geometry + dynamic hypergraph LightGBM is suitable as the first optimization surrogate. It should be used to screen candidate layouts, followed by EnergyPlus re-simulation of selected Pareto representatives.",
            "",
            "## Output Files",
            "",
            "- `outputs/tables/surrogate_topk_ranking_diagnostics.csv`",
            "- `outputs/tables/surrogate_pareto_consistency.csv`",
            "- `outputs/tables/surrogate_best_layout_consistency.csv`",
            "- `outputs/figures/surrogate_top10_overlap_heatmap.png`",
            "- `outputs/figures/surrogate_pareto_consistency.png`",
        ]
    )
    (REPORT_DIR / "surrogate_ranking_pareto_diagnostics.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    configure_style()
    predictions = pd.read_csv(PREDICTIONS_CSV)
    ranking = ranking_diagnostics(predictions)
    pareto, best = pareto_consistency(predictions)

    TABLE_DIR.mkdir(parents=True, exist_ok=True)
    ranking.to_csv(TABLE_DIR / "surrogate_topk_ranking_diagnostics.csv", index=False, encoding="utf-8-sig")
    pareto.to_csv(TABLE_DIR / "surrogate_pareto_consistency.csv", index=False, encoding="utf-8-sig")
    best.to_csv(TABLE_DIR / "surrogate_best_layout_consistency.csv", index=False, encoding="utf-8-sig")

    plot_top10_heatmap(ranking)
    plot_pareto_consistency(pareto)
    write_report(ranking, pareto, best)

    print(f"Wrote ranking diagnostics: {TABLE_DIR / 'surrogate_topk_ranking_diagnostics.csv'}")
    print(f"Wrote Pareto diagnostics: {TABLE_DIR / 'surrogate_pareto_consistency.csv'}")
    print(f"Wrote report: {REPORT_DIR / 'surrogate_ranking_pareto_diagnostics.md'}")


if __name__ == "__main__":
    main()
