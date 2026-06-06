"""Generate Nature-style learning curves for LightGBM surrogate baselines.

The test set is fixed using the same 4/1/1 per-stratum split as the surrogate
baseline script. Models are retrained with increasing subsets of the training
layouts to evaluate sample efficiency.

Outputs:
- outputs/tables/surrogate_learning_curve_results.csv
- outputs/tables/surrogate_learning_curve_summary.csv
- outputs/figures/nature_surrogate_learning_curves.(svg/pdf/png/tiff)
- outputs/reports/surrogate_learning_curve_summary.md
"""

from __future__ import annotations

import importlib.util
import os
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


PROJECT_ROOT = Path(__file__).resolve().parents[1]
BASELINE_SCRIPT = PROJECT_ROOT / "src" / "25_train_surrogate_baselines.py"
TABLE_DIR = PROJECT_ROOT / "outputs" / "tables"
FIG_DIR = PROJECT_ROOT / "outputs" / "figures"
REPORT_DIR = PROJECT_ROOT / "outputs" / "reports"
OVERLAP_RAYTRACE_SUMMARY_CSV = PROJECT_ROOT / "data" / "raytrace_hypergraph" / "layout_overlap_tree_raytrace_summary.csv"

TARGETS = [
    "annual_total_hvac_kwh_pct_change",
    "peak_cooling_kw_pct_change",
]

TARGET_LABELS = {
    "annual_total_hvac_kwh_pct_change": "Total HVAC",
    "peak_cooling_kw_pct_change": "Peak cooling",
}

FEATURE_SETS = [
    "conventional_counts",
    "position_vector",
    "dynamic_hypergraph_summary",
    "conventional_plus_dynamic_hypergraph",
    "geometry_plus_dynamic_hypergraph",
    "raytrace_dynamic_hypergraph",
]

MODEL_IDS = {
    "conventional_counts": "M0",
    "position_vector": "M2",
    "dynamic_hypergraph_summary": "M4",
    "conventional_plus_dynamic_hypergraph": "M6",
    "geometry_plus_dynamic_hypergraph": "M7",
    "raytrace_dynamic_hypergraph": "M8",
}

MODEL_LABELS = {
    "conventional_counts": "M0 Conventional",
    "position_vector": "M2 Position encoding",
    "dynamic_hypergraph_summary": "M4 Dynamic HG",
    "conventional_plus_dynamic_hypergraph": "M6 Conventional + dynamic HG",
    "geometry_plus_dynamic_hypergraph": "M7 Geometric-potential dynamic HG",
    "raytrace_dynamic_hypergraph": "M8 Ray-traced dynamic HG",
}

MODEL_COLORS = {
    "conventional_counts": "#8F8F8F",
    "position_vector": "#D8A64E",
    "dynamic_hypergraph_summary": "#5BA58B",
    "conventional_plus_dynamic_hypergraph": "#2F7F73",
    "geometry_plus_dynamic_hypergraph": "#B64342",
    "raytrace_dynamic_hypergraph": "#72B7B2",
}

TRAIN_SIZES = [48, 96, 192, 288, 384]
N_REPEATS = 10
RANDOM_STATE = 42


def load_baseline_module():
    spec = importlib.util.spec_from_file_location("surrogate_baselines", BASELINE_SCRIPT)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot load {BASELINE_SCRIPT}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def read_data_with_raytrace(baseline) -> pd.DataFrame:
    df = baseline.read_data().copy()
    if OVERLAP_RAYTRACE_SUMMARY_CSV.exists() and not any(
        col.startswith("overlap_raytrace_") for col in df.columns
    ):
        ray = pd.read_csv(OVERLAP_RAYTRACE_SUMMARY_CSV)
        drop_cols = [col for col in ["layout_name", "sample_type", "N_tree"] if col in ray.columns]
        df = df.merge(ray.drop(columns=drop_cols, errors="ignore"), on="layout_id", how="left")
        for col in [col for col in df.columns if col.startswith("overlap_raytrace_")]:
            df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0.0)
    return df


def feature_columns(baseline, feature_set: str, df: pd.DataFrame) -> tuple[list[str], list[str]]:
    return baseline.feature_set_columns(feature_set, df)


def apply_nature_style() -> None:
    mpl.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "DejaVu Sans", "Liberation Sans"],
            "svg.fonttype": "none",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "font.size": 7.0,
            "axes.spines.right": False,
            "axes.spines.top": False,
            "axes.linewidth": 0.65,
            "axes.labelsize": 7.0,
            "axes.titlesize": 7.5,
            "xtick.labelsize": 6.5,
            "ytick.labelsize": 6.5,
            "xtick.major.width": 0.55,
            "ytick.major.width": 0.55,
            "xtick.major.size": 2.4,
            "ytick.major.size": 2.4,
            "legend.frameon": False,
            "legend.fontsize": 6.1,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "savefig.facecolor": "white",
        }
    )


def add_panel_label(ax: plt.Axes, label: str) -> None:
    ax.text(
        -0.11,
        1.04,
        label,
        transform=ax.transAxes,
        ha="left",
        va="bottom",
        fontsize=8.0,
        fontweight="bold",
    )


def save_figure(fig: plt.Figure, stem: str, width_mm: float = 183, height_mm: float = 78) -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    path = FIG_DIR / stem
    fig.set_size_inches(width_mm / 25.4, height_mm / 25.4)
    fig.savefig(path.with_suffix(".svg"), bbox_inches="tight")
    fig.savefig(path.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(path.with_suffix(".png"), dpi=600, bbox_inches="tight")
    fig.savefig(path.with_suffix(".tiff"), dpi=600, bbox_inches="tight")


def sample_train_indices(train_idx: pd.Index, train_size: int, repeat: int) -> pd.Index:
    if train_size >= len(train_idx):
        return train_idx
    rng = np.random.default_rng(RANDOM_STATE + train_size * 100 + repeat)
    sampled = rng.choice(train_idx.to_numpy(), size=train_size, replace=False)
    return pd.Index(sampled)


def run_one_fit(
    baseline,
    df: pd.DataFrame,
    train_idx: pd.Index,
    test_idx: pd.Index,
    feature_set: str,
    target: str,
    train_size: int,
    repeat: int,
) -> dict[str, object]:
    sampled_train_idx = sample_train_indices(train_idx, train_size, repeat)
    numeric_features, categorical_features = feature_columns(baseline, feature_set, df)
    features = numeric_features + categorical_features
    model = baseline.make_model(numeric_features, categorical_features)
    model.named_steps["model"].set_params(n_jobs=1, random_state=RANDOM_STATE + repeat)
    model.fit(df.loc[sampled_train_idx, features], df.loc[sampled_train_idx, target])
    pred = model.predict(df.loc[test_idx, features])
    true = df.loc[test_idx, target].to_numpy()
    return {
        "feature_set": feature_set,
        "model_id": MODEL_IDS[feature_set],
        "model_label": MODEL_LABELS[feature_set],
        "target": target,
        "target_label": TARGET_LABELS[target],
        "train_size": train_size,
        "repeat": repeat,
        "test_size": len(test_idx),
        "MAE": mean_absolute_error(true, pred),
        "RMSE": mean_squared_error(true, pred) ** 0.5,
        "R2": r2_score(true, pred),
    }


def make_learning_curves() -> tuple[pd.DataFrame, pd.DataFrame]:
    baseline = load_baseline_module()
    df = read_data_with_raytrace(baseline)
    random_df = df[df["sample_type"] == "random_stratified"].copy()
    train_idx, _, test_idx = baseline.stratified_random_split(random_df)
    if max(TRAIN_SIZES) != len(train_idx):
        raise ValueError(f"Expected full train size {max(TRAIN_SIZES)}, found {len(train_idx)}.")

    tasks = []
    for feature_set in FEATURE_SETS:
        for target in TARGETS:
            for train_size in TRAIN_SIZES:
                for repeat in range(N_REPEATS):
                    tasks.append((feature_set, target, train_size, repeat))

    n_jobs = min(8, os.cpu_count() or 1)
    rows = Parallel(n_jobs=n_jobs, prefer="threads")(
        delayed(run_one_fit)(baseline, df, train_idx, test_idx, feature_set, target, train_size, repeat)
        for feature_set, target, train_size, repeat in tasks
    )
    results = pd.DataFrame(rows)
    summary = (
        results.groupby(["feature_set", "model_id", "model_label", "target", "target_label", "train_size"], as_index=False)
        .agg(
            MAE_mean=("MAE", "mean"),
            MAE_std=("MAE", "std"),
            RMSE_mean=("RMSE", "mean"),
            RMSE_std=("RMSE", "std"),
            R2_mean=("R2", "mean"),
            R2_std=("R2", "std"),
        )
        .sort_values(["target", "feature_set", "train_size"])
    )
    return results, summary


def plot_learning_curves(summary: pd.DataFrame) -> None:
    apply_nature_style()
    fig, axes = plt.subplots(1, 2, figsize=(183 / 25.4, 72 / 25.4), sharex=True)
    for ax, target, panel in zip(axes, TARGETS, ["a", "b"]):
        target_data = summary[summary["target"] == target]
        for feature_set in FEATURE_SETS:
            data = target_data[target_data["feature_set"] == feature_set].sort_values("train_size")
            x = data["train_size"].to_numpy()
            y = data["RMSE_mean"].to_numpy()
            sd = data["RMSE_std"].fillna(0.0).to_numpy()
            color = MODEL_COLORS[feature_set]
            ax.plot(
                x,
                y,
                marker="o",
                markersize=3.4,
                linewidth=1.15,
                color=color,
                label=MODEL_LABELS[feature_set],
            )
            ax.fill_between(x, y - sd, y + sd, color=color, alpha=0.13, linewidth=0)
        ax.set_title(TARGET_LABELS[target], pad=4)
        ax.set_xlabel("Training layouts")
        ax.set_ylabel("Test RMSE (percentage points)")
        ax.set_xticks(TRAIN_SIZES)
        ax.set_xlim(min(TRAIN_SIZES) - 12, max(TRAIN_SIZES) + 12)
        ax.grid(axis="y", color="#E5E5E5", linewidth=0.45)
        add_panel_label(ax, panel)
    axes[0].legend(loc="upper right", handlelength=1.6)
    fig.subplots_adjust(left=0.07, right=0.99, top=0.88, bottom=0.19, wspace=0.28)
    save_figure(fig, "nature_surrogate_learning_curves", width_mm=183, height_mm=75)
    plt.close(fig)


def write_report(summary: pd.DataFrame) -> None:
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    full = summary[summary["train_size"] == max(TRAIN_SIZES)].copy()
    small = summary[summary["train_size"] == min(TRAIN_SIZES)].copy()
    lines = [
        "# Surrogate Learning Curve Summary",
        "",
        "## Design",
        "",
        f"- Fixed test set: 96 stratified-random layouts.",
        f"- Training sizes: {', '.join(str(v) for v in TRAIN_SIZES)} layouts.",
        f"- Repeats per size: {N_REPEATS}.",
        "- Compared models: M0 conventional layout descriptors, M2 fixed candidate-position encoding, M4 dynamic hypergraph descriptors, M6 conventional descriptors + dynamic hypergraph, M7 geometric-potential dynamic hypergraph, and M8 ray-traced dynamic hypergraph.",
        "",
        "## Full-Training RMSE",
        "",
    ]
    for target in TARGETS:
        lines.append(f"### {TARGET_LABELS[target]}")
        target_full = full[full["target"] == target].sort_values("RMSE_mean")
        for row in target_full.itertuples(index=False):
            lines.append(f"- {row.model_label}: RMSE={row.RMSE_mean:.3f}.")
        lines.append("")

    lines.extend(["## Small-Sample RMSE", ""])
    for target in TARGETS:
        lines.append(f"### {TARGET_LABELS[target]}")
        target_small = small[small["target"] == target].sort_values("RMSE_mean")
        for row in target_small.itertuples(index=False):
            lines.append(f"- {row.model_label}: RMSE={row.RMSE_mean:.3f} +/- {row.RMSE_std:.3f}.")
        lines.append("")

    lines.extend(
        [
            "## Output Files",
            "",
            "- `outputs/tables/surrogate_learning_curve_results.csv`",
            "- `outputs/tables/surrogate_learning_curve_summary.csv`",
            "- `outputs/figures/nature_surrogate_learning_curves.svg`",
        ]
    )
    (REPORT_DIR / "surrogate_learning_curve_summary.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    results, summary = make_learning_curves()
    TABLE_DIR.mkdir(parents=True, exist_ok=True)
    results.to_csv(TABLE_DIR / "surrogate_learning_curve_results.csv", index=False, encoding="utf-8-sig")
    summary.to_csv(TABLE_DIR / "surrogate_learning_curve_summary.csv", index=False, encoding="utf-8-sig")
    plot_learning_curves(summary)
    write_report(summary)
    print(f"Wrote learning-curve results: {TABLE_DIR / 'surrogate_learning_curve_results.csv'}")
    print(f"Wrote learning-curve figure: {FIG_DIR / 'nature_surrogate_learning_curves.svg'}")
    print(f"Wrote report: {REPORT_DIR / 'surrogate_learning_curve_summary.md'}")


if __name__ == "__main__":
    main()
