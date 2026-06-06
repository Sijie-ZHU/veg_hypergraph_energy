"""Make the manuscript surrogate-comparison plate for eight representative models.

The figure keeps the earlier six-panel layout but replaces the exploratory
M0-M8 set with the paper-facing M0-M7 set:

M0 Conventional layout descriptors
M1 Geometry-enhanced layout descriptors
M2 Fixed candidate-position encoding
M3 Static hypergraph descriptors
M4 Dynamic hypergraph descriptors
M5 Geometric-potential dynamic hypergraph
M6 Representative ray-traced dynamic hypergraph
M7 Annual-smoothed ray-traced dynamic hypergraph with heating-sensitive winter solar group

Panel b shows the three most representative stages: M0, M5, and M7.

Outputs overwrite the manuscript figure stem:
- outputs/figures/nature_surrogate_combined_comparison.png/pdf/svg/tiff
and also save learning-curve source data:
- outputs/tables/representative_surrogate_learning_curve_results.csv
- outputs/tables/representative_surrogate_learning_curve_summary.csv
"""

from __future__ import annotations

import importlib.util
import os
import sys
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.metrics import mean_squared_error


PROJECT_ROOT = Path(__file__).resolve().parents[1]
REP_SCRIPT = PROJECT_ROOT / "src" / "54_representative_model_comparison.py"
TABLE_DIR = PROJECT_ROOT / "outputs" / "tables"
FIG_DIR = PROJECT_ROOT / "outputs" / "figures"
REPORT_DIR = PROJECT_ROOT / "outputs" / "reports"

METRICS_CSV = TABLE_DIR / "representative_model_comparison_metrics.csv"
PREDICTIONS_CSV = TABLE_DIR / "representative_model_comparison_predictions.csv"
FIXED_PARETO_CSV = TABLE_DIR / "representative_model_comparison_fixed_pareto.csv"
REPEATED_PARETO_CSV = TABLE_DIR / "representative_model_comparison_repeated_pareto_summary.csv"
LEARNING_RESULTS_CSV = TABLE_DIR / "representative_surrogate_learning_curve_results.csv"
LEARNING_SUMMARY_CSV = TABLE_DIR / "representative_surrogate_learning_curve_summary.csv"

TARGET_ORDER = [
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

LEARNING_TARGETS = [
    "annual_total_hvac_kwh_pct_change",
    "peak_cooling_kw_pct_change",
]
TRAIN_SIZES = [48, 96, 192, 288, 384]
N_LEARNING_REPEATS = 10
RANDOM_STATE = 42

COLORS = {
    "grey": "#9AA3AD",
    "blue": "#5E7EC8",
    "gold": "#D8B765",
    "slate": "#7F91A3",
    "green": "#65A88E",
    "red": "#B94A48",
    "teal": "#4F9B92",
    "navy": "#4E82B4",
    "dark": "#30343B",
}

MODEL_COLORS = {
    "M0": COLORS["grey"],
    "M1": COLORS["blue"],
    "M2": COLORS["gold"],
    "M3": COLORS["slate"],
    "M4": COLORS["green"],
    "M5": COLORS["red"],
    "M6": COLORS["teal"],
    "M7": COLORS["navy"],
}

MODEL_SHORT_NAMES = {
    "M0": "Conventional",
    "M1": "Geometry-enhanced",
    "M2": "Position encoding",
    "M3": "Static HG",
    "M4": "Dynamic HG",
    "M5": "Geometric-potential dynamic HG",
    "M6": "Representative ray-traced HG",
    "M7": "Proposed ray-traced dynamic HG",
}


def green_error_cmap() -> mpl.colors.LinearSegmentedColormap:
    return mpl.colors.LinearSegmentedColormap.from_list(
        "green_error",
        ["#1F6B4F", "#5FA878", "#B7DDB8", "#EEF6E8", "#F8F4E8"],
    )


def load_rep_module():
    spec = importlib.util.spec_from_file_location("representative_models_for_combined_figure", REP_SCRIPT)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot load {REP_SCRIPT}")
    module = importlib.util.module_from_spec(spec)
    sys.modules["representative_models_for_combined_figure"] = module
    spec.loader.exec_module(module)
    return module


rep = load_rep_module()


def apply_style() -> None:
    mpl.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans", "sans-serif"],
            "svg.fonttype": "none",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "font.size": 10.8,
            "axes.spines.right": False,
            "axes.spines.top": False,
            "axes.linewidth": 0.8,
            "axes.labelsize": 10.8,
            "axes.titlesize": 11.6,
            "xtick.labelsize": 9.5,
            "ytick.labelsize": 9.5,
            "xtick.major.width": 0.65,
            "ytick.major.width": 0.65,
            "xtick.major.size": 2.8,
            "ytick.major.size": 2.8,
            "legend.frameon": False,
            "legend.fontsize": 8.8,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "savefig.facecolor": "white",
        }
    )


def add_panel_label(ax: plt.Axes, label: str) -> None:
    ax.text(
        -0.12,
        1.08,
        label,
        transform=ax.transAxes,
        ha="left",
        va="bottom",
        fontsize=15,
        fontweight="bold",
        color="black",
    )


def read_tables() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    for path in [METRICS_CSV, PREDICTIONS_CSV, FIXED_PARETO_CSV, REPEATED_PARETO_CSV]:
        if not path.exists():
            raise FileNotFoundError(f"Missing {path}. Run src/54_representative_model_comparison.py first.")
    return (
        pd.read_csv(METRICS_CSV),
        pd.read_csv(PREDICTIONS_CSV),
        pd.read_csv(FIXED_PARETO_CSV),
        pd.read_csv(REPEATED_PARETO_CSV),
    )


def sample_train_indices(train_idx: pd.Index, train_size: int, repeat: int) -> pd.Index:
    if train_size >= len(train_idx):
        return train_idx
    rng = np.random.default_rng(RANDOM_STATE + train_size * 100 + repeat)
    return pd.Index(rng.choice(train_idx.to_numpy(), size=train_size, replace=False))


def run_learning_fit(
    df: pd.DataFrame,
    feature_config: dict[str, tuple[list[str], list[str]]],
    train_idx: pd.Index,
    test_idx: pd.Index,
    model_id: str,
    target: str,
    train_size: int,
    repeat: int,
) -> dict[str, object]:
    meta = rep.MODEL_META[model_id]
    numeric_features, categorical_features = feature_config[meta["feature_key"]]
    features = numeric_features + categorical_features
    sampled_train_idx = sample_train_indices(train_idx, train_size, repeat)
    model = rep.sur.make_model(numeric_features, categorical_features)
    model.named_steps["model"].set_params(n_jobs=1, random_state=RANDOM_STATE + repeat)
    model.fit(df.loc[sampled_train_idx, features], df.loc[sampled_train_idx, target])
    pred = model.predict(df.loc[test_idx, features])
    true = df.loc[test_idx, target].to_numpy(dtype=float)
    return {
        "model_id": model_id,
        "model": meta["name"],
        "target": target,
        "target_label": TARGET_LABELS[target],
        "train_size": train_size,
        "repeat": repeat,
        "test_size": len(test_idx),
        "RMSE": float(mean_squared_error(true, pred) ** 0.5),
    }


def make_learning_curves(force: bool = False) -> tuple[pd.DataFrame, pd.DataFrame]:
    if LEARNING_RESULTS_CSV.exists() and LEARNING_SUMMARY_CSV.exists() and not force:
        return pd.read_csv(LEARNING_RESULTS_CSV), pd.read_csv(LEARNING_SUMMARY_CSV)

    df = rep.read_data()
    random_df = df[df["sample_type"].eq("random_stratified")].copy()
    train_idx, _, test_idx = rep.sur.stratified_random_split(random_df)
    feature_config = rep.feature_sets(df)
    tasks = [
        (model_id, target, train_size, repeat)
        for model_id in rep.MODEL_ORDER
        for target in LEARNING_TARGETS
        for train_size in TRAIN_SIZES
        for repeat in range(N_LEARNING_REPEATS)
    ]
    n_jobs = min(8, os.cpu_count() or 1)
    rows = Parallel(n_jobs=n_jobs, prefer="threads")(
        delayed(run_learning_fit)(df, feature_config, train_idx, test_idx, model_id, target, train_size, repeat)
        for model_id, target, train_size, repeat in tasks
    )
    results = pd.DataFrame(rows)
    summary = (
        results.groupby(["model_id", "model", "target", "target_label", "train_size"], as_index=False)
        .agg(RMSE_mean=("RMSE", "mean"), RMSE_std=("RMSE", "std"))
        .sort_values(["target", "model_id", "train_size"])
    )
    TABLE_DIR.mkdir(parents=True, exist_ok=True)
    results.to_csv(LEARNING_RESULTS_CSV, index=False, encoding="utf-8-sig")
    summary.to_csv(LEARNING_SUMMARY_CSV, index=False, encoding="utf-8-sig")
    return results, summary


def draw_panel_a(ax: plt.Axes, metrics: pd.DataFrame) -> None:
    test = metrics[metrics["split"].eq("test")].copy()
    rmse = test.pivot(index="model_id", columns="target", values="RMSE").reindex(rep.MODEL_ORDER)[TARGET_ORDER]
    baseline = rmse.loc["M0"]
    ratio = rmse.divide(baseline, axis=1)
    image = ax.imshow(ratio.to_numpy(), cmap=green_error_cmap(), vmin=0.42, vmax=1.25, aspect="auto")
    ax.set_xticks(np.arange(len(TARGET_ORDER)))
    ax.set_xticklabels([TARGET_LABELS[target] for target in TARGET_ORDER], rotation=28, ha="right")
    ax.set_yticks(np.arange(len(rep.MODEL_ORDER)))
    ax.set_yticklabels(rep.MODEL_ORDER)
    ax.set_title("Prediction error", pad=4)
    ax.set_xlabel("Target")
    ax.set_ylabel("Model")
    ax.tick_params(length=0)
    for i, model_id in enumerate(rep.MODEL_ORDER):
        for j, target in enumerate(TARGET_ORDER):
            value = rmse.loc[model_id, target]
            relative = ratio.loc[model_id, target]
            color = "white" if relative < 0.62 else "#272727"
            ax.text(j, i, f"{value:.3f}", ha="center", va="center", fontsize=8.3, color=color)
    for spine in ax.spines.values():
        spine.set_visible(False)
    cbar = plt.colorbar(image, ax=ax, fraction=0.046, pad=0.02)
    cbar.set_label("RMSE / M0", labelpad=4)
    cbar.ax.tick_params(labelsize=8.4, length=2)
    add_panel_label(ax, "a")


def draw_panel_b(ax: plt.Axes, predictions: pd.DataFrame) -> None:
    selected = ["M0", "M5", "M7"]
    target = "annual_total_hvac_kwh_pct_change"
    subset = predictions[
        predictions["split"].eq("test")
        & predictions["target"].eq(target)
        & predictions["model_id"].isin(selected)
    ].copy()
    lo = min(subset["y_true"].min(), subset["y_pred"].min()) - 0.12
    hi = max(subset["y_true"].max(), subset["y_pred"].max()) + 0.12
    ax.plot([lo, hi], [lo, hi], color=COLORS["dark"], linewidth=0.75, linestyle=(0, (3, 2)))
    markers = {"M0": "o", "M5": "^", "M7": "s"}
    for model_id in selected:
        data = subset[subset["model_id"].eq(model_id)]
        residual = data["y_pred"] - data["y_true"]
        rmse = float((residual**2).mean() ** 0.5)
        ss_res = float((residual**2).sum())
        ss_tot = float(((data["y_true"] - data["y_true"].mean()) ** 2).sum())
        r2 = 1.0 - ss_res / ss_tot if ss_tot else np.nan
        ax.scatter(
            data["y_true"],
            data["y_pred"],
            s=18,
            marker=markers[model_id],
            color=MODEL_COLORS[model_id],
            alpha=0.70,
            edgecolor="white",
            linewidth=0.35,
            label=f"{model_id} RMSE={rmse:.3f}, R$^2$={r2:.3f}",
        )
    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    ax.set_title("Total-HVAC prediction")
    ax.set_xlabel("EnergyPlus true (%)")
    ax.set_ylabel("Predicted (%)")
    ax.legend(loc="upper left", handletextpad=0.35)
    add_panel_label(ax, "b")


def draw_panel_c(ax: plt.Axes, metrics: pd.DataFrame) -> None:
    test = metrics[metrics["split"].eq("test")].copy()
    total = test[test["target"].eq("annual_total_hvac_kwh_pct_change")].set_index("model_id").reindex(rep.MODEL_ORDER)
    peak = test[test["target"].eq("peak_cooling_kw_pct_change")].set_index("model_id").reindex(rep.MODEL_ORDER)
    x = np.arange(len(rep.MODEL_ORDER))
    ax.plot(x, total["Top10Overlap"], marker="o", markersize=3.8, linewidth=1.1, color=COLORS["blue"], label="Total HVAC")
    ax.plot(x, peak["Top10Overlap"], marker="s", markersize=3.5, linewidth=1.1, color=COLORS["gold"], label="Peak cooling")
    ax.set_ylim(0.45, 1.04)
    ax.set_xticks(x)
    ax.set_xticklabels(rep.MODEL_ORDER, rotation=45, ha="right")
    ax.set_ylabel("Top-10 overlap")
    ax.set_xlabel("Model")
    ax.set_title("Top-10 ranking consistency")
    ax.legend(loc="lower left", handlelength=1.2)
    ax.grid(axis="y", color="#E5E5E5", linewidth=0.45)
    add_panel_label(ax, "c")


def draw_panel_d(ax: plt.Axes, repeated: pd.DataFrame) -> None:
    data = repeated.set_index("model_id").reindex(rep.MODEL_ORDER)
    values = data["pareto_f1_mean"]
    errors = data["pareto_f1_std"].fillna(0.0)
    y = np.arange(len(rep.MODEL_ORDER))
    x_min = max(0.38, float((values - errors).min()) - 0.03)
    x_max = min(0.98, float((values + errors).max()) + 0.10)
    ax.hlines(y, x_min, values, color="#D4D4D4", linewidth=0.8, zorder=1)
    ax.errorbar(values, y, xerr=errors, fmt="none", ecolor="#8F8F8F", elinewidth=0.75, capsize=2.2, capthick=0.75, zorder=2)
    ax.scatter(values, y, s=27, color=[MODEL_COLORS[m] for m in rep.MODEL_ORDER], edgecolor="white", linewidth=0.4, zorder=3)
    for value, err, yi in zip(values, errors, y):
        ax.text(value + err + 0.014, yi, f"{value:.2f}+/-{err:.2f}", va="center", fontsize=8.1, color=COLORS["dark"])
    ax.set_yticks(y)
    ax.set_yticklabels(rep.MODEL_ORDER)
    ax.invert_yaxis()
    ax.set_xlim(x_min, x_max)
    ax.set_xlabel("Pareto F1 (30 splits)")
    ax.set_title("Pareto-set consistency")
    add_panel_label(ax, "d")


def draw_learning_panel(ax: plt.Axes, learning: pd.DataFrame, target: str, label: str) -> None:
    target_data = learning[learning["target"].eq(target)]
    for model_id in rep.MODEL_ORDER:
        data = target_data[target_data["model_id"].eq(model_id)].sort_values("train_size")
        ax.plot(
            data["train_size"],
            data["RMSE_mean"],
            marker="o",
            markersize=2.8,
            linewidth=0.95,
            color=MODEL_COLORS[model_id],
            label=model_id,
        )
        ax.fill_between(
            data["train_size"].to_numpy(),
            (data["RMSE_mean"] - data["RMSE_std"]).to_numpy(),
            (data["RMSE_mean"] + data["RMSE_std"]).to_numpy(),
            color=MODEL_COLORS[model_id],
            alpha=0.11,
            linewidth=0,
        )
    ax.set_title(f"Learning curve: {TARGET_LABELS[target]}")
    ax.set_xlabel("Training layouts")
    ax.set_ylabel("Test RMSE")
    ax.set_xticks(TRAIN_SIZES)
    ax.grid(axis="y", color="#E5E5E5", linewidth=0.45)
    add_panel_label(ax, label)


def save_figure(fig: plt.Figure) -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    path = FIG_DIR / "nature_surrogate_combined_comparison"
    fig.savefig(path.with_suffix(".png"), dpi=600, bbox_inches="tight", pad_inches=0.03)
    fig.savefig(path.with_suffix(".pdf"), bbox_inches="tight", pad_inches=0.03)
    fig.savefig(path.with_suffix(".svg"), bbox_inches="tight", pad_inches=0.03)
    fig.savefig(path.with_suffix(".tiff"), dpi=600, bbox_inches="tight", pad_inches=0.03)


def write_notes() -> None:
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    lines = [
        "# Combined representative surrogate comparison figure",
        "",
        "## Panels",
        "",
        "- a: Fixed test-set RMSE across targets. Cell color shows RMSE relative to M0; cell text shows absolute RMSE.",
        "- b: Total-HVAC prediction scatter for M0, M5, and M7.",
        "- c: Optimization-oriented Top-10 ranking overlap.",
        "- d: Pareto-set F1 as the mean +/- standard deviation from 30 repeated stratified train/validation/test splits.",
        "- e-f: Learning curves for Total HVAC and peak cooling.",
        "",
        "## Model labels",
        "",
    ]
    for model_id in rep.MODEL_ORDER:
        lines.append(f"- {model_id}: {rep.MODEL_META[model_id]['name']}")
    lines.extend(
        [
            "",
            "## Outputs",
            "",
            "- outputs/figures/nature_surrogate_combined_comparison.png",
            "- outputs/figures/nature_surrogate_combined_comparison.pdf",
            "- outputs/figures/nature_surrogate_combined_comparison.svg",
            "- outputs/figures/nature_surrogate_combined_comparison.tiff",
            "- outputs/tables/representative_surrogate_learning_curve_summary.csv",
        ]
    )
    (REPORT_DIR / "nature_surrogate_combined_figure_notes.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    apply_style()
    metrics, predictions, _, repeated = read_tables()
    _, learning = make_learning_curves(force=False)

    fig = plt.figure(figsize=(205 / 25.4, 250 / 25.4), dpi=300)
    grid = fig.add_gridspec(3, 2, left=0.075, right=0.985, top=0.965, bottom=0.12, wspace=0.34, hspace=0.44)
    ax_a = fig.add_subplot(grid[0, 0])
    ax_b = fig.add_subplot(grid[0, 1])
    ax_c = fig.add_subplot(grid[1, 0])
    ax_d = fig.add_subplot(grid[1, 1])
    ax_e = fig.add_subplot(grid[2, 0])
    ax_f = fig.add_subplot(grid[2, 1])

    draw_panel_a(ax_a, metrics)
    draw_panel_b(ax_b, predictions)
    draw_panel_c(ax_c, metrics)
    draw_panel_d(ax_d, repeated)
    draw_learning_panel(ax_e, learning, "annual_total_hvac_kwh_pct_change", "e")
    draw_learning_panel(ax_f, learning, "peak_cooling_kw_pct_change", "f")

    legend_handles = [
        plt.Line2D(
            [0],
            [0],
            marker="o",
            linestyle="",
            markersize=6.2,
            markerfacecolor=MODEL_COLORS[model_id],
            markeredgecolor="white",
            label=f"{model_id} {MODEL_SHORT_NAMES[model_id]}",
        )
        for model_id in rep.MODEL_ORDER
    ]
    fig.legend(
        handles=legend_handles,
        loc="lower center",
        ncol=4,
        bbox_to_anchor=(0.53, 0.012),
        handletextpad=0.45,
        columnspacing=0.95,
    )
    save_figure(fig)
    plt.close(fig)
    write_notes()
    print(f"Wrote combined figure: {FIG_DIR / 'nature_surrogate_combined_comparison.png'}")


if __name__ == "__main__":
    main()
