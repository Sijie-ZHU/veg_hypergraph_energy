"""EnergyPlus quality control, result diagnostics, and Pareto screening.

The script intentionally depends only on the Python standard library, NumPy,
and Matplotlib because the local pandas/seaborn/scipy stack is not ABI-clean
with the installed NumPy version.
"""

from __future__ import annotations

import csv
import math
import re
from collections import Counter, defaultdict
from pathlib import Path

import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[1]
TABLE_DIR = PROJECT_ROOT / "outputs" / "tables"
FIG_DIR = PROJECT_ROOT / "outputs" / "figures"
REPORT_DIR = PROJECT_ROOT / "outputs" / "reports"

RESULTS_CSV = TABLE_DIR / "eplus_results_all_samples.csv"
ZONE_RESULTS_CSV = TABLE_DIR / "eplus_zone_results_all_samples.csv"
LAYOUTS_CSV = PROJECT_ROOT / "data" / "processed" / "layout_samples.csv"
MANIFEST_CSV = TABLE_DIR / "eplus_run_manifest_all_samples.csv"

N_ORDER = [4, 8, 12, 16]
ORIENTATION_ORDER = [
    "west_dominant",
    "south_west",
    "south_dominant",
    "east_west",
    "east_dominant",
    "north_dominant",
    "balanced",
    "south_limited",
]
DISTANCE_ORDER = ["near", "mixed", "far"]

METRICS = [
    "annual_cooling_kwh_pct_change",
    "annual_heating_kwh_pct_change",
    "annual_total_hvac_kwh_pct_change",
    "peak_cooling_kw_pct_change",
]
OBJECTIVES = [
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
            "axes.labelsize": 9.5,
            "xtick.labelsize": 8.5,
            "ytick.labelsize": 8.5,
            "legend.fontsize": 8.5,
            "axes.linewidth": 0.8,
            "axes.grid": True,
            "grid.color": "#e5e7eb",
            "grid.linewidth": 0.6,
        }
    )


def read_csv_dicts(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def write_csv_dicts(path: Path, rows: list[dict[str, object]], fieldnames: list[str] | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if fieldnames is None:
        seen: set[str] = set()
        fieldnames = []
        for row in rows:
            for key in row:
                if key not in seen:
                    seen.add(key)
                    fieldnames.append(key)
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def to_float(row: dict[str, object], key: str, default: float = math.nan) -> float:
    value = row.get(key, "")
    if value in ("", None):
        return default
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def to_int(row: dict[str, object], key: str, default: int = 0) -> int:
    value = row.get(key, "")
    if value in ("", None):
        return default
    try:
        return int(float(value))
    except (TypeError, ValueError):
        return default


def read_merged_rows() -> list[dict[str, object]]:
    results = read_csv_dicts(RESULTS_CSV)
    layouts = {row["layout_id"]: row for row in read_csv_dicts(LAYOUTS_CSV)}
    manifest = {row["layout_id"]: row for row in read_csv_dicts(MANIFEST_CSV)}
    layout_cols = [
        "orientation_pattern",
        "distance_pattern",
        "n_south",
        "n_east",
        "n_west",
        "n_north",
        "n_near",
        "n_far",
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
        "has_corner",
        "n_south_corner",
        "has_south_corner",
        "n_north_corner",
        "has_north_corner",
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
        "facade_entropy",
        "distance_entropy",
        "south_window_potential_index",
        "west_window_potential_index",
        "east_window_potential_index",
        "north_window_potential_index",
        "min_tree_distance",
        "mean_tree_spacing",
    ]
    merged: list[dict[str, object]] = []
    for row in results:
        out: dict[str, object] = dict(row)
        meta = layouts.get(row["layout_id"], {})
        for col in layout_cols:
            out[col] = meta.get(col, "")
        run = manifest.get(row["layout_id"], {})
        out["status"] = run.get("status", "")
        out["return_code"] = run.get("return_code", "")
        out["runtime_sec"] = run.get("runtime_sec", "")
        merged.append(out)
    return merged


def parse_severe_messages(run_dir: str) -> list[str]:
    err_path = Path(run_dir) / "eplusout.err"
    if not err_path.exists():
        return []
    messages = []
    for line in err_path.read_text(encoding="utf-8", errors="ignore").splitlines():
        if "** Severe" not in line:
            continue
        clean = re.sub(r"\s+", " ", line).strip()
        clean = clean.replace("** Severe **", "").strip()
        messages.append(clean)
    return messages


def categorize_severe(messages: list[str]) -> list[str]:
    categories = []
    for message in messages:
        if "CheckWarmupConvergence" in message:
            categories.append("warmup_convergence")
        else:
            categories.append("other")
    return sorted(set(categories))


def add_quality_flags(rows: list[dict[str, object]]) -> list[dict[str, object]]:
    flagged_rows = []
    for row in rows:
        out = dict(row)
        messages = parse_severe_messages(str(out.get("run_dir", "")))
        categories = categorize_severe(messages)
        has_sql_severe = to_float(out, "sql_severe_count", 0.0) > 0
        out["err_severe_count"] = len(messages)
        out["err_severe_categories"] = ";".join(categories)
        out["err_severe_messages"] = " | ".join(sorted(set(messages)))
        out["has_sql_severe"] = "1" if has_sql_severe else "0"
        out["has_warmup_severe"] = "1" if "warmup_convergence" in categories else "0"
        out["qc_flag"] = "review_warmup" if has_sql_severe else "pass"
        flagged_rows.append(out)
    return flagged_rows


def mean(values: list[float]) -> float:
    clean = [value for value in values if not math.isnan(value)]
    return sum(clean) / len(clean) if clean else math.nan


def build_group_summary(rows: list[dict[str, object]]) -> list[dict[str, object]]:
    grouped: dict[tuple[object, ...], list[dict[str, object]]] = defaultdict(list)
    for row in rows:
        key = (
            row.get("sample_type", ""),
            to_int(row, "N_tree"),
            row.get("orientation_pattern", ""),
            row.get("distance_pattern", ""),
        )
        grouped[key].append(row)

    output = []
    for (sample_type, n_tree, orientation, distance), group in sorted(grouped.items(), key=lambda item: item[0]):
        samples = len(group)
        success = sum(1 for row in group if row.get("status") == "success")
        severe = sum(1 for row in group if row.get("has_sql_severe") == "1")
        warmup = sum(1 for row in group if row.get("has_warmup_severe") == "1")
        output.append(
            {
                "sample_type": sample_type,
                "N_tree": n_tree,
                "orientation_pattern": orientation,
                "distance_pattern": distance,
                "samples": samples,
                "success": success,
                "severe_samples": severe,
                "warmup_severe_samples": warmup,
                "severe_sample_rate_pct": severe / samples * 100.0 if samples else 0.0,
                "mean_cooling_pct": mean([to_float(row, "annual_cooling_kwh_pct_change") for row in group]),
                "mean_heating_pct": mean([to_float(row, "annual_heating_kwh_pct_change") for row in group]),
                "mean_total_hvac_pct": mean([to_float(row, "annual_total_hvac_kwh_pct_change") for row in group]),
                "mean_peak_cooling_pct": mean([to_float(row, "peak_cooling_kw_pct_change") for row in group]),
            }
        )
    return output


def build_severe_summary(rows: list[dict[str, object]]) -> list[dict[str, object]]:
    counter: Counter[tuple[str, str]] = Counter()
    for row in rows:
        messages = str(row.get("err_severe_messages", ""))
        if not messages:
            continue
        for message in messages.split(" | "):
            category = "warmup_convergence" if "CheckWarmupConvergence" in message else "other"
            counter[(category, message)] += 1
    return [
        {"category": category, "message": message, "count": count}
        for (category, message), count in sorted(counter.items(), key=lambda item: (item[0][0], -item[1]))
    ]


def run_quality_control(rows: list[dict[str, object]]) -> list[dict[str, object]]:
    qc = add_quality_flags(rows)
    sample_fields = [
        "layout_id",
        "layout_name",
        "sample_type",
        "N_tree",
        "orientation_pattern",
        "distance_pattern",
        "n_south",
        "n_east",
        "n_west",
        "n_north",
        "n_corner",
        "status",
        "sql_warning_count",
        "sql_severe_count",
        "err_severe_count",
        "err_severe_categories",
        "has_sql_severe",
        "has_warmup_severe",
        "qc_flag",
        "annual_cooling_kwh_pct_change",
        "annual_heating_kwh_pct_change",
        "annual_total_hvac_kwh_pct_change",
        "peak_cooling_kw_pct_change",
        "run_dir",
    ]
    write_csv_dicts(TABLE_DIR / "qc_energyplus_sample_flags.csv", qc, sample_fields)
    write_csv_dicts(TABLE_DIR / "qc_energyplus_group_summary.csv", build_group_summary(qc))
    write_csv_dicts(TABLE_DIR / "qc_severe_message_summary.csv", build_severe_summary(qc))
    return qc


def save_figure(fig: plt.Figure, stem: str) -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG_DIR / f"{stem}.png", bbox_inches="tight")
    fig.savefig(FIG_DIR / f"{stem}.pdf", bbox_inches="tight")
    plt.close(fig)


def plot_qc_flags(rows: list[dict[str, object]]) -> None:
    nonbaseline = [row for row in rows if row["layout_id"] != "L0000"]
    by_n = []
    for n_tree in N_ORDER:
        group = [row for row in nonbaseline if to_int(row, "N_tree") == n_tree]
        severe = sum(1 for row in group if row["has_sql_severe"] == "1")
        by_n.append((n_tree, len(group), severe, severe / len(group) * 100.0 if group else 0.0))

    random_rows = [row for row in nonbaseline if row.get("sample_type") == "random_stratified"]
    by_orientation = []
    for orientation in ORIENTATION_ORDER:
        group = [row for row in random_rows if row.get("orientation_pattern") == orientation]
        severe = sum(1 for row in group if row["has_sql_severe"] == "1")
        by_orientation.append((orientation, len(group), severe, severe / len(group) * 100.0 if group else 0.0))

    fig, axes = plt.subplots(1, 2, figsize=(10.8, 4.1), dpi=300)
    axes[0].bar([str(x[0]) for x in by_n], [x[3] for x in by_n], color="#5E81AC")
    axes[0].set_title("Warmup-severe flag rate by tree count")
    axes[0].set_xlabel("Number of trees")
    axes[0].set_ylabel("Flagged samples (%)")
    axes[0].set_ylim(0, max(65, max(x[3] for x in by_n) + 8))
    for index, (_, total, severe, rate) in enumerate(by_n):
        axes[0].text(index, rate + 1.4, f"{severe}/{total}", ha="center", va="bottom", fontsize=8.5)

    y = np.arange(len(by_orientation))
    axes[1].barh(y, [x[3] for x in by_orientation], color="#A3BE8C")
    axes[1].set_yticks(y)
    axes[1].set_yticklabels([x[0] for x in by_orientation])
    axes[1].invert_yaxis()
    axes[1].set_title("Warmup-severe flag rate by orientation")
    axes[1].set_xlabel("Flagged samples (%)")
    axes[1].set_xlim(0, max(65, max(x[3] for x in by_orientation) + 8))
    for index, (_, total, severe, rate) in enumerate(by_orientation):
        axes[1].text(rate + 1.2, index, f"{severe}/{total}", ha="left", va="center", fontsize=8.3)

    fig.tight_layout()
    save_figure(fig, "qc_energyplus_warmup_flags")


def plot_metric_boxplots(rows: list[dict[str, object]]) -> None:
    nonbaseline = [row for row in rows if row["layout_id"] != "L0000"]
    metric_info = [
        ("annual_cooling_kwh_pct_change", "Annual cooling energy"),
        ("annual_heating_kwh_pct_change", "Annual heating energy"),
        ("annual_total_hvac_kwh_pct_change", "Annual total HVAC energy"),
        ("peak_cooling_kw_pct_change", "Peak cooling load"),
    ]
    colors = ["#8ecae6", "#219ebc", "#ffb703", "#fb8500"]
    rng = np.random.default_rng(7)

    fig, axes = plt.subplots(2, 2, figsize=(10.8, 7.2), dpi=300, sharex=True)
    for ax, (metric, title) in zip(axes.ravel(), metric_info):
        groups = [[to_float(row, metric) for row in nonbaseline if to_int(row, "N_tree") == n] for n in N_ORDER]
        box = ax.boxplot(groups, tick_labels=[str(n) for n in N_ORDER], patch_artist=True, widths=0.55, showfliers=False)
        for patch, color in zip(box["boxes"], colors):
            patch.set(facecolor=color, alpha=0.68, edgecolor="#374151")
        for element in ["whiskers", "caps", "medians"]:
            for artist in box[element]:
                artist.set(color="#374151", linewidth=0.9)
        for index, values in enumerate(groups, start=1):
            jitter = rng.normal(0, 0.045, len(values))
            ax.scatter(np.full(len(values), index) + jitter, values, s=7, color="#111827", alpha=0.24, linewidth=0)
        ax.axhline(0, color="#6b7280", linewidth=0.8, linestyle="--")
        ax.set_title(title)
        ax.set_xlabel("Number of trees")
        ax.set_ylabel("Change from no-tree baseline (%)")
    fig.tight_layout()
    save_figure(fig, "all_samples_energy_change_by_tree_count")


def heatmap_matrix(rows: list[dict[str, object]], metric: str) -> np.ndarray:
    matrix = np.full((len(ORIENTATION_ORDER), len(DISTANCE_ORDER)), np.nan)
    for i, orientation in enumerate(ORIENTATION_ORDER):
        for j, distance in enumerate(DISTANCE_ORDER):
            values = [
                to_float(row, metric)
                for row in rows
                if row.get("orientation_pattern") == orientation and row.get("distance_pattern") == distance
            ]
            matrix[i, j] = mean(values)
    return matrix


def plot_orientation_distance_heatmaps(rows: list[dict[str, object]]) -> None:
    random_rows = [row for row in rows if row.get("sample_type") == "random_stratified"]
    metric_info = [
        ("annual_cooling_kwh_pct_change", "Cooling energy"),
        ("annual_heating_kwh_pct_change", "Heating energy"),
        ("annual_total_hvac_kwh_pct_change", "Total HVAC energy"),
        ("peak_cooling_kw_pct_change", "Peak cooling load"),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(10.6, 7.7), dpi=300)
    for ax, (metric, title) in zip(axes.ravel(), metric_info):
        matrix = heatmap_matrix(random_rows, metric)
        vmin = float(np.nanmin(matrix))
        vmax = float(np.nanmax(matrix))
        if vmin < 0 < vmax:
            norm = mcolors.TwoSlopeNorm(vmin=vmin, vcenter=0.0, vmax=vmax)
        else:
            norm = mcolors.Normalize(vmin=vmin, vmax=vmax)
        im = ax.imshow(matrix, cmap="RdBu_r", norm=norm, aspect="auto")
        ax.set_xticks(np.arange(len(DISTANCE_ORDER)))
        ax.set_xticklabels(DISTANCE_ORDER)
        ax.set_yticks(np.arange(len(ORIENTATION_ORDER)))
        ax.set_yticklabels(ORIENTATION_ORDER)
        ax.set_title(title)
        ax.set_xlabel("Distance pattern")
        ax.set_ylabel("Orientation pattern")
        for i in range(matrix.shape[0]):
            for j in range(matrix.shape[1]):
                value = matrix[i, j]
                ax.text(j, i, f"{value:.2f}", ha="center", va="center", fontsize=7.4, color="#111827")
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03, label="Mean change (%)")
    fig.tight_layout()
    save_figure(fig, "all_samples_orientation_distance_heatmaps")


def non_dominated_mask(rows: list[dict[str, object]]) -> np.ndarray:
    values = np.array([[to_float(row, col) for col in OBJECTIVES] for row in rows], dtype=float)
    keep = np.ones(len(rows), dtype=bool)
    for i in range(len(rows)):
        dominated = np.all(values <= values[i], axis=1) & np.any(values < values[i], axis=1)
        dominated[i] = False
        keep[i] = not np.any(dominated)
    return keep


def sort_by_objectives(rows: list[dict[str, object]]) -> list[dict[str, object]]:
    return sorted(rows, key=lambda row: tuple(to_float(row, col) for col in OBJECTIVES))


def normalized_scores(rows: list[dict[str, object]]) -> list[float]:
    cols = OBJECTIVES + ["N_tree"]
    raw = np.array([[to_float(row, col) for col in cols] for row in rows], dtype=float)
    normalized = np.zeros_like(raw)
    for j in range(raw.shape[1]):
        col_min = np.nanmin(raw[:, j])
        col_max = np.nanmax(raw[:, j])
        normalized[:, j] = (raw[:, j] - col_min) / (col_max - col_min) if col_max > col_min else 0.0
    return list(0.32 * normalized[:, 0] + 0.32 * normalized[:, 1] + 0.24 * normalized[:, 2] + 0.12 * normalized[:, 3])


def build_pareto_and_representatives(rows: list[dict[str, object]]) -> tuple[list[dict[str, object]], list[dict[str, object]]]:
    candidates = [dict(row) for row in rows if row["layout_id"] != "L0000"]
    mask = non_dominated_mask(candidates)
    for row, keep in zip(candidates, mask):
        row["is_pareto_front"] = "1" if keep else "0"
    pareto = sort_by_objectives([row for row in candidates if row["is_pareto_front"] == "1"])
    write_csv_dicts(TABLE_DIR / "pareto_front_all_samples.csv", pareto)

    reps: list[tuple[str, dict[str, object]]] = []
    reps.append(("best_total_hvac", min(candidates, key=lambda row: to_float(row, "annual_total_hvac_kwh_pct_change"))))
    reps.append(("best_cooling_energy", min(candidates, key=lambda row: to_float(row, "annual_cooling_kwh_pct_change"))))
    reps.append(("best_peak_cooling", min(candidates, key=lambda row: to_float(row, "peak_cooling_kw_pct_change"))))

    useful = [
        row
        for row in candidates
        if to_float(row, "annual_total_hvac_kwh_pct_change") <= -2.0
        and to_float(row, "peak_cooling_kw_pct_change") <= -2.0
    ]
    if useful:
        reps.append(("heating_preserving_useful", min(useful, key=lambda row: to_float(row, "annual_heating_kwh_pct_change"))))

    scores = normalized_scores(candidates)
    reps.append(("balanced_energy_peak_heating_cost", candidates[int(np.argmin(scores))]))

    typical = [row for row in candidates if row.get("sample_type") == "typical"]
    if typical:
        reps.append(("best_typical_total_hvac", min(typical, key=lambda row: to_float(row, "annual_total_hvac_kwh_pct_change"))))

    for n_tree in N_ORDER:
        group = [row for row in candidates if to_int(row, "N_tree") == n_tree]
        if group:
            reps.append((f"best_total_hvac_N{n_tree}", min(group, key=lambda row: to_float(row, "annual_total_hvac_kwh_pct_change"))))

    rep_rows = []
    for role, row in reps:
        out = dict(row)
        out["representative_role"] = role
        rep_rows.append(out)

    first_cols = [
        "representative_role",
        "layout_id",
        "layout_name",
        "sample_type",
        "N_tree",
        "orientation_pattern",
        "distance_pattern",
        "annual_cooling_kwh_pct_change",
        "annual_heating_kwh_pct_change",
        "annual_total_hvac_kwh_pct_change",
        "peak_cooling_kw_pct_change",
        "is_pareto_front",
    ]
    write_csv_dicts(
        TABLE_DIR / "pareto_representative_solutions.csv",
        rep_rows,
        first_cols + [col for col in rep_rows[0].keys() if col not in first_cols],
    )
    return pareto, rep_rows


def plot_pareto_tradeoff(rows: list[dict[str, object]], pareto: list[dict[str, object]], reps: list[dict[str, object]]) -> None:
    candidates = [row for row in rows if row["layout_id"] != "L0000"]
    x = np.array([to_float(row, "annual_total_hvac_kwh_pct_change") for row in candidates])
    y = np.array([to_float(row, "peak_cooling_kw_pct_change") for row in candidates])
    c = np.array([to_float(row, "annual_heating_kwh_pct_change") for row in candidates])
    sizes = np.array([18 + to_int(row, "N_tree") * 2.2 for row in candidates])

    fig, ax = plt.subplots(figsize=(7.6, 5.8), dpi=300)
    scatter = ax.scatter(x, y, c=c, s=sizes, cmap="viridis", alpha=0.62, linewidth=0.0)
    ax.scatter(
        [to_float(row, "annual_total_hvac_kwh_pct_change") for row in pareto],
        [to_float(row, "peak_cooling_kw_pct_change") for row in pareto],
        facecolors="none",
        edgecolors="#d62728",
        linewidths=1.15,
        s=62,
        label="Pareto front",
    )

    label_roles = {
        "best_total_hvac",
        "best_peak_cooling",
        "heating_preserving_useful",
        "balanced_energy_peak_heating_cost",
    }
    label_rows = []
    seen = set()
    for row in reps:
        if row["representative_role"] in label_roles and row["layout_id"] not in seen:
            label_rows.append(row)
            seen.add(row["layout_id"])
    offsets = [(-0.18, -0.16), (0.06, -0.14), (0.06, 0.08), (-0.34, 0.09)]
    for row, (dx, dy) in zip(label_rows, offsets):
        ax.text(
            to_float(row, "annual_total_hvac_kwh_pct_change") + dx,
            to_float(row, "peak_cooling_kw_pct_change") + dy,
            f"{row['layout_id']}\nN={to_int(row, 'N_tree')}",
            fontsize=7.5,
            color="#111827",
            ha="left",
            va="center",
            bbox={"facecolor": "white", "edgecolor": "#d1d5db", "alpha": 0.86, "pad": 1.6},
        )

    cbar = fig.colorbar(scatter, ax=ax)
    cbar.set_label("Heating-energy increase (%)")
    ax.set_xlabel("Annual total HVAC energy change (%)")
    ax.set_ylabel("Peak cooling load change (%)")
    ax.set_title("Trade-off between annual energy, peak cooling, and heating penalty")
    ax.axhline(0, color="#6b7280", linestyle="--", linewidth=0.8)
    ax.axvline(0, color="#6b7280", linestyle="--", linewidth=0.8)
    ax.legend(loc="upper right", frameon=True)
    fig.tight_layout()
    save_figure(fig, "pareto_tradeoff_total_peak_heating")


def plot_zone_heatmap(reps: list[dict[str, object]]) -> None:
    zones = read_csv_dicts(ZONE_RESULTS_CSV)
    baseline = {row["zone"]: to_float(row, "zone_cooling_kwh") for row in zones if row["layout_id"] == "L0000"}

    role_order = [
        "best_total_hvac",
        "best_peak_cooling",
        "heating_preserving_useful",
        "balanced_energy_peak_heating_cost",
        "best_total_hvac_N4",
        "best_total_hvac_N8",
        "best_total_hvac_N12",
        "best_total_hvac_N16",
    ]
    selected = []
    seen = set()
    for role in role_order:
        match = next((row for row in reps if row["representative_role"] == role), None)
        if match and match["layout_id"] not in seen:
            selected.append(match)
            seen.add(match["layout_id"])

    selected_ids = {row["layout_id"] for row in selected}
    role_by_id = {row["layout_id"]: row["representative_role"] for row in selected}
    label_by_id = {row["layout_id"]: f"{row['representative_role']}\n{row['layout_id']}" for row in selected}

    zone_order = [
        "CORE_BOTTOM",
        "CORE_MID",
        "CORE_TOP",
        "PERIMETER_BOT_ZN_1",
        "PERIMETER_BOT_ZN_2",
        "PERIMETER_BOT_ZN_3",
        "PERIMETER_BOT_ZN_4",
        "PERIMETER_MID_ZN_1",
        "PERIMETER_MID_ZN_2",
        "PERIMETER_MID_ZN_3",
        "PERIMETER_MID_ZN_4",
        "PERIMETER_TOP_ZN_1",
        "PERIMETER_TOP_ZN_2",
        "PERIMETER_TOP_ZN_3",
        "PERIMETER_TOP_ZN_4",
    ]
    value_map = {}
    table_rows = []
    for row in zones:
        if row["layout_id"] not in selected_ids:
            continue
        base = baseline.get(row["zone"], math.nan)
        value = (to_float(row, "zone_cooling_kwh") - base) / base * 100.0 if base else math.nan
        key = (row["zone"], label_by_id[row["layout_id"]])
        value_map[key] = value
        table_rows.append(
            {
                "representative_role": role_by_id[row["layout_id"]],
                "layout_id": row["layout_id"],
                "layout_name": row["layout_name"],
                "zone": row["zone"],
                "zone_cooling_pct_change": value,
            }
        )
    write_csv_dicts(TABLE_DIR / "zone_cooling_delta_representative_solutions.csv", table_rows)

    labels = [label_by_id[row["layout_id"]] for row in selected]
    matrix = np.array([[value_map.get((zone, label), math.nan) for label in labels] for zone in zone_order], dtype=float)

    fig, ax = plt.subplots(figsize=(9.6, 6.7), dpi=300)
    vmin = float(np.nanmin(matrix))
    vmax = max(0.0, float(np.nanmax(matrix)))
    im = ax.imshow(matrix, cmap="RdBu_r", norm=mcolors.Normalize(vmin=vmin, vmax=vmax), aspect="auto")
    ax.set_xticks(np.arange(len(labels)))
    ax.set_xticklabels(labels, rotation=35, ha="right")
    ax.set_yticks(np.arange(len(zone_order)))
    ax.set_yticklabels(zone_order)
    for i in range(matrix.shape[0]):
        for j in range(matrix.shape[1]):
            value = matrix[i, j]
            ax.text(j, i, f"{value:.1f}", ha="center", va="center", fontsize=6.7, color="#111827")
    fig.colorbar(im, ax=ax, fraction=0.032, pad=0.025, label="Zone cooling-energy change (%)")
    ax.set_xlabel("Representative solution")
    ax.set_ylabel("Thermal zone")
    ax.set_title("Zone-level cooling-energy response of representative layouts")
    fig.tight_layout()
    save_figure(fig, "zone_cooling_delta_representative_solutions")


def write_report(rows: list[dict[str, object]], pareto: list[dict[str, object]], reps: list[dict[str, object]]) -> None:
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    nonbaseline = [row for row in rows if row["layout_id"] != "L0000"]
    flagged = sum(1 for row in nonbaseline if row["has_sql_severe"] == "1")
    success = sum(1 for row in rows if row.get("status") == "success")
    by_n_lines = []
    for n_tree in N_ORDER:
        group = [row for row in nonbaseline if to_int(row, "N_tree") == n_tree]
        severe = sum(1 for row in group if row["has_sql_severe"] == "1")
        by_n_lines.append(f"- N={n_tree}: {severe}/{len(group)} flagged ({severe / len(group) * 100.0:.1f}%)")

    rep_by_role = {row["representative_role"]: row for row in reps}
    best_total = rep_by_role["best_total_hvac"]
    best_peak = rep_by_role["best_peak_cooling"]
    heating_preserving = rep_by_role["heating_preserving_useful"]

    warmup_path = TABLE_DIR / "qc_warmup_sensitivity_results.csv"
    warmup_section = ""
    if warmup_path.exists():
        warmup_rows = read_csv_dicts(warmup_path)
        warmup_nonbaseline = [row for row in warmup_rows if row["layout_id"] != "L0000"]
        rerun_severe = sum(1 for row in warmup_rows if to_int(row, "rerun_severe_count") > 0)
        max_total_delta = max(abs(to_float(row, "annual_total_hvac_kwh_pct_change_delta_pp")) for row in warmup_nonbaseline)
        max_cooling_delta = max(abs(to_float(row, "annual_cooling_kwh_pct_change_delta_pp")) for row in warmup_nonbaseline)
        max_peak_delta = max(abs(to_float(row, "peak_cooling_kw_pct_change_delta_pp")) for row in warmup_nonbaseline)
        max_heating_delta = max(abs(to_float(row, "annual_heating_kwh_pct_change_delta_pp")) for row in warmup_nonbaseline)
        warmup_section = f"""
## Warmup sensitivity spot check

- Spot-check layouts: {", ".join(row["layout_id"] for row in warmup_rows)}
- Maximum warmup days increased from 25 to 100.
- Rerun severe messages: {rerun_severe}/{len(warmup_rows)}
- Maximum change in reported cooling reduction: {max_cooling_delta:.3f} percentage points.
- Maximum change in reported total-HVAC reduction: {max_total_delta:.3f} percentage points.
- Maximum change in reported peak-cooling reduction: {max_peak_delta:.3f} percentage points.
- Maximum change in reported heating penalty: {max_heating_delta:.3f} percentage points.
"""

    text = f"""# EnergyPlus QC and Result Screening Summary

## QC overview

- Total simulated samples: {len(rows)}
- Non-baseline vegetation samples: {len(nonbaseline)}
- EnergyPlus successful runs: {success}/{len(rows)}
- Samples with SQL severe messages: {flagged}/{len(nonbaseline)} non-baseline samples
- Parsed severe messages are warmup convergence messages in the `.err` files.

## Warmup flag distribution

{chr(10).join(by_n_lines)}

{warmup_section}

## Main sample-level trends

- Increasing tree count generally increases cooling-energy and peak-load reductions.
- The same increase in tree count also increases heating-energy penalty.
- Near layouts tend to produce stronger cooling and peak-load reductions than far layouts.

## Pareto and representative solutions

- Pareto-front samples under total HVAC, peak cooling, and heating penalty objectives: {len(pareto)}
- Best annual total HVAC: {best_total['layout_id']} ({best_total['layout_name']}), total HVAC {to_float(best_total, 'annual_total_hvac_kwh_pct_change'):+.2f}%, cooling {to_float(best_total, 'annual_cooling_kwh_pct_change'):+.2f}%, heating {to_float(best_total, 'annual_heating_kwh_pct_change'):+.2f}%, peak cooling {to_float(best_total, 'peak_cooling_kw_pct_change'):+.2f}%.
- Best peak cooling: {best_peak['layout_id']} ({best_peak['layout_name']}), total HVAC {to_float(best_peak, 'annual_total_hvac_kwh_pct_change'):+.2f}%, cooling {to_float(best_peak, 'annual_cooling_kwh_pct_change'):+.2f}%, heating {to_float(best_peak, 'annual_heating_kwh_pct_change'):+.2f}%, peak cooling {to_float(best_peak, 'peak_cooling_kw_pct_change'):+.2f}%.
- Heating-preserving useful solution: {heating_preserving['layout_id']} ({heating_preserving['layout_name']}), total HVAC {to_float(heating_preserving, 'annual_total_hvac_kwh_pct_change'):+.2f}%, heating {to_float(heating_preserving, 'annual_heating_kwh_pct_change'):+.2f}%.
"""
    (REPORT_DIR / "energyplus_qc_result_pareto_summary.md").write_text(text, encoding="utf-8")


def main() -> None:
    configure_style()
    rows = read_merged_rows()
    qc = run_quality_control(rows)
    plot_qc_flags(qc)
    plot_metric_boxplots(qc)
    plot_orientation_distance_heatmaps(qc)
    pareto, reps = build_pareto_and_representatives(qc)
    plot_pareto_tradeoff(qc, pareto, reps)
    plot_zone_heatmap(reps)
    write_report(qc, pareto, reps)

    print(f"QC sample flags: {TABLE_DIR / 'qc_energyplus_sample_flags.csv'}")
    print(f"Pareto front: {TABLE_DIR / 'pareto_front_all_samples.csv'}")
    print(f"Representative solutions: {TABLE_DIR / 'pareto_representative_solutions.csv'}")
    print(f"Report: {REPORT_DIR / 'energyplus_qc_result_pareto_summary.md'}")


if __name__ == "__main__":
    main()
