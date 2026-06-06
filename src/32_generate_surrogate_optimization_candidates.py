"""Generate surrogate-screened optimization candidates for vegetation layouts.

This script uses the proposed M9 feature representation
(layout geometry + tree-count overlap ray-traced dynamic hypergraph summary) to screen a larger
pool of legal vegetation layouts without running EnergyPlus for every
candidate.

Outputs:
- outputs/tables/optimization_candidate_pool_predictions.csv
- outputs/tables/optimization_candidate_pool_summary.csv
- outputs/tables/optimization_fixed_n_pareto.csv
- outputs/tables/optimization_cross_n_cost_pareto.csv
- outputs/tables/optimization_representative_layouts.csv
- outputs/figures/nature_optimization_candidate_pareto.png/pdf/svg/tiff
- outputs/reports/optimization_candidate_pool_summary.md
"""

from __future__ import annotations

import importlib.util
import random
import sys
from collections import Counter
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
DATA_DIR = PROJECT_ROOT / "data"
TABLE_DIR = PROJECT_ROOT / "outputs" / "tables"
FIG_DIR = PROJECT_ROOT / "outputs" / "figures"
REPORT_DIR = PROJECT_ROOT / "outputs" / "reports"

LAYOUTS_CSV = DATA_DIR / "processed" / "layout_samples.csv"
POTENTIAL_EDGES_CSV = DATA_DIR / "hypergraph" / "tree_window_time_potential_edges.csv"
RAYTRACE_EDGES_CSV = DATA_DIR / "raytrace_hypergraph" / "tree_window_time_raytrace_edges.csv"
RAYTRACE_TRAIN_SUMMARY_CSV = DATA_DIR / "raytrace_hypergraph" / "layout_raytrace_summary.csv"
OVERLAP_TRAIN_SUMMARY_CSV = DATA_DIR / "raytrace_hypergraph" / "layout_overlap_tree_raytrace_summary.csv"

POOL_REPEATS_PER_STRATUM = 60
RANDOM_SEED = 20260523
FEATURE_SET = "tree_overlap_raytrace_dynamic_hypergraph"

TREE_NUMBERS = [4, 8, 12, 16]
ORIENTATION_PATTERNS = [
    "west_dominant",
    "south_dominant",
    "east_dominant",
    "north_dominant",
    "south_west",
    "east_west",
    "balanced",
    "south_limited",
]
DISTANCE_PATTERNS = ["near", "far", "mixed"]

TARGETS = [
    "annual_cooling_kwh_pct_change",
    "annual_heating_kwh_pct_change",
    "annual_total_hvac_kwh_pct_change",
    "peak_cooling_kw_pct_change",
]

OBJECTIVE_COLUMNS = [
    "pred_annual_total_hvac_kwh_pct_change",
    "pred_peak_cooling_kw_pct_change",
    "pred_annual_heating_kwh_pct_change",
]

MODEL_CODE = {
    "M9": "geometry_plus_tree_overlap_raytraced_dynamic_hypergraph",
}


def load_module(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot import module from {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


layout_mod = load_module(SRC_DIR / "02_generate_layout_samples.py", "layout_sampling_for_surrogate_optimization")
surrogate_mod = load_module(SRC_DIR / "25_train_surrogate_baselines.py", "surrogate_baselines_for_optimization")
overlap_mod = load_module(SRC_DIR / "42_build_overlap_raytrace_features.py", "overlap_raytrace_for_surrogate_optimization")


def configure_style() -> None:
    plt.rcParams.update(
        {
            "figure.dpi": 300,
            "savefig.dpi": 300,
            "font.family": "Arial",
            "axes.titlesize": 8.5,
            "axes.labelsize": 8.0,
            "xtick.labelsize": 7.0,
            "ytick.labelsize": 7.0,
            "legend.fontsize": 6.8,
            "axes.linewidth": 0.7,
            "xtick.major.width": 0.7,
            "ytick.major.width": 0.7,
            "xtick.major.size": 3,
            "ytick.major.size": 3,
            "axes.grid": True,
            "grid.color": "#e5e5e5",
            "grid.linewidth": 0.5,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def existing_layout_keys(layouts: pd.DataFrame, all_position_ids: list[str]) -> set[tuple[int, ...]]:
    keys = set()
    for _, row in layouts.iterrows():
        keys.add(tuple(int(row[f"z_{pid}"]) for pid in all_position_ids))
    return keys


def selected_position_string(row: pd.Series, all_position_ids: list[str]) -> str:
    selected = [pid for pid in all_position_ids if int(row.get(f"z_{pid}", 0)) == 1]
    return ";".join(selected)


def safe_id(text: str) -> str:
    return "_".join("".join(char if char.isalnum() else "_" for char in text).strip("_").split("_"))


def generate_candidate_pool() -> tuple[pd.DataFrame, pd.DataFrame]:
    candidates = layout_mod.load_candidates()
    candidates_by_id = layout_mod.candidate_lookup(candidates)
    all_position_ids = [candidate.position_id for candidate in candidates]
    groups = layout_mod.group_candidates(candidates)
    rng = random.Random(RANDOM_SEED)

    existing_layouts = pd.read_csv(LAYOUTS_CSV)
    used_layout_keys = existing_layout_keys(existing_layouts, all_position_ids)

    records: list[dict[str, object]] = []
    stratum_rows: list[dict[str, object]] = []

    for n_tree in TREE_NUMBERS:
        for orientation_pattern in ORIENTATION_PATTERNS:
            for distance_pattern in DISTANCE_PATTERNS:
                generated = 0
                failed = False
                for repeat in range(1, POOL_REPEATS_PER_STRATUM + 1):
                    try:
                        selected_ids = layout_mod.generate_random_layout(
                            n_tree=n_tree,
                            orientation_pattern=orientation_pattern,
                            distance_pattern=distance_pattern,
                            candidates_by_id=candidates_by_id,
                            all_position_ids=all_position_ids,
                            groups=groups,
                            used_layout_keys=used_layout_keys,
                            rng=rng,
                        )
                    except RuntimeError:
                        failed = True
                        break

                    layout_id = f"O{len(records) + 1:06d}"
                    record = layout_mod.make_layout_record(
                        layout_id=layout_id,
                        layout_name=f"opt_{n_tree}_{orientation_pattern}_{distance_pattern}_{repeat:03d}",
                        sample_type="optimization_candidate",
                        selected_ids=selected_ids,
                        all_position_ids=all_position_ids,
                        candidates_by_id=candidates_by_id,
                        orientation_pattern=orientation_pattern,
                        distance_pattern=distance_pattern,
                    )
                    record["selected_positions"] = ";".join(selected_ids)
                    records.append(record)
                    used_layout_keys.add(layout_mod.layout_key(selected_ids, all_position_ids))
                    generated += 1

                stratum_rows.append(
                    {
                        "N_tree": n_tree,
                        "orientation_pattern": orientation_pattern,
                        "distance_pattern": distance_pattern,
                        "requested": POOL_REPEATS_PER_STRATUM,
                        "generated": generated,
                        "status": "exhausted_unique_layouts" if failed else "complete",
                    }
                )

    pool = pd.DataFrame(records)
    stratum_summary = pd.DataFrame(stratum_rows)
    return pool, stratum_summary


def corrected_group_weights(edges: list[dict[str, object]]) -> tuple[float, float, float]:
    """Return raw total, union-corrected total, and correction factor.

    The candidate pool must use the same approximate shadow-overlap correction
    as the training hypergraph summary. Edges grouped here share one window and
    one time group, so their constants are the same and only the tree-specific
    geometric factors differ.
    """

    raw_total = sum(float(edge["weight"]) for edge in edges)
    if not edges or raw_total <= 0.0:
        return raw_total, raw_total, 1.0

    first = edges[0]
    cap = (
        float(first["window_area_m2"])
        * float(first["orientation_time_factor"])
        * float(first["one_minus_tau"])
        * float(first["shgc"])
    )
    unshaded_fraction = 1.0
    for edge in edges:
        geom = min(1.0, max(0.0, float(edge["geometric_factor"])))
        unshaded_fraction *= 1.0 - geom
    union_total = cap * (1.0 - unshaded_fraction)
    correction_factor = min(1.0, union_total / raw_total)
    return raw_total, union_total, correction_factor


def summarize_edges_for_layouts(pool: pd.DataFrame, all_position_ids: list[str]) -> pd.DataFrame:
    potential = pd.read_csv(POTENTIAL_EDGES_CSV)
    potential["weight"] = pd.to_numeric(potential["weight"], errors="coerce").fillna(0.0)
    time_groups = sorted(potential["time_group"].dropna().unique())
    facades = ["South", "East", "West", "North"]
    zones = sorted(potential["zone"].dropna().unique())
    feature_columns = [
        "hyperedge_count",
        "total_weight",
        *[f"weight_time_{time_group}" for time_group in time_groups],
        *[f"weight_facade_{facade.lower()}" for facade in facades],
        *[f"weight_zone_{zone}" for zone in zones],
    ]

    by_position = pd.DataFrame(0.0, index=all_position_ids, columns=feature_columns)
    count_by_position = potential.groupby("position_id").size()
    by_position.loc[count_by_position.index, "hyperedge_count"] = count_by_position.astype(float)
    total_by_position = potential.groupby("position_id")["weight"].sum()
    by_position.loc[total_by_position.index, "total_weight"] = total_by_position

    for time_group, group in potential.groupby("time_group"):
        col = f"weight_time_{time_group}"
        weights = group.groupby("position_id")["weight"].sum()
        by_position.loc[weights.index, col] = weights
    for facade, group in potential.groupby("facade"):
        col = f"weight_facade_{str(facade).lower()}"
        weights = group.groupby("position_id")["weight"].sum()
        by_position.loc[weights.index, col] = weights
    for zone, group in potential.groupby("zone"):
        col = f"weight_zone_{zone}"
        weights = group.groupby("position_id")["weight"].sum()
        by_position.loc[weights.index, col] = weights

    z_matrix = pool[[f"z_{pid}" for pid in all_position_ids]].to_numpy(dtype=float)
    summary_values = z_matrix @ by_position.to_numpy(dtype=float)
    summary = pd.DataFrame(summary_values, columns=feature_columns)
    summary["hyperedge_count"] = summary["hyperedge_count"].round().astype(int)

    return pd.concat(
        [
            pool[["layout_id", "layout_name", "sample_type", "N_tree"]].reset_index(drop=True),
            summary.reset_index(drop=True),
        ],
        axis=1,
    )


def summarize_raytrace_edges_for_layouts(pool: pd.DataFrame, all_position_ids: list[str]) -> pd.DataFrame:
    edges = pd.read_csv(RAYTRACE_EDGES_CSV)
    edges["raytrace_weight"] = pd.to_numeric(edges["raytrace_weight"], errors="coerce").fillna(0.0)
    time_groups = sorted(edges["time_group"].dropna().unique())
    facades = ["South", "East", "West", "North"]
    zones = sorted(edges["zone"].dropna().unique())
    feature_columns = [
        "raytrace_hyperedge_count",
        "raytrace_total_weight",
        *[f"raytrace_weight_time_{time_group}" for time_group in time_groups],
        *[f"raytrace_weight_facade_{facade.lower()}" for facade in facades],
        *[f"raytrace_weight_zone_{safe_id(str(zone))}" for zone in zones],
    ]

    by_position = pd.DataFrame(0.0, index=all_position_ids, columns=feature_columns)
    count_by_position = edges.groupby("position_id").size()
    by_position.loc[count_by_position.index, "raytrace_hyperedge_count"] = count_by_position.astype(float)
    total_by_position = edges.groupby("position_id")["raytrace_weight"].sum()
    by_position.loc[total_by_position.index, "raytrace_total_weight"] = total_by_position

    for time_group, group in edges.groupby("time_group"):
        col = f"raytrace_weight_time_{time_group}"
        weights = group.groupby("position_id")["raytrace_weight"].sum()
        by_position.loc[weights.index, col] = weights
    for facade, group in edges.groupby("facade"):
        col = f"raytrace_weight_facade_{str(facade).lower()}"
        weights = group.groupby("position_id")["raytrace_weight"].sum()
        by_position.loc[weights.index, col] = weights
    for zone, group in edges.groupby("zone"):
        col = f"raytrace_weight_zone_{safe_id(str(zone))}"
        weights = group.groupby("position_id")["raytrace_weight"].sum()
        by_position.loc[weights.index, col] = weights

    z_matrix = pool[[f"z_{pid}" for pid in all_position_ids]].to_numpy(dtype=float)
    summary_values = z_matrix @ by_position.to_numpy(dtype=float)
    summary = pd.DataFrame(summary_values, columns=feature_columns)
    summary["raytrace_hyperedge_count"] = summary["raytrace_hyperedge_count"].round().astype(int)
    return pd.concat(
        [
            pool[["layout_id", "layout_name", "sample_type", "N_tree"]].reset_index(drop=True),
            summary.reset_index(drop=True),
        ],
        axis=1,
    )


def training_data_with_overlap_raytrace() -> pd.DataFrame:
    train_df = surrogate_mod.read_data().copy()
    overlap = pd.read_csv(OVERLAP_TRAIN_SUMMARY_CSV)
    drop_cols = [col for col in ["layout_name", "sample_type", "N_tree"] if col in overlap.columns]
    train_df = train_df.merge(overlap.drop(columns=drop_cols, errors="ignore"), on="layout_id", how="left")
    for col in [col for col in train_df.columns if col.startswith("overlap_raytrace_")]:
        train_df[col] = pd.to_numeric(train_df[col], errors="coerce").fillna(0.0)
    return train_df


def m9_feature_columns(df: pd.DataFrame) -> tuple[list[str], list[str]]:
    geometry_numeric = [col for col in surrogate_mod.GEOMETRY_NUMERIC if col in df.columns]
    raytrace_numeric = sorted(col for col in df.columns if col.startswith("overlap_raytrace_"))
    categorical_features = [col for col in surrogate_mod.GEOMETRY_CATEGORICAL if col in df.columns]
    return list(dict.fromkeys(geometry_numeric + raytrace_numeric)), categorical_features


def prepare_prediction_frame(pool: pd.DataFrame, raytrace_summary: pd.DataFrame, train_df: pd.DataFrame) -> tuple[pd.DataFrame, list[str], list[str]]:
    df = pool.merge(raytrace_summary.drop(columns=["layout_name", "sample_type", "N_tree"], errors="ignore"), on="layout_id", how="left")
    numeric_features, categorical_features = m9_feature_columns(train_df)

    for col in numeric_features:
        if col not in df.columns:
            df[col] = 0.0
        df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0.0)
    for col in categorical_features:
        if col not in df.columns:
            df[col] = "none"
        df[col] = df[col].fillna("none").astype(str)

    return df, numeric_features, categorical_features


def train_final_models_and_predict(df: pd.DataFrame, numeric_features: list[str], categorical_features: list[str]) -> pd.DataFrame:
    train_df = training_data_with_overlap_raytrace()
    features = numeric_features + categorical_features
    for col in numeric_features:
        if col not in train_df.columns:
            train_df[col] = 0.0
        train_df[col] = pd.to_numeric(train_df[col], errors="coerce").fillna(0.0)
    for col in categorical_features:
        if col not in train_df.columns:
            train_df[col] = "none"
        train_df[col] = train_df[col].fillna("none").astype(str)

    pred_df = df.copy()
    for target in TARGETS:
        model = surrogate_mod.make_model(numeric_features, categorical_features)
        model.fit(train_df[features], train_df[target])
        pred_df[f"pred_{target}"] = model.predict(pred_df[features])
    return pred_df


def pareto_mask(values: np.ndarray) -> np.ndarray:
    """Return True for nondominated rows. All objectives are minimized."""
    if len(values) == 0:
        return np.array([], dtype=bool)
    mask = np.ones(values.shape[0], dtype=bool)
    for i in range(values.shape[0]):
        if not mask[i]:
            continue
        dominated_by_any = np.all(values <= values[i], axis=1) & np.any(values < values[i], axis=1)
        if dominated_by_any.any():
            mask[i] = False
    return mask


def normalized_distance_to_ideal(df: pd.DataFrame, objective_cols: list[str]) -> pd.Series:
    values = df[objective_cols].astype(float)
    mins = values.min(axis=0)
    ranges = values.max(axis=0) - mins
    ranges = ranges.replace(0, 1.0)
    normalized = (values - mins) / ranges
    return (normalized.pow(2).sum(axis=1) ** 0.5)


def add_selected_positions(df: pd.DataFrame, all_position_ids: list[str]) -> pd.DataFrame:
    out = df.copy()
    out["selected_positions"] = out.apply(lambda row: selected_position_string(row, all_position_ids), axis=1)
    return out


def select_representatives(fixed_pareto: pd.DataFrame, cross_pareto: pd.DataFrame) -> pd.DataFrame:
    rows = []

    def add_row(source_df: pd.DataFrame, source: str, criterion: str, idx) -> None:
        if idx is None or pd.isna(idx):
            return
        row = source_df.loc[idx].copy()
        row["representative_source"] = source
        row["representative_criterion"] = criterion
        rows.append(row)

    for n_tree, group in fixed_pareto.groupby("N_tree"):
        label = f"fixed_N_{int(n_tree)}"
        add_row(group, label, "minimum_total_hvac", group["pred_annual_total_hvac_kwh_pct_change"].idxmin())
        add_row(group, label, "minimum_peak_cooling", group["pred_peak_cooling_kw_pct_change"].idxmin())
        add_row(group, label, "heating_preserving", group["pred_annual_heating_kwh_pct_change"].idxmin())
        balanced_idx = normalized_distance_to_ideal(group, OBJECTIVE_COLUMNS).idxmin()
        add_row(group, label, "balanced_energy_peak_heating", balanced_idx)

    if not cross_pareto.empty:
        add_row(cross_pareto, "cost_aware", "minimum_tree_count_then_total", cross_pareto.sort_values(["N_tree", "pred_annual_total_hvac_kwh_pct_change"]).index[0])
        add_row(cross_pareto, "cost_aware", "minimum_total_hvac", cross_pareto["pred_annual_total_hvac_kwh_pct_change"].idxmin())
        add_row(cross_pareto, "cost_aware", "minimum_peak_cooling", cross_pareto["pred_peak_cooling_kw_pct_change"].idxmin())
        balanced_cost_cols = OBJECTIVE_COLUMNS + ["N_tree"]
        add_row(cross_pareto, "cost_aware", "balanced_with_tree_count", normalized_distance_to_ideal(cross_pareto, balanced_cost_cols).idxmin())

    reps = pd.DataFrame(rows)
    if reps.empty:
        return reps
    return reps.drop_duplicates(subset=["layout_id", "representative_source", "representative_criterion"]).reset_index(drop=True)


def build_pareto_tables(pred_df: pd.DataFrame, all_position_ids: list[str]) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    fixed_rows = []
    for n_tree, group in pred_df.groupby("N_tree"):
        group = group.copy()
        values = group[OBJECTIVE_COLUMNS].to_numpy(dtype=float)
        group["is_fixed_n_pareto"] = pareto_mask(values)
        fixed_rows.append(group[group["is_fixed_n_pareto"]])
    fixed_pareto = pd.concat(fixed_rows, ignore_index=True) if fixed_rows else pd.DataFrame()

    cross_df = pred_df.copy()
    cross_values = cross_df[OBJECTIVE_COLUMNS + ["N_tree"]].to_numpy(dtype=float)
    cross_df["is_cross_n_cost_pareto"] = pareto_mask(cross_values)
    cross_pareto = cross_df[cross_df["is_cross_n_cost_pareto"]].copy()

    keep_cols = [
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
        "n_near",
        "n_far",
        "n_corner",
        "n_south_corner",
        "n_north_corner",
        "n_south_influence",
        "n_east_influence",
        "n_west_influence",
        "n_north_influence",
        "tree_centroid_x",
        "tree_centroid_y",
        "total_weight",
        "overlap_raytrace_total_weight",
        "pred_annual_cooling_kwh_pct_change",
        "pred_annual_heating_kwh_pct_change",
        "pred_annual_total_hvac_kwh_pct_change",
        "pred_peak_cooling_kw_pct_change",
        "selected_positions",
    ] + [f"z_{pid}" for pid in all_position_ids]
    fixed_pareto = fixed_pareto[[col for col in keep_cols if col in fixed_pareto.columns]].copy()
    cross_pareto = cross_pareto[[col for col in keep_cols if col in cross_pareto.columns]].copy()
    reps = select_representatives(fixed_pareto, cross_pareto)
    return fixed_pareto, cross_pareto, reps


def summary_table(pred_df: pd.DataFrame, stratum_summary: pd.DataFrame, fixed_pareto: pd.DataFrame, cross_pareto: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    rows.append({"summary_type": "pool_total", "category": "all", "value": len(pred_df)})
    for n_tree, count in sorted(Counter(pred_df["N_tree"]).items()):
        rows.append({"summary_type": "pool_by_N", "category": int(n_tree), "value": int(count)})
    rows.append({"summary_type": "fixed_n_pareto_total", "category": "all", "value": len(fixed_pareto)})
    for n_tree, count in sorted(Counter(fixed_pareto["N_tree"]).items()):
        rows.append({"summary_type": "fixed_n_pareto_by_N", "category": int(n_tree), "value": int(count)})
    rows.append({"summary_type": "cross_n_cost_pareto_total", "category": "all", "value": len(cross_pareto)})

    for col in OBJECTIVE_COLUMNS:
        rows.append({"summary_type": "prediction_min", "category": col, "value": float(pred_df[col].min())})
        rows.append({"summary_type": "prediction_median", "category": col, "value": float(pred_df[col].median())})
        rows.append({"summary_type": "prediction_max", "category": col, "value": float(pred_df[col].max())})

    incomplete = stratum_summary[stratum_summary["generated"] < stratum_summary["requested"]]
    rows.append({"summary_type": "incomplete_strata", "category": "count", "value": len(incomplete)})
    return pd.DataFrame(rows)


def plot_optimization_figure(pred_df: pd.DataFrame, fixed_pareto: pd.DataFrame, cross_pareto: pd.DataFrame, reps: pd.DataFrame) -> None:
    configure_style()
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    colors = {4: "#4E79A7", 8: "#59A14F", 12: "#E15759", 16: "#B07AA1"}
    fig, axes = plt.subplots(2, 2, figsize=(7.2, 6.1), constrained_layout=True)
    ax_a, ax_b, ax_c, ax_d = axes.ravel()

    for n_tree, group in pred_df.groupby("N_tree"):
        ax_a.scatter(
            group["pred_annual_total_hvac_kwh_pct_change"],
            group["pred_peak_cooling_kw_pct_change"],
            s=8,
            alpha=0.20,
            color=colors.get(int(n_tree), "#999999"),
            label=f"N={int(n_tree)}",
            linewidths=0,
        )
    if not cross_pareto.empty:
        ax_a.scatter(
            cross_pareto["pred_annual_total_hvac_kwh_pct_change"],
            cross_pareto["pred_peak_cooling_kw_pct_change"],
            s=20,
            facecolors="none",
            edgecolors="#111111",
            linewidths=0.7,
            label="Cost-aware Pareto",
        )
    ax_a.set_xlabel("Predicted total HVAC change (%)")
    ax_a.set_ylabel("Predicted peak cooling change (%)")
    ax_a.set_title("Candidate pool")
    ax_a.legend(frameon=False, ncol=2, loc="upper right", handletextpad=0.2, columnspacing=0.8)

    for n_tree, group in fixed_pareto.groupby("N_tree"):
        ax_b.scatter(
            group["pred_annual_total_hvac_kwh_pct_change"],
            group["pred_peak_cooling_kw_pct_change"],
            color=colors.get(int(n_tree), "#999999"),
            s=15,
            alpha=0.88,
            edgecolors="white",
            linewidths=0.25,
            label=f"N={int(n_tree)}",
        )
    ax_b.set_xlabel("Predicted total HVAC change (%)")
    ax_b.set_ylabel("Predicted peak cooling change (%)")
    ax_b.set_title("Fixed-N Pareto fronts")

    jitter = np.random.default_rng(5).normal(0, 0.06, len(pred_df))
    ax_c.scatter(
        pred_df["N_tree"] + jitter,
        pred_df["pred_annual_total_hvac_kwh_pct_change"],
        s=8,
        alpha=0.20,
        color="#777777",
        linewidths=0,
    )
    group_best = pred_df.groupby("N_tree")["pred_annual_total_hvac_kwh_pct_change"].min()
    ax_c.plot(group_best.index, group_best.values, color="#111111", marker="o", markersize=3.5, linewidth=1.0)
    ax_c.set_xticks(TREE_NUMBERS)
    ax_c.set_xlabel("Number of trees")
    ax_c.set_ylabel("Predicted total HVAC change (%)")
    ax_c.set_title("Cost-energy trade-off")

    if not reps.empty:
        display_rows = []
        for n_tree in TREE_NUMBERS:
            mask = (reps["representative_source"] == f"fixed_N_{n_tree}") & (
                reps["representative_criterion"] == "balanced_energy_peak_heating"
            )
            if mask.any():
                row = reps.loc[mask].iloc[0].copy()
                row["short_label"] = f"N={n_tree}\nbalanced"
                display_rows.append(row)
        cost_labels = {
            "minimum_tree_count_then_total": "cost\nlow N",
            "minimum_total_hvac": "cost\ntotal",
            "minimum_peak_cooling": "cost\npeak",
            "balanced_with_tree_count": "cost\nbalanced",
        }
        for criterion, label in cost_labels.items():
            mask = (reps["representative_source"] == "cost_aware") & (reps["representative_criterion"] == criterion)
            if mask.any():
                row = reps.loc[mask].iloc[0].copy()
                row["short_label"] = label
                display_rows.append(row)

        reps_plot = pd.DataFrame(display_rows)
        y = np.arange(len(reps_plot))
        ax_d.hlines(y, 0, reps_plot["pred_annual_total_hvac_kwh_pct_change"], color="#cfcfcf", linewidth=0.9)
        ax_d.scatter(reps_plot["pred_annual_total_hvac_kwh_pct_change"], y, s=20, color="#4E79A7", label="Total HVAC")
        ax_d.scatter(reps_plot["pred_peak_cooling_kw_pct_change"], y, s=20, color="#E15759", label="Peak cooling")
        ax_d.set_yticks(y)
        ax_d.set_yticklabels(reps_plot["short_label"])
        ax_d.invert_yaxis()
        ax_d.axvline(0, color="#999999", linewidth=0.6)
        ax_d.set_xlabel("Predicted change (%)")
        ax_d.set_title("Representative solutions")
        ax_d.legend(frameon=False, loc="lower right")
    else:
        ax_d.text(0.5, 0.5, "No representatives", ha="center", va="center", transform=ax_d.transAxes)
        ax_d.set_axis_off()

    for label, ax in zip(["a", "b", "c", "d"], [ax_a, ax_b, ax_c, ax_d]):
        ax.text(-0.14, 1.06, label, transform=ax.transAxes, fontsize=10, fontweight="bold", va="bottom", ha="left")

    for ext in ["png", "pdf", "svg", "tiff"]:
        fig.savefig(FIG_DIR / f"nature_optimization_candidate_pareto.{ext}", bbox_inches="tight")
    plt.close(fig)


def write_report(pred_df: pd.DataFrame, stratum_summary: pd.DataFrame, fixed_pareto: pd.DataFrame, cross_pareto: pd.DataFrame, reps: pd.DataFrame) -> None:
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    best_total = pred_df.loc[pred_df["pred_annual_total_hvac_kwh_pct_change"].idxmin()]
    best_peak = pred_df.loc[pred_df["pred_peak_cooling_kw_pct_change"].idxmin()]
    incomplete = stratum_summary[stratum_summary["generated"] < stratum_summary["requested"]]

    lines = [
        "# Surrogate-screened optimization candidate pool",
        "",
        f"- Feature representation: M9 ({MODEL_CODE['M9']}).",
        f"- Candidate-pool strata: {len(TREE_NUMBERS)} tree-count levels x {len(ORIENTATION_PATTERNS)} orientation patterns x {len(DISTANCE_PATTERNS)} distance patterns x {POOL_REPEATS_PER_STRATUM} requested repeats.",
        f"- Generated candidate layouts: {len(pred_df)}.",
        f"- Incomplete strata due to exhausted unique legal layouts: {len(incomplete)}.",
        f"- Fixed-N Pareto layouts: {len(fixed_pareto)}.",
        f"- Cost-aware cross-N Pareto layouts: {len(cross_pareto)}.",
        "",
        "## Best predicted candidates",
        "",
        f"- Minimum total HVAC: {best_total['layout_id']} ({best_total['layout_name']}), N={int(best_total['N_tree'])}, total HVAC {best_total['pred_annual_total_hvac_kwh_pct_change']:.3f}%, peak cooling {best_total['pred_peak_cooling_kw_pct_change']:.3f}%, heating {best_total['pred_annual_heating_kwh_pct_change']:.3f}%.",
        f"- Minimum peak cooling: {best_peak['layout_id']} ({best_peak['layout_name']}), N={int(best_peak['N_tree'])}, total HVAC {best_peak['pred_annual_total_hvac_kwh_pct_change']:.3f}%, peak cooling {best_peak['pred_peak_cooling_kw_pct_change']:.3f}%, heating {best_peak['pred_annual_heating_kwh_pct_change']:.3f}%.",
        "",
        "## Representative layouts selected for EnergyPlus verification",
        "",
    ]
    if reps.empty:
        lines.append("No representative layouts were selected.")
    else:
        for _, row in reps.iterrows():
            lines.append(
                f"- {row['representative_source']} / {row['representative_criterion']}: "
                f"{row['layout_id']} ({row['layout_name']}), N={int(row['N_tree'])}, "
                f"total {row['pred_annual_total_hvac_kwh_pct_change']:.3f}%, "
                f"peak {row['pred_peak_cooling_kw_pct_change']:.3f}%, "
                f"heating {row['pred_annual_heating_kwh_pct_change']:.3f}%, "
                f"positions {row['selected_positions']}."
            )
    (REPORT_DIR / "optimization_candidate_pool_summary.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    TABLE_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    candidates = layout_mod.load_candidates()
    all_position_ids = [candidate.position_id for candidate in candidates]

    print("Generating optimization candidate pool...", flush=True)
    pool, stratum_summary = generate_candidate_pool()
    print(f"Generated {len(pool)} candidate layouts.", flush=True)

    print("Building tree-overlap ray-traced dynamic-hypergraph summaries for candidate pool...", flush=True)
    raytrace_summary, _ = overlap_mod.build_overlap_features(pool)

    train_df = training_data_with_overlap_raytrace()
    print("Preparing M9 features and predicting EnergyPlus responses...", flush=True)
    pred_input, numeric_features, categorical_features = prepare_prediction_frame(pool, raytrace_summary, train_df)
    pred_df = train_final_models_and_predict(pred_input, numeric_features, categorical_features)
    pred_df = add_selected_positions(pred_df, all_position_ids)

    print("Selecting fixed-N and cost-aware Pareto candidates...", flush=True)
    fixed_pareto, cross_pareto, reps = build_pareto_tables(pred_df, all_position_ids)
    summary = summary_table(pred_df, stratum_summary, fixed_pareto, cross_pareto)

    pred_df.to_csv(TABLE_DIR / "optimization_candidate_pool_predictions.csv", index=False, encoding="utf-8-sig")
    stratum_summary.to_csv(TABLE_DIR / "optimization_candidate_pool_strata.csv", index=False, encoding="utf-8-sig")
    summary.to_csv(TABLE_DIR / "optimization_candidate_pool_summary.csv", index=False, encoding="utf-8-sig")
    fixed_pareto.to_csv(TABLE_DIR / "optimization_fixed_n_pareto.csv", index=False, encoding="utf-8-sig")
    cross_pareto.to_csv(TABLE_DIR / "optimization_cross_n_cost_pareto.csv", index=False, encoding="utf-8-sig")
    reps.to_csv(TABLE_DIR / "optimization_representative_layouts.csv", index=False, encoding="utf-8-sig")

    print("Drawing optimization figure and writing report...", flush=True)
    plot_optimization_figure(pred_df, fixed_pareto, cross_pareto, reps)
    write_report(pred_df, stratum_summary, fixed_pareto, cross_pareto, reps)

    print(f"Generated optimization candidates: {len(pred_df)}")
    print(f"Fixed-N Pareto layouts: {len(fixed_pareto)}")
    print(f"Cost-aware cross-N Pareto layouts: {len(cross_pareto)}")
    print(f"Representative layouts: {len(reps)}")
    print(f"Wrote predictions to: {TABLE_DIR / 'optimization_candidate_pool_predictions.csv'}")
    print(f"Wrote figure to: {FIG_DIR / 'nature_optimization_candidate_pareto.png'}")


if __name__ == "__main__":
    main()
