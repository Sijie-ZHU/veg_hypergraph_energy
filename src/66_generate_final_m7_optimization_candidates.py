"""Generate optimization candidates with the final manuscript M7 model.

M7 is the annual-smoothed ray-traced dynamic hypergraph model used in the
paper. Candidate layouts are not simulated in EnergyPlus here. Instead, each
candidate is converted to the same M7 features used during training:

1. geometry-enhanced layout descriptors;
2. annual-smoothed ray-traced dynamic hypergraph features;
3. the heating-sensitive south-window winter solar group
   ``heating_solar_south_top30``.

Outputs overwrite the paper-facing optimization candidate files:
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
CANDIDATES_CSV = DATA_DIR / "processed" / "candidate_positions.csv"

POOL_REPEATS_PER_STRATUM = 60
RANDOM_SEED = 20260529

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


def load_module(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot import module from {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


layout_mod = load_module(SRC_DIR / "02_generate_layout_samples.py", "layout_sampling_for_final_m7_optimization")
m7_mod = load_module(SRC_DIR / "58_train_current_m7_annual_smoothed_raytrace.py", "final_m7_training_helpers")
annual_mod = load_module(SRC_DIR / "52_build_annual_smoothed_raytrace_features.py", "annual_smooth_for_final_m7_optimization")
heating_mod = load_module(SRC_DIR / "61_build_heating_solar_selected_count_raytrace_features.py", "heating_solar_for_final_m7_optimization")


def configure_style() -> None:
    plt.rcParams.update(
        {
            "figure.dpi": 300,
            "savefig.dpi": 300,
            "font.family": "Arial",
            "axes.titlesize": 10.5,
            "axes.labelsize": 9.7,
            "xtick.labelsize": 8.7,
            "ytick.labelsize": 8.7,
            "legend.fontsize": 8.2,
            "axes.linewidth": 0.8,
            "xtick.major.width": 0.8,
            "ytick.major.width": 0.8,
            "xtick.major.size": 3.2,
            "ytick.major.size": 3.2,
            "axes.grid": True,
            "grid.color": "#e8e8e8",
            "grid.linewidth": 0.55,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def safe_id(text: str) -> str:
    return "_".join("".join(char if char.isalnum() else "_" for char in text).strip("_").split("_"))


def existing_layout_keys(layouts: pd.DataFrame, all_position_ids: list[str]) -> set[tuple[int, ...]]:
    keys = set()
    for _, row in layouts.iterrows():
        keys.add(tuple(int(row[f"z_{pid}"]) for pid in all_position_ids))
    return keys


def selected_position_string(row: pd.Series, all_position_ids: list[str]) -> str:
    selected = [pid for pid in all_position_ids if int(row.get(f"z_{pid}", 0)) == 1]
    return ";".join(selected)


def generate_candidate_pool() -> tuple[pd.DataFrame, pd.DataFrame, list[str]]:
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

    return pd.DataFrame(records), pd.DataFrame(stratum_rows), all_position_ids


def annual_features_for_layouts(layouts: pd.DataFrame, all_position_ids: list[str]) -> pd.DataFrame:
    candidates = annual_mod.ray.trees.load_candidates(CANDIDATES_CSV)
    z_matrix = layouts[[f"z_{pid}" for pid in all_position_ids]].to_numpy(dtype=np.float32)
    entries = annual_mod.make_time_entries()
    cache = annual_mod.precompute_time_geometry(entries, candidates)

    cols = annual_mod.feature_columns()
    values = {col: np.zeros(len(layouts), dtype=np.float64) for col in cols}
    for entry in entries:
        geom = cache[entry.representative_time]
        hit_trees = geom["hit_trees"].astype(np.float32)
        total_hit_trees = hit_trees @ z_matrix.T
        blocked = 1.0 - np.power(entry.tree_transmittance, total_hit_trees, dtype=np.float64)
        beam_shgc = geom["beam_shgc"]
        weight = float(entry.actual_hour_count)
        blocked_weight = blocked * beam_shgc[:, None] * weight
        available_weight = beam_shgc[:, None] * weight
        group = entry.time_group

        values[f"annual_smooth_overlap_raytrace_abs_total_{group}"] += blocked_weight.sum(axis=0)
        values[f"annual_smooth_overlap_raytrace_available_total_{group}"] += available_weight.sum(axis=0)

        facades = geom["facades"]
        zone_groups = geom["zone_groups"]
        for facade in annual_mod.FACADES:
            mask = facades == facade
            if mask.any():
                f = facade.lower()
                values[f"annual_smooth_overlap_raytrace_abs_{f}_{group}"] += blocked_weight[mask, :].sum(axis=0)
                values[f"annual_smooth_overlap_raytrace_available_{f}_{group}"] += available_weight[mask, :].sum(axis=0)
        for zone_group in annual_mod.ZONE_GROUPS:
            mask = zone_groups == zone_group
            if mask.any():
                values[f"annual_smooth_overlap_raytrace_zone_abs_{zone_group}_{group}"] += blocked_weight[mask, :].sum(axis=0)
                values[f"annual_smooth_overlap_raytrace_zone_available_{zone_group}_{group}"] += available_weight[mask, :].sum(axis=0)

    for group in annual_mod.TIME_GROUPS:
        total_abs = values[f"annual_smooth_overlap_raytrace_abs_total_{group}"]
        total_available = values[f"annual_smooth_overlap_raytrace_available_total_{group}"]
        values[f"annual_smooth_overlap_raytrace_ratio_total_{group}"] = np.divide(
            total_abs, total_available, out=np.zeros_like(total_abs), where=total_available > 0
        )
        for facade in annual_mod.FACADES:
            f = facade.lower()
            abs_col = f"annual_smooth_overlap_raytrace_abs_{f}_{group}"
            avail_col = f"annual_smooth_overlap_raytrace_available_{f}_{group}"
            ratio_col = f"annual_smooth_overlap_raytrace_ratio_{f}_{group}"
            values[ratio_col] = np.divide(values[abs_col], values[avail_col], out=np.zeros_like(values[abs_col]), where=values[avail_col] > 0)
        for zone_group in annual_mod.ZONE_GROUPS:
            abs_col = f"annual_smooth_overlap_raytrace_zone_abs_{zone_group}_{group}"
            avail_col = f"annual_smooth_overlap_raytrace_zone_available_{zone_group}_{group}"
            ratio_col = f"annual_smooth_overlap_raytrace_zone_ratio_{zone_group}_{group}"
            values[ratio_col] = np.divide(values[abs_col], values[avail_col], out=np.zeros_like(values[abs_col]), where=values[avail_col] > 0)

    return pd.concat([layouts[["layout_id"]].reset_index(drop=True), pd.DataFrame(values)], axis=1)


def heating_south_top30_features_for_layouts(layouts: pd.DataFrame, all_position_ids: list[str]) -> pd.DataFrame:
    src = heating_mod.src
    candidates = src.ray.trees.load_candidates(CANDIDATES_CSV)
    z_matrix = layouts[[f"z_{pid}" for pid in all_position_ids]].to_numpy(dtype=np.float32)
    entries, _ = src.make_time_entries()
    entries = [entry for entry in entries if entry.time_group == "heating_solar_south_top30"]
    cache = src.precompute_time_geometry(entries, candidates)

    cols = [
        col
        for col in heating_mod.feature_columns()
        if col.endswith("_heating_solar_south_top30")
    ]
    values = {col: np.zeros(len(layouts), dtype=np.float64) for col in cols}

    for entry in entries:
        geom = cache[entry.representative_time]
        total_hit_trees = geom["hit_trees"].astype(np.float32) @ z_matrix.T
        blocked = 1.0 - np.power(entry.tree_transmittance, total_hit_trees, dtype=np.float64)
        beam_shgc = geom["beam_shgc"]
        weight = float(entry.hour_count)
        blocked_weight = blocked * beam_shgc[:, None] * weight
        available_weight = beam_shgc[:, None] * weight
        group = entry.time_group

        values[f"heating_solar_count_raytrace_abs_total_{group}"] += blocked_weight.sum(axis=0)
        values[f"heating_solar_count_raytrace_available_total_{group}"] += available_weight.sum(axis=0)
        facades = geom["facades"]
        zone_groups = geom["zone_groups"]
        for facade in src.FACADES:
            if facade != "South":
                continue
            mask = facades == facade
            if mask.any():
                f = facade.lower()
                values[f"heating_solar_count_raytrace_abs_{f}_{group}"] += blocked_weight[mask, :].sum(axis=0)
                values[f"heating_solar_count_raytrace_available_{f}_{group}"] += available_weight[mask, :].sum(axis=0)
        for zone_group in src.ZONE_GROUPS:
            if zone_group != "south":
                continue
            mask = zone_groups == zone_group
            if mask.any():
                values[f"heating_solar_count_raytrace_zone_abs_{zone_group}_{group}"] += blocked_weight[mask, :].sum(axis=0)
                values[f"heating_solar_count_raytrace_zone_available_{zone_group}_{group}"] += available_weight[mask, :].sum(axis=0)

    group = "heating_solar_south_top30"
    total_abs = values[f"heating_solar_count_raytrace_abs_total_{group}"]
    total_available = values[f"heating_solar_count_raytrace_available_total_{group}"]
    values[f"heating_solar_count_raytrace_ratio_total_{group}"] = np.divide(
        total_abs, total_available, out=np.zeros_like(total_abs), where=total_available > 0
    )
    for facade in src.FACADES:
        f = facade.lower()
        abs_col = f"heating_solar_count_raytrace_abs_{f}_{group}"
        avail_col = f"heating_solar_count_raytrace_available_{f}_{group}"
        ratio_col = f"heating_solar_count_raytrace_ratio_{f}_{group}"
        if abs_col in values:
            values[ratio_col] = np.divide(values[abs_col], values[avail_col], out=np.zeros_like(values[abs_col]), where=values[avail_col] > 0)
    for zone_group in src.ZONE_GROUPS:
        abs_col = f"heating_solar_count_raytrace_zone_abs_{zone_group}_{group}"
        avail_col = f"heating_solar_count_raytrace_zone_available_{zone_group}_{group}"
        ratio_col = f"heating_solar_count_raytrace_zone_ratio_{zone_group}_{group}"
        if abs_col in values:
            values[ratio_col] = np.divide(values[abs_col], values[avail_col], out=np.zeros_like(values[abs_col]), where=values[avail_col] > 0)

    return pd.concat([layouts[["layout_id"]].reset_index(drop=True), pd.DataFrame(values)], axis=1)


def prepare_prediction_frame(pool: pd.DataFrame, all_position_ids: list[str]) -> tuple[pd.DataFrame, pd.DataFrame, list[str], list[str]]:
    print("Computing annual-smoothed ray-traced features for candidate pool...", flush=True)
    annual = annual_features_for_layouts(pool, all_position_ids)
    print("Computing heating_solar_south_top30 features for candidate pool...", flush=True)
    heating = heating_south_top30_features_for_layouts(pool, all_position_ids)

    df = pool.merge(annual, on="layout_id", how="left").merge(heating, on="layout_id", how="left")
    train_df = m7_mod.read_data()
    numeric_features, categorical_features = m7_mod.m7_feature_columns(train_df)

    for col in numeric_features:
        if col not in df.columns:
            df[col] = 0.0
        if col not in train_df.columns:
            train_df[col] = 0.0
        df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0.0)
        train_df[col] = pd.to_numeric(train_df[col], errors="coerce").fillna(0.0)
    for col in categorical_features:
        if col not in df.columns:
            df[col] = "none"
        if col not in train_df.columns:
            train_df[col] = "none"
        df[col] = df[col].fillna("none").astype(str)
        train_df[col] = train_df[col].fillna("none").astype(str)

    return df, train_df, numeric_features, categorical_features


def train_final_models_and_predict(
    df: pd.DataFrame,
    train_df: pd.DataFrame,
    numeric_features: list[str],
    categorical_features: list[str],
) -> pd.DataFrame:
    features = numeric_features + categorical_features
    pred_df = df.copy()
    for target in TARGETS:
        model = m7_mod.sur.make_model(numeric_features, categorical_features)
        model.fit(train_df[features], train_df[target])
        pred_df[f"pred_{target}"] = model.predict(pred_df[features])
    return pred_df


def pareto_mask(values: np.ndarray) -> np.ndarray:
    if len(values) == 0:
        return np.array([], dtype=bool)
    mask = np.ones(values.shape[0], dtype=bool)
    for i in range(values.shape[0]):
        if not mask[i]:
            continue
        dominated_by_any = np.all(values <= values[i], axis=1) & np.any(values < values[i], axis=1)
        dominated_by_any[i] = False
        mask[i] = not dominated_by_any.any()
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
        add_row(group, label, "balanced_energy_peak_heating", normalized_distance_to_ideal(group, OBJECTIVE_COLUMNS).idxmin())

    if not cross_pareto.empty:
        add_row(cross_pareto, "cost_aware", "minimum_tree_count_then_total", cross_pareto.sort_values(["N_tree", "pred_annual_total_hvac_kwh_pct_change"]).index[0])
        add_row(cross_pareto, "cost_aware", "minimum_total_hvac", cross_pareto["pred_annual_total_hvac_kwh_pct_change"].idxmin())
        add_row(cross_pareto, "cost_aware", "minimum_peak_cooling", cross_pareto["pred_peak_cooling_kw_pct_change"].idxmin())
        add_row(cross_pareto, "cost_aware", "balanced_with_tree_count", normalized_distance_to_ideal(cross_pareto, OBJECTIVE_COLUMNS + ["N_tree"]).idxmin())

    reps = pd.DataFrame(rows)
    if reps.empty:
        return reps
    return reps.drop_duplicates(subset=["layout_id", "representative_source", "representative_criterion"]).reset_index(drop=True)


def build_pareto_tables(pred_df: pd.DataFrame, all_position_ids: list[str]) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    fixed_rows = []
    for _, group in pred_df.groupby("N_tree"):
        group = group.copy()
        group["is_fixed_n_pareto"] = pareto_mask(group[OBJECTIVE_COLUMNS].to_numpy(dtype=float))
        fixed_rows.append(group[group["is_fixed_n_pareto"]])
    fixed_pareto = pd.concat(fixed_rows, ignore_index=True) if fixed_rows else pd.DataFrame()

    cross_df = pred_df.copy()
    cross_df["is_cross_n_cost_pareto"] = pareto_mask(cross_df[OBJECTIVE_COLUMNS + ["N_tree"]].to_numpy(dtype=float))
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

    colors = {4: "#6A8BB8", 8: "#70A88F", 12: "#D9A84E", 16: "#B9828A"}
    fig, axes = plt.subplots(2, 2, figsize=(7.4, 6.0), constrained_layout=True)
    ax_a, ax_b, ax_c, ax_d = axes.ravel()

    for n_tree, group in pred_df.groupby("N_tree"):
        ax_a.scatter(
            group["pred_annual_total_hvac_kwh_pct_change"],
            group["pred_peak_cooling_kw_pct_change"],
            s=9,
            alpha=0.18,
            color=colors.get(int(n_tree), "#999999"),
            label=f"{int(n_tree)} trees",
            linewidths=0,
        )
    if not cross_pareto.empty:
        ax_a.scatter(
            cross_pareto["pred_annual_total_hvac_kwh_pct_change"],
            cross_pareto["pred_peak_cooling_kw_pct_change"],
            s=22,
            facecolors="none",
            edgecolors="#222222",
            linewidths=0.65,
            label="Cost-aware Pareto",
        )
    ax_a.set_xlabel("Predicted total-HVAC change (%)")
    ax_a.set_ylabel("Predicted peak-cooling change (%)")
    ax_a.set_title("Candidate pool")
    ax_a.legend(frameon=False, ncol=2, loc="upper right", handletextpad=0.25, columnspacing=0.85)

    for n_tree, group in fixed_pareto.groupby("N_tree"):
        ax_b.scatter(
            group["pred_annual_total_hvac_kwh_pct_change"],
            group["pred_peak_cooling_kw_pct_change"],
            color=colors.get(int(n_tree), "#999999"),
            s=18,
            alpha=0.9,
            edgecolors="white",
            linewidths=0.25,
            label=f"{int(n_tree)} trees",
        )
    ax_b.set_xlabel("Predicted total-HVAC change (%)")
    ax_b.set_ylabel("Predicted peak-cooling change (%)")
    ax_b.set_title("Fixed-tree-number Pareto fronts")

    rng = np.random.default_rng(5)
    jitter = rng.normal(0, 0.055, len(pred_df))
    ax_c.scatter(
        pred_df["N_tree"] + jitter,
        pred_df["pred_annual_total_hvac_kwh_pct_change"],
        s=8,
        alpha=0.18,
        color="#777777",
        linewidths=0,
    )
    group_best = pred_df.groupby("N_tree")["pred_annual_total_hvac_kwh_pct_change"].min()
    group_q25 = pred_df.groupby("N_tree")["pred_annual_total_hvac_kwh_pct_change"].quantile(0.25)
    ax_c.plot(group_best.index, group_best.values, color="#222222", marker="o", markersize=4.0, linewidth=1.0, label="Best")
    ax_c.plot(group_q25.index, group_q25.values, color="#9a9a9a", marker="s", markersize=3.3, linewidth=0.9, label="25th pct.")
    ax_c.set_xticks(TREE_NUMBERS)
    ax_c.set_xlabel("Tree number")
    ax_c.set_ylabel("Predicted total-HVAC change (%)")
    ax_c.set_title("Tree-number cost effect")
    ax_c.legend(frameon=False, loc="upper right")

    if not reps.empty:
        display_rows = []
        role_order = [
            ("cost_aware", "minimum_tree_count_then_total", "low-tree\nefficient"),
            ("cost_aware", "balanced_with_tree_count", "cost\nbalanced"),
            ("cost_aware", "minimum_total_hvac", "total\noptimal"),
            ("cost_aware", "minimum_peak_cooling", "peak\noptimal"),
        ]
        for source, criterion, label in role_order:
            mask = (reps["representative_source"] == source) & (reps["representative_criterion"] == criterion)
            if mask.any():
                row = reps.loc[mask].iloc[0].copy()
                row["short_label"] = label
                display_rows.append(row)
        reps_plot = pd.DataFrame(display_rows)
        y = np.arange(len(reps_plot))
        ax_d.axvline(0, color="#999999", linewidth=0.7)
        ax_d.hlines(y, 0, reps_plot["pred_annual_total_hvac_kwh_pct_change"], color="#d5d5d5", linewidth=1.0)
        ax_d.scatter(reps_plot["pred_annual_total_hvac_kwh_pct_change"], y, s=24, color="#6A8BB8", label="Total HVAC")
        ax_d.scatter(reps_plot["pred_peak_cooling_kw_pct_change"], y, s=24, color="#B9828A", label="Peak cooling")
        ax_d.scatter(reps_plot["pred_annual_heating_kwh_pct_change"], y, s=24, color="#70A88F", label="Heating")
        ax_d.set_yticks(y)
        ax_d.set_yticklabels(reps_plot["short_label"])
        ax_d.invert_yaxis()
        ax_d.set_xlabel("Predicted change (%)")
        ax_d.set_title("Representative trade-off solutions")
        ax_d.legend(frameon=False, loc="lower right")
    else:
        ax_d.text(0.5, 0.5, "No representatives", ha="center", va="center", transform=ax_d.transAxes)
        ax_d.set_axis_off()

    for label, ax in zip(["a", "b", "c", "d"], [ax_a, ax_b, ax_c, ax_d]):
        ax.text(-0.13, 1.06, label, transform=ax.transAxes, fontsize=13, fontweight="bold", va="bottom", ha="left")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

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
        "- Feature representation: M7 annual-smoothed ray-traced dynamic hypergraph.",
        "- Added M7 winter group: heating_solar_south_top30.",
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
    (REPORT_DIR / "optimization_candidate_pool_summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    TABLE_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    print("Generating optimization candidate pool...", flush=True)
    pool, stratum_summary, all_position_ids = generate_candidate_pool()
    print(f"Generated {len(pool)} candidate layouts.", flush=True)

    pred_input, train_df, numeric_features, categorical_features = prepare_prediction_frame(pool, all_position_ids)
    print("Training final M7 on all simulated layouts and predicting candidate pool...", flush=True)
    pred_df = train_final_models_and_predict(pred_input, train_df, numeric_features, categorical_features)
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
