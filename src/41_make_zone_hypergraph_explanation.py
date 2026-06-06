"""Build zone-level ray-traced dynamic-hypergraph explanations.

The outputs connect the proposed M7 ray-traced dynamic-hypergraph weights to
EnergyPlus zone-level cooling and heating responses. Multi-tree overlap is
handled at the layout-window-sample level; tree-level key pathways use an
equal-share attribution of the overlap-corrected blocked beam weight among
selected trees intersected by the same ray.

Outputs:
- outputs/tables/zone_hypergraph_layout_zone_time_summary.csv
- outputs/tables/zone_hypergraph_correlation.csv
- outputs/tables/zone_hypergraph_key_layout_zone_summary.csv
- outputs/tables/zone_hypergraph_top_edges.csv
- outputs/tables/zone_hypergraph_edge_concentration.csv
- outputs/figures/nature_zone_hypergraph_explanation.png/pdf/svg/tiff
- outputs/reports/zone_hypergraph_explanation_summary.md
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
TABLE_DIR = PROJECT_ROOT / "outputs" / "tables"
FIG_DIR = PROJECT_ROOT / "outputs" / "figures"
REPORT_DIR = PROJECT_ROOT / "outputs" / "reports"

LAYOUTS_CSV = DATA_DIR / "processed" / "layout_samples.csv"
CANDIDATES_CSV = DATA_DIR / "processed" / "candidate_positions.csv"
OVERLAP_ZONE_TIME_CSV = DATA_DIR / "raytrace_hypergraph" / "layout_overlap_tree_raytrace_zone_time_summary.csv"
ZONE_RESULTS_ALL_CSV = TABLE_DIR / "eplus_zone_results_all_samples.csv"
ZONE_RESULTS_OPT_CSV = TABLE_DIR / "eplus_zone_results_optimization_representatives.csv"
KEY_LAYOUTS_CSV = TABLE_DIR / "optimization_key_verified_layouts.csv"
OVERLAP_SCRIPT = PROJECT_ROOT / "src" / "42_build_overlap_raytrace_features.py"

ZONE_ORDER = [
    "PERIMETER_BOT_ZN_4",
    "PERIMETER_MID_ZN_4",
    "PERIMETER_TOP_ZN_4",
    "PERIMETER_BOT_ZN_2",
    "PERIMETER_MID_ZN_2",
    "PERIMETER_TOP_ZN_2",
    "PERIMETER_BOT_ZN_1",
    "PERIMETER_MID_ZN_1",
    "PERIMETER_TOP_ZN_1",
    "PERIMETER_BOT_ZN_3",
    "PERIMETER_MID_ZN_3",
    "PERIMETER_TOP_ZN_3",
]

ZONE_LABELS = {
    "PERIMETER_BOT_ZN_4": "BOT W",
    "PERIMETER_MID_ZN_4": "MID W",
    "PERIMETER_TOP_ZN_4": "TOP W",
    "PERIMETER_BOT_ZN_2": "BOT E",
    "PERIMETER_MID_ZN_2": "MID E",
    "PERIMETER_TOP_ZN_2": "TOP E",
    "PERIMETER_BOT_ZN_1": "BOT S",
    "PERIMETER_MID_ZN_1": "MID S",
    "PERIMETER_TOP_ZN_1": "TOP S",
    "PERIMETER_BOT_ZN_3": "BOT N",
    "PERIMETER_MID_ZN_3": "MID N",
    "PERIMETER_TOP_ZN_3": "TOP N",
}

TIME_LABELS = {
    "cooling_daytime": "Cooling daytime",
    "summer_afternoon": "Summer afternoon",
    "peak_cooling_hours": "Peak cooling",
    "heating_daytime": "Heating daytime",
    "winter_sunny_hours": "Winter sunny",
    "occupied_hours": "Occupied",
}

COOLING_TIME_GROUPS = ["cooling_daytime", "summer_afternoon", "peak_cooling_hours"]
HEATING_TIME_GROUPS = ["heating_daytime", "winter_sunny_hours"]


def configure_style() -> None:
    mpl.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "DejaVu Sans", "Liberation Sans", "sans-serif"],
            "svg.fonttype": "none",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "figure.dpi": 300,
            "savefig.dpi": 600,
            "font.size": 8.8,
            "axes.titlesize": 10.4,
            "axes.labelsize": 9.2,
            "xtick.labelsize": 8.0,
            "ytick.labelsize": 8.0,
            "legend.fontsize": 7.8,
            "axes.spines.right": False,
            "axes.spines.top": False,
            "axes.linewidth": 0.75,
            "xtick.major.width": 0.65,
            "ytick.major.width": 0.65,
            "axes.grid": True,
            "grid.color": "#e8e8e8",
            "grid.linewidth": 0.45,
        }
    )


def zone_norm(zone: str) -> str:
    return str(zone).upper()


def selected_positions_from_row(row: pd.Series, position_ids: list[str]) -> list[str]:
    if "selected_positions" in row and isinstance(row.get("selected_positions"), str) and row.get("selected_positions"):
        return [pid for pid in str(row["selected_positions"]).split(";") if pid]
    return [pid for pid in position_ids if int(row.get(f"z_{pid}", 0)) == 1]


def load_module(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot import module from {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def prepare_overlap_zone_time() -> pd.DataFrame:
    zone_time = pd.read_csv(OVERLAP_ZONE_TIME_CSV)
    zone_time["zone_norm"] = zone_time["zone"].map(zone_norm)
    zone_time["raytrace_weight"] = pd.to_numeric(zone_time["overlap_raytrace_weight"], errors="coerce").fillna(0.0)
    return zone_time


def aggregate_for_layouts(layouts: pd.DataFrame, edges: pd.DataFrame, position_ids: list[str]) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows_zone_time: list[dict[str, object]] = []
    rows_tree_zone_time: list[dict[str, object]] = []
    edge_by_position = {pid: group.copy() for pid, group in edges.groupby("position_id")}

    for _, layout in layouts.iterrows():
        selected = selected_positions_from_row(layout, position_ids)
        if not selected:
            continue
        chunks = [edge_by_position[pid] for pid in selected if pid in edge_by_position]
        if not chunks:
            continue
        data = pd.concat(chunks, ignore_index=True)
        data["layout_id"] = layout["layout_id"]
        data["layout_name"] = layout.get("layout_name", layout["layout_id"])
        data["sample_type"] = layout.get("sample_type", "optimization_representative")
        data["N_tree"] = int(layout["N_tree"])

        zone_time = (
            data.groupby(["layout_id", "layout_name", "sample_type", "N_tree", "zone_norm", "facade", "time_group"], as_index=False)
            .agg(raytrace_weight=("raytrace_weight", "sum"), beam_blocked=("beam_blocked", "sum"), hit_sample_count=("hit_sample_count", "sum"))
        )
        rows_zone_time.extend(zone_time.to_dict("records"))

        tree_zone_time = (
            data.groupby(["layout_id", "layout_name", "sample_type", "N_tree", "position_id", "zone_norm", "facade", "time_group"], as_index=False)
            .agg(raytrace_weight=("raytrace_weight", "sum"), beam_blocked=("beam_blocked", "sum"), hit_sample_count=("hit_sample_count", "sum"))
        )
        rows_tree_zone_time.extend(tree_zone_time.to_dict("records"))

    return pd.DataFrame(rows_zone_time), pd.DataFrame(rows_tree_zone_time)


def zone_response_all_samples() -> pd.DataFrame:
    zones = pd.read_csv(ZONE_RESULTS_ALL_CSV)
    zones["zone_norm"] = zones["zone"].map(zone_norm)
    baseline = zones[zones["layout_id"] == "L0000"].set_index("zone_norm")
    out = zones[zones["layout_id"] != "L0000"].copy()
    for metric in ["zone_cooling_kwh", "zone_heating_kwh", "zone_total_hvac_kwh"]:
        base = out["zone_norm"].map(baseline[metric])
        out[f"{metric}_pct_change"] = (out[metric] - base) / base * 100.0
    out["zone_cooling_reduction_pct"] = -out["zone_cooling_kwh_pct_change"]
    out["zone_heating_increase_pct"] = out["zone_heating_kwh_pct_change"]
    return out


def summarize_layout_zone(zone_time: pd.DataFrame) -> pd.DataFrame:
    if zone_time.empty:
        return pd.DataFrame()
    data = zone_time.copy()
    data["cooling_component"] = np.where(data["time_group"].isin(COOLING_TIME_GROUPS), data["raytrace_weight"], 0.0)
    data["heating_component"] = np.where(data["time_group"].isin(HEATING_TIME_GROUPS), data["raytrace_weight"], 0.0)
    summary = (
        data.groupby(["layout_id", "layout_name", "sample_type", "N_tree", "zone_norm"], as_index=False)
        .agg(
            raytrace_total_weight=("raytrace_weight", "sum"),
            raytrace_cooling_weight=("cooling_component", "sum"),
            raytrace_heating_weight=("heating_component", "sum"),
        )
    )
    return summary


def pearson(x: pd.Series, y: pd.Series) -> float:
    x = pd.to_numeric(x, errors="coerce")
    y = pd.to_numeric(y, errors="coerce")
    valid = x.notna() & y.notna()
    if valid.sum() < 3 or x[valid].std() == 0 or y[valid].std() == 0:
        return np.nan
    return float(np.corrcoef(x[valid], y[valid])[0, 1])


def correlation_table(layout_zone_summary: pd.DataFrame, response: pd.DataFrame) -> pd.DataFrame:
    joined = response.merge(
        layout_zone_summary,
        on=["layout_id", "layout_name", "sample_type", "N_tree", "zone_norm"],
        how="left",
    )
    for col in ["raytrace_total_weight", "raytrace_cooling_weight", "raytrace_heating_weight"]:
        joined[col] = pd.to_numeric(joined[col], errors="coerce").fillna(0.0)
    joined = joined[joined["zone_norm"].isin(ZONE_ORDER)].copy()

    rows: list[dict[str, object]] = []
    for zone, group in joined.groupby("zone_norm"):
        rows.append(
            {
                "zone": zone,
                "zone_label": ZONE_LABELS.get(zone, zone),
                "n_layout_zone_samples": len(group),
                "corr_cooling_weight_vs_cooling_reduction": pearson(group["raytrace_cooling_weight"], group["zone_cooling_reduction_pct"]),
                "corr_heating_weight_vs_heating_increase": pearson(group["raytrace_heating_weight"], group["zone_heating_increase_pct"]),
                "mean_cooling_reduction_pct": group["zone_cooling_reduction_pct"].mean(),
                "mean_heating_increase_pct": group["zone_heating_increase_pct"].mean(),
                "mean_raytrace_cooling_weight": group["raytrace_cooling_weight"].mean(),
            }
        )
    rows.append(
        {
            "zone": "ALL_PERIMETER",
            "zone_label": "All perimeter",
            "n_layout_zone_samples": len(joined),
            "corr_cooling_weight_vs_cooling_reduction": pearson(joined["raytrace_cooling_weight"], joined["zone_cooling_reduction_pct"]),
            "corr_heating_weight_vs_heating_increase": pearson(joined["raytrace_heating_weight"], joined["zone_heating_increase_pct"]),
            "mean_cooling_reduction_pct": joined["zone_cooling_reduction_pct"].mean(),
            "mean_heating_increase_pct": joined["zone_heating_increase_pct"].mean(),
            "mean_raytrace_cooling_weight": joined["raytrace_cooling_weight"].mean(),
        }
    )
    return pd.DataFrame(rows), joined


def attributed_key_tree_zone_time(key: pd.DataFrame, position_ids: list[str]) -> pd.DataFrame:
    """Attribute M7 overlap-corrected layout weights back to selected trees.

    M7 combines all selected trees along a ray before calculating blocked beam
    weight. For interpretability, a ray's overlap-corrected weight is split
    equally among the selected trees intersected by that ray. This keeps the
    layout-level M7 physics while giving a readable tree-zone-time pathway table.
    """
    overlap_mod = load_module(OVERLAP_SCRIPT, "overlap_raytrace_for_zone_explanation")
    ray = overlap_mod.ray
    candidates = ray.trees.load_candidates(CANDIDATES_CSV)
    candidate_index = {candidate.position_id: idx for idx, candidate in enumerate(candidates)}

    rows: dict[tuple[str, str, str, str, str], dict[str, object]] = {}
    selected_indices_by_layout: dict[str, list[int]] = {}
    meta_by_layout: dict[str, dict[str, object]] = {}
    for _, layout in key.iterrows():
        selected_ids = selected_positions_from_row(layout, position_ids)
        selected_indices = [candidate_index[pid] for pid in selected_ids if pid in candidate_index]
        selected_indices_by_layout[str(layout["layout_id"])] = selected_indices
        meta_by_layout[str(layout["layout_id"])] = layout.to_dict()

    for group in ray.TIME_GROUPS:
        time_group = str(group["time_group"])
        tau = float(group["tree_transmittance"])
        active_times = overlap_mod.active_times_for_group(group)
        if not active_times:
            continue
        for _, sun_vector in active_times:
            samples = ray.window_samples_by_time(sun_vector)
            n_samples = len(samples)
            hit_trees = np.zeros((n_samples, len(candidates)), dtype=np.int8)
            for c_idx, candidate in enumerate(candidates):
                for s_idx, sample in enumerate(samples):
                    if ray.crossed_ellipse_intersections(sample.point, sun_vector, candidate) > 0:
                        hit_trees[s_idx, c_idx] = 1

            beam_shgc = np.array(
                [sample.beam_weight * ray.SHGC_BY_FACADE[sample.facade] for sample in samples],
                dtype=np.float64,
            )
            sample_facades = np.array([sample.facade for sample in samples], dtype=object)
            sample_zones = np.array([zone_norm(sample.zone) for sample in samples], dtype=object)

            for layout_id, selected_indices in selected_indices_by_layout.items():
                if not selected_indices:
                    continue
                selected_hits = hit_trees[:, selected_indices]
                hit_count = selected_hits.sum(axis=1).astype(np.float64)
                valid = hit_count > 0
                if not valid.any():
                    continue
                blocked = 1.0 - np.power(tau, hit_count, dtype=np.float64)
                corrected_weight = blocked * beam_shgc / len(active_times)

                for local_idx, c_idx in enumerate(selected_indices):
                    candidate = candidates[c_idx]
                    tree_hits = (selected_hits[:, local_idx] > 0) & valid
                    if not tree_hits.any():
                        continue
                    attributed = np.zeros(n_samples, dtype=np.float64)
                    attributed[tree_hits] = corrected_weight[tree_hits] / hit_count[tree_hits]
                    for zone in sorted(set(sample_zones[tree_hits])):
                        zone_mask = tree_hits & (sample_zones == zone)
                        for facade in sorted(set(sample_facades[zone_mask])):
                            mask = zone_mask & (sample_facades == facade)
                            weight = float(attributed[mask].sum())
                            if weight <= 1.0e-10:
                                continue
                            key_tuple = (layout_id, candidate.position_id, zone, str(facade), time_group)
                            item = rows.setdefault(
                                key_tuple,
                                {
                                    "layout_id": layout_id,
                                    "layout_name": meta_by_layout[layout_id].get("layout_name", layout_id),
                                    "sample_type": "optimization_representative",
                                    "N_tree": int(meta_by_layout[layout_id]["N_tree"]),
                                    "position_id": candidate.position_id,
                                    "zone_norm": zone,
                                    "facade": str(facade),
                                    "time_group": time_group,
                                    "raytrace_weight": 0.0,
                                    "attribution": "equal_share_tree_overlap",
                                },
                            )
                            item["raytrace_weight"] += weight

    out = pd.DataFrame(rows.values())
    if out.empty:
        return out
    return out.sort_values(["layout_id", "raytrace_weight"], ascending=[True, False]).reset_index(drop=True)


def key_layout_zone_summary(position_ids: list[str]) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    key = pd.read_csv(KEY_LAYOUTS_CSV)
    if "sample_type" not in key.columns:
        key["sample_type"] = "optimization_representative"
    missing_z = [f"z_{pid}" for pid in position_ids if f"z_{pid}" not in key.columns]
    if missing_z:
        selected_sets = key["selected_positions"].fillna("").map(lambda text: set(str(text).split(";")))
        for pid in position_ids:
            key[f"z_{pid}"] = selected_sets.map(lambda selected, pid=pid: int(pid in selected))
    overlap_mod = load_module(OVERLAP_SCRIPT, "overlap_raytrace_for_key_zone_time")
    _, _, key_zone_time = overlap_mod.build_overlap_features(key, return_zone_time=True)
    key_zone_time["zone_norm"] = key_zone_time["zone"].map(zone_norm)
    key_zone_time["raytrace_weight"] = pd.to_numeric(key_zone_time["overlap_raytrace_weight"], errors="coerce").fillna(0.0)
    key_tree_zone_time = attributed_key_tree_zone_time(key, position_ids)
    key_zone_weights = summarize_layout_zone(key_zone_time)

    zone_opt = pd.read_csv(ZONE_RESULTS_OPT_CSV)
    zone_opt["zone_norm"] = zone_opt["zone"].map(zone_norm)
    response_cols = [
        "layout_id",
        "zone_norm",
        "zone_cooling_kwh_pct_change",
        "zone_heating_kwh_pct_change",
        "zone_total_hvac_kwh_pct_change",
    ]
    key_base = key[["layout_id", "layout_name", "N_tree", "short_role", "role", "selected_positions"]].merge(
        zone_opt[response_cols],
        on="layout_id",
        how="left",
    )
    key_base = key_base[key_base["zone_norm"].isin(ZONE_ORDER)].copy()
    key_base["sample_type"] = "optimization_representative"

    weight_cols = ["raytrace_total_weight", "raytrace_cooling_weight", "raytrace_heating_weight"]
    key_zone = key_base.merge(
        key_zone_weights[["layout_id", "zone_norm", *weight_cols]],
        on=["layout_id", "zone_norm"],
        how="left",
    )
    key_zone[weight_cols] = key_zone[weight_cols].fillna(0.0)
    key_zone["zone_cooling_reduction_pct"] = -key_zone["zone_cooling_kwh_pct_change"]
    total_by_layout = key_zone.groupby("layout_id")["raytrace_cooling_weight"].transform("sum").replace(0, np.nan)
    key_zone["raytrace_cooling_share_pct"] = key_zone["raytrace_cooling_weight"] / total_by_layout * 100.0
    key_zone["raytrace_cooling_share_pct"] = key_zone["raytrace_cooling_share_pct"].fillna(0.0)

    candidate = pd.read_csv(CANDIDATES_CSV)
    top_edges = key_tree_zone_time.merge(candidate[["position_id", "distance_layer", "position_type", "x", "y"]], on="position_id", how="left")
    top_edges = top_edges.merge(key[["layout_id", "short_role", "role"]], on="layout_id", how="left")
    top_edges["zone_label"] = top_edges["zone_norm"].map(ZONE_LABELS).fillna(top_edges["zone_norm"])
    top_edges["time_label"] = top_edges["time_group"].map(TIME_LABELS).fillna(top_edges["time_group"])
    total_edge_weight = top_edges.groupby("layout_id")["raytrace_weight"].transform("sum").replace(0, np.nan)
    top_edges["layout_weight_share_pct"] = top_edges["raytrace_weight"] / total_edge_weight * 100.0
    top_edges = top_edges.sort_values(["layout_id", "raytrace_weight"], ascending=[True, False])
    return key_zone_time, key_zone, top_edges


def matrix_from_key(key_zone: pd.DataFrame, value_col: str) -> pd.DataFrame:
    roles = pd.read_csv(KEY_LAYOUTS_CSV)[["layout_id", "short_role"]]
    role_order = roles["short_role"].tolist()
    pivot = key_zone.pivot_table(index="zone_norm", columns="short_role", values=value_col, aggfunc="sum")
    pivot = pivot.reindex(ZONE_ORDER)
    pivot = pivot[[role for role in role_order if role in pivot.columns]]
    return pivot


def draw_heatmap(ax: plt.Axes, matrix: pd.DataFrame, title: str, cbar_label: str, cmap, vmin: float | None = None, vmax: float | None = None) -> None:
    im = ax.imshow(matrix.to_numpy(dtype=float), aspect="auto", cmap=cmap, vmin=vmin, vmax=vmax)
    ax.set_title(title)
    ax.set_xticks(np.arange(len(matrix.columns)))
    ax.set_xticklabels(matrix.columns, rotation=32, ha="right")
    ax.set_yticks(np.arange(len(matrix.index)))
    ax.set_yticklabels([ZONE_LABELS.get(zone, zone) for zone in matrix.index])
    ax.grid(False)
    cbar = plt.colorbar(im, ax=ax, fraction=0.046, pad=0.02)
    cbar.set_label(cbar_label)
    cbar.ax.tick_params(labelsize=6.8)


def plot_figure(key_zone: pd.DataFrame, joined: pd.DataFrame, top_edges: pd.DataFrame, corr: pd.DataFrame) -> pd.DataFrame:
    configure_style()
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(3, 2, figsize=(8.8, 9.2), constrained_layout=True)
    ax_a, ax_b, ax_c, ax_d, ax_e, ax_f = axes.ravel()

    share_matrix = matrix_from_key(key_zone, "raytrace_cooling_share_pct")
    cooling_matrix = matrix_from_key(key_zone, "zone_cooling_reduction_pct")
    green_cmap = LinearSegmentedColormap.from_list(
        "zone_green_soft",
        ["#F8FBF6", "#E1F0DD", "#B9DDB5", "#76B67A", "#3B8D59", "#155F3F"],
    )
    draw_heatmap(
        ax_a,
        share_matrix,
        "M7 direct cooling pathway",
        "Overlap-weight share (%)",
        green_cmap,
        vmin=0,
        vmax=np.nanmax(share_matrix.to_numpy()),
    )
    draw_heatmap(
        ax_b,
        cooling_matrix,
        "EnergyPlus zone cooling response",
        "Cooling reduction (%)",
        green_cmap,
        vmin=0,
        vmax=max(10, np.nanmax(cooling_matrix.to_numpy())),
    )

    plot_data = joined[joined["zone_norm"].isin(ZONE_ORDER)].copy()
    colors = {
        "PERIMETER_BOT_ZN_4": "#B9828A",
        "PERIMETER_MID_ZN_4": "#B9828A",
        "PERIMETER_TOP_ZN_4": "#B9828A",
        "PERIMETER_BOT_ZN_2": "#70A88F",
        "PERIMETER_MID_ZN_2": "#70A88F",
        "PERIMETER_TOP_ZN_2": "#70A88F",
        "PERIMETER_BOT_ZN_1": "#6A8BB8",
        "PERIMETER_MID_ZN_1": "#6A8BB8",
        "PERIMETER_TOP_ZN_1": "#6A8BB8",
        "PERIMETER_BOT_ZN_3": "#9B8AB5",
        "PERIMETER_MID_ZN_3": "#9B8AB5",
        "PERIMETER_TOP_ZN_3": "#9B8AB5",
    }
    for zone_group, label in [
        (["PERIMETER_BOT_ZN_4", "PERIMETER_MID_ZN_4", "PERIMETER_TOP_ZN_4"], "West"),
        (["PERIMETER_BOT_ZN_2", "PERIMETER_MID_ZN_2", "PERIMETER_TOP_ZN_2"], "East"),
        (["PERIMETER_BOT_ZN_1", "PERIMETER_MID_ZN_1", "PERIMETER_TOP_ZN_1"], "South"),
        (["PERIMETER_BOT_ZN_3", "PERIMETER_MID_ZN_3", "PERIMETER_TOP_ZN_3"], "North"),
    ]:
        sub = plot_data[plot_data["zone_norm"].isin(zone_group)]
        ax_c.scatter(
            sub["raytrace_cooling_weight"],
            sub["zone_cooling_reduction_pct"],
            s=9,
            alpha=0.22,
            color=colors[zone_group[0]],
            linewidths=0,
            label=label,
        )
    valid = plot_data[["raytrace_cooling_weight", "zone_cooling_reduction_pct"]].dropna()
    r = pearson(valid["raytrace_cooling_weight"], valid["zone_cooling_reduction_pct"])
    if len(valid) > 2:
        coeff = np.polyfit(valid["raytrace_cooling_weight"], valid["zone_cooling_reduction_pct"], 1)
        x_line = np.linspace(valid["raytrace_cooling_weight"].min(), valid["raytrace_cooling_weight"].max(), 100)
        ax_c.plot(x_line, coeff[0] * x_line + coeff[1], color="#111111", linewidth=1.0)
    ax_c.set_title("Overlap pathway weight vs response")
    ax_c.set_xlabel("M7 cooling weight")
    ax_c.set_ylabel("Zone cooling reduction (%)")
    ax_c.text(0.04, 0.94, f"Pearson r = {r:.2f}", transform=ax_c.transAxes, ha="left", va="top", fontsize=8.2)
    ax_c.text(0.04, 0.84, "x=0 band: indirect/system response", transform=ax_c.transAxes, ha="left", va="top", fontsize=7.4, color="#555555")
    ax_c.legend(frameon=False, loc="lower right", ncol=2)

    corr_plot = corr[corr["zone"].isin(ZONE_ORDER)].copy()
    corr_plot["zone_order"] = corr_plot["zone"].map({zone: i for i, zone in enumerate(ZONE_ORDER)})
    corr_plot = corr_plot.sort_values("zone_order", ascending=False)
    corr_values = corr_plot["corr_cooling_weight_vs_cooling_reduction"].fillna(0.0)
    bar_colors = [
        colors.get(zone, "#bdbdbd") if np.isfinite(raw) else "#d9d9d9"
        for zone, raw in zip(corr_plot["zone"], corr_plot["corr_cooling_weight_vs_cooling_reduction"])
    ]
    y_corr = np.arange(len(corr_plot))
    ax_d.barh(y_corr, corr_values, color=bar_colors, edgecolor="white", linewidth=0.3)
    ax_d.axvline(0.0, color="#333333", linewidth=0.6)
    ax_d.set_yticks(y_corr)
    ax_d.set_yticklabels([ZONE_LABELS.get(zone, zone) for zone in corr_plot["zone"]])
    ax_d.set_xlim(0, 1.05)
    ax_d.set_xlabel("Pearson r")
    ax_d.set_title("Where direct shading explains cooling")
    for y_i, value, raw in zip(y_corr, corr_values, corr_plot["corr_cooling_weight_vs_cooling_reduction"]):
        label = "n/a" if not np.isfinite(raw) else f"{value:.2f}"
        ax_d.text(min(value + 0.025, 0.98), y_i, label, va="center", ha="left", fontsize=7.4, color="#333333")

    total_id = pd.read_csv(KEY_LAYOUTS_CSV).loc[lambda df: df["short_role"] == "Total optimum", "layout_id"].iloc[0]
    total_edges = top_edges[top_edges["layout_id"] == total_id].copy()
    zone_time = total_edges.groupby(["zone_norm", "time_group"], as_index=False)["raytrace_weight"].sum()
    top_zones = zone_time.groupby("zone_norm")["raytrace_weight"].sum().sort_values(ascending=False).head(6).index.tolist()
    pivot = zone_time.pivot_table(index="zone_norm", columns="time_group", values="raytrace_weight", aggfunc="sum").fillna(0.0)
    pivot = pivot.reindex(top_zones)
    y = np.arange(len(pivot))
    left = np.zeros(len(pivot))
    time_order = ["cooling_daytime", "summer_afternoon", "peak_cooling_hours", "heating_daytime", "winter_sunny_hours", "occupied_hours"]
    time_colors = {
        "cooling_daytime": "#6A8BB8",
        "summer_afternoon": "#D8C67A",
        "peak_cooling_hours": "#B9828A",
        "heating_daytime": "#9B8AB5",
        "winter_sunny_hours": "#C99A59",
        "occupied_hours": "#70A88F",
    }
    for time_group in time_order:
        if time_group not in pivot.columns:
            continue
        values = pivot[time_group].to_numpy(dtype=float)
        ax_e.barh(y, values, left=left, color=time_colors[time_group], edgecolor="white", linewidth=0.25, label=TIME_LABELS[time_group])
        left += values
    ax_e.set_yticks(y)
    ax_e.set_yticklabels([ZONE_LABELS.get(zone, zone) for zone in pivot.index])
    ax_e.invert_yaxis()
    ax_e.set_xlabel("M7 attributed pathway weight")
    ax_e.set_title("Zone-time pathways in total optimum")
    ax_e.legend(frameon=False, loc="lower right", fontsize=6.4)

    concentration_rows: list[dict[str, object]] = []
    role_order = pd.read_csv(KEY_LAYOUTS_CSV)[["layout_id", "short_role"]]
    role_palette = {
        "Total optimum": "#6A8BB8",
        "Peak optimum": "#B9828A",
        "Cost-balanced": "#70A88F",
        "Heating-preserving": "#7E858B",
        "Low-tree efficient": "#C99A59",
        "Peak/tree efficient": "#9B8AB5",
    }
    for _, role_row in role_order.iterrows():
        sub = top_edges[top_edges["layout_id"] == role_row["layout_id"]].sort_values("raytrace_weight", ascending=False).copy()
        if sub.empty:
            continue
        weights = sub["raytrace_weight"].to_numpy(dtype=float)
        total = weights.sum()
        cumulative = np.cumsum(weights) / total * 100.0 if total > 0 else np.zeros_like(weights)
        x_rank = np.arange(1, len(cumulative) + 1)
        is_total = role_row["short_role"] == "Total optimum"
        ax_f.plot(
            x_rank,
            cumulative,
            color=role_palette.get(role_row["short_role"], "#777777"),
            linewidth=1.4 if is_total else 0.9,
            alpha=1.0 if is_total else 0.55,
            label=role_row["short_role"],
        )
        for k in [5, 10, 20]:
            if len(cumulative) >= k:
                concentration_rows.append(
                    {
                        "layout_id": role_row["layout_id"],
                        "short_role": role_row["short_role"],
                        "top_k": k,
                        "cumulative_weight_share_pct": cumulative[k - 1],
                    }
                )
    ax_f.axhline(50, color="#bdbdbd", linewidth=0.7, linestyle="--")
    ax_f.axhline(80, color="#bdbdbd", linewidth=0.7, linestyle=":")
    ax_f.set_xlim(1, 40)
    ax_f.set_ylim(0, 100)
    ax_f.set_xlabel("Top-k attributed pathways")
    ax_f.set_ylabel("Cumulative weight share (%)")
    ax_f.set_title("Cumulative contribution of top pathways")
    ax_f.legend(frameon=False, loc="lower right", fontsize=6.0)

    for label, ax in zip(["a", "b", "c", "d", "e", "f"], axes.ravel()):
        ax.text(-0.12, 1.05, label, transform=ax.transAxes, ha="left", va="bottom", fontsize=12, fontweight="bold")

    for ext in ["png", "pdf", "svg", "tiff"]:
        fig.savefig(FIG_DIR / f"nature_zone_hypergraph_explanation.{ext}", bbox_inches="tight")
    plt.close(fig)
    return pd.DataFrame(concentration_rows)


def write_report(corr: pd.DataFrame, key_zone: pd.DataFrame, top_edges: pd.DataFrame) -> None:
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    all_row = corr[corr["zone"] == "ALL_PERIMETER"].iloc[0]
    total_id = pd.read_csv(KEY_LAYOUTS_CSV).loc[lambda df: df["short_role"] == "Total optimum", "layout_id"].iloc[0]
    top_total = top_edges[top_edges["layout_id"] == total_id].sort_values("raytrace_weight", ascending=False).head(8)
    lines = [
        "# Zone-level M7 dynamic hypergraph explanation",
        "",
        f"- All-perimeter correlation between M7 overlap cooling weight and zone cooling reduction: r={all_row['corr_cooling_weight_vs_cooling_reduction']:.3f}.",
        f"- All-perimeter correlation between M7 overlap heating weight and zone heating increase: r={all_row['corr_heating_weight_vs_heating_increase']:.3f}.",
        f"- Key layouts summarized: {key_zone['layout_id'].nunique()}.",
        "",
        "## Top attributed pathways in the total-HVAC optimum",
        "",
    ]
    for _, row in top_total.iterrows():
        lines.append(
            f"- {row['position_id']} -> {row['zone_label']} -> {row['time_label']}: "
            f"weight={row['raytrace_weight']:.3f}, share={row['layout_weight_share_pct']:.2f}%."
        )
    lines.extend(
        [
            "",
            "## Files",
            "",
            "- outputs/tables/zone_hypergraph_layout_zone_time_summary.csv",
            "- outputs/tables/zone_hypergraph_correlation.csv",
            "- outputs/tables/zone_hypergraph_key_layout_zone_summary.csv",
            "- outputs/tables/zone_hypergraph_top_edges.csv",
            "- outputs/figures/nature_zone_hypergraph_explanation.png",
        ]
    )
    (REPORT_DIR / "zone_hypergraph_explanation_summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    TABLE_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    layouts = pd.read_csv(LAYOUTS_CSV)
    candidates = pd.read_csv(CANDIDATES_CSV)
    position_ids = candidates["position_id"].tolist()
    overlap_zone_time = prepare_overlap_zone_time()

    usable_layouts = layouts[layouts["sample_type"].isin(["typical", "random_stratified"])].copy()
    zone_time = overlap_zone_time[overlap_zone_time["layout_id"].isin(usable_layouts["layout_id"])].copy()
    layout_zone = summarize_layout_zone(zone_time)
    response = zone_response_all_samples()
    corr, joined = correlation_table(layout_zone, response)

    key_zone_time, key_zone, top_edges = key_layout_zone_summary(position_ids)

    zone_time.to_csv(TABLE_DIR / "zone_hypergraph_layout_zone_time_summary.csv", index=False, encoding="utf-8-sig")
    corr.to_csv(TABLE_DIR / "zone_hypergraph_correlation.csv", index=False, encoding="utf-8-sig")
    key_zone.to_csv(TABLE_DIR / "zone_hypergraph_key_layout_zone_summary.csv", index=False, encoding="utf-8-sig")
    top_edges.to_csv(TABLE_DIR / "zone_hypergraph_top_edges.csv", index=False, encoding="utf-8-sig")
    joined.to_csv(TABLE_DIR / "zone_hypergraph_response_joined_source.csv", index=False, encoding="utf-8-sig")

    concentration = plot_figure(key_zone, joined, top_edges, corr)
    concentration.to_csv(TABLE_DIR / "zone_hypergraph_edge_concentration.csv", index=False, encoding="utf-8-sig")
    write_report(corr, key_zone, top_edges)
    print(f"Wrote zone hypergraph figure: {FIG_DIR / 'nature_zone_hypergraph_explanation.png'}")
    print(f"Wrote zone correlation table: {TABLE_DIR / 'zone_hypergraph_correlation.csv'}")


if __name__ == "__main__":
    main()
