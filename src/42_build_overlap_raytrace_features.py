"""Build layout-level raytrace features with tree-count shadow overlap.

This branch differs from the candidate-additive raytrace features in
``39_build_raytrace_hypergraph_features.py``. For each layout, representative
time, and window sample point, all selected trees are tested on the same solar
ray. Each tree is counted at most once for a ray. The combined beam reduction is
then computed as

    blocked = 1 - tree_tau ** hit_tree_count

This avoids simply summing multiple trees that shade the same window sample, and
it treats the crossed-ellipse crown as one tree-level shading object.

Outputs:
- data/raytrace_hypergraph/layout_overlap_tree_raytrace_summary.csv
- data/raytrace_hypergraph/layout_overlap_tree_raytrace_zone_time_summary.csv
- data/raytrace_hypergraph/overlap_tree_raytrace_diagnostics_by_n.csv
- outputs/reports/overlap_raytrace_feature_summary.md
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
LAYOUTS_CSV = PROJECT_ROOT / "data" / "processed" / "layout_samples.csv"
CANDIDATES_CSV = PROJECT_ROOT / "data" / "processed" / "candidate_positions.csv"
ADDITIVE_RAYTRACE_CSV = PROJECT_ROOT / "data" / "raytrace_hypergraph" / "layout_raytrace_summary.csv"
OUT_DIR = PROJECT_ROOT / "data" / "raytrace_hypergraph"
REPORT_DIR = PROJECT_ROOT / "outputs" / "reports"


def load_module(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot import module from {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


ray = load_module(PROJECT_ROOT / "src" / "39_build_raytrace_hypergraph_features.py", "raytrace_features_for_overlap")


def active_times_for_group(group: dict[str, object]) -> list[tuple[object, np.ndarray]]:
    active: list[tuple[object, np.ndarray]] = []
    for local_time in group["times"]:
        sun_vector, altitude, _ = ray.solar_vector_enu(local_time)
        if altitude > 0.0:
            active.append((local_time, sun_vector))
    return active


def feature_names(time_groups: list[str], facades: list[str], zones: list[str]) -> list[str]:
    return [
        "overlap_raytrace_hyperedge_count",
        "overlap_raytrace_total_weight",
        *[f"overlap_raytrace_weight_time_{group}" for group in time_groups],
        *[f"overlap_raytrace_weight_facade_{facade.lower()}" for facade in facades],
        *[f"overlap_raytrace_weight_zone_{ray.safe_id(zone)}" for zone in zones],
    ]


def build_overlap_features(
    layouts: pd.DataFrame | None = None,
    return_zone_time: bool = False,
) -> tuple[pd.DataFrame, pd.DataFrame] | tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    candidates = ray.trees.load_candidates(CANDIDATES_CSV)
    if layouts is None:
        layouts = pd.read_csv(LAYOUTS_CSV)
    else:
        layouts = layouts.copy()
    position_ids = [candidate.position_id for candidate in candidates]
    z_matrix = layouts[[f"z_{pid}" for pid in position_ids]].to_numpy(dtype=np.float32)

    time_groups = [str(group["time_group"]) for group in ray.TIME_GROUPS]
    facades = ["South", "East", "West", "North"]

    all_zones: set[str] = set()
    for group in ray.TIME_GROUPS:
        for _, sun_vector in active_times_for_group(group):
            all_zones.update(sample.zone for sample in ray.window_samples_by_time(sun_vector))
    zones = sorted(all_zones)

    columns = feature_names(time_groups, facades, zones)
    values = {column: np.zeros(len(layouts), dtype=np.float64) for column in columns}
    zone_time_weights: dict[tuple[str, str], np.ndarray] = {
        (zone, time_group): np.zeros(len(layouts), dtype=np.float64)
        for zone in zones
        for time_group in time_groups
    }

    for group in ray.TIME_GROUPS:
        time_group = str(group["time_group"])
        tau = float(group["tree_transmittance"])
        active_times = active_times_for_group(group)
        if not active_times:
            continue
        print(f"Tree-count overlap ray tracing: {time_group} ({len(active_times)} times)", flush=True)
        for _, sun_vector in active_times:
            samples = ray.window_samples_by_time(sun_vector)
            n_samples = len(samples)
            hit_trees = np.zeros((n_samples, len(candidates)), dtype=np.int8)

            for c_idx, candidate in enumerate(candidates):
                for s_idx, sample in enumerate(samples):
                    hits = ray.crossed_ellipse_intersections(sample.point, sun_vector, candidate)
                    if hits > 0:
                        hit_trees[s_idx, c_idx] = 1

            total_hit_trees = hit_trees.astype(np.float32) @ z_matrix.T
            blocked = 1.0 - np.power(tau, total_hit_trees, dtype=np.float64)

            beam_shgc = np.array(
                [sample.beam_weight * ray.SHGC_BY_FACADE[sample.facade] for sample in samples],
                dtype=np.float64,
            )
            weighted = blocked * beam_shgc[:, None] / len(active_times)
            values["overlap_raytrace_total_weight"] += weighted.sum(axis=0)
            values[f"overlap_raytrace_weight_time_{time_group}"] += weighted.sum(axis=0)

            sample_facades = np.array([sample.facade for sample in samples], dtype=object)
            sample_zones = np.array([sample.zone for sample in samples], dtype=object)

            for facade in facades:
                mask = sample_facades == facade
                if mask.any():
                    values[f"overlap_raytrace_weight_facade_{facade.lower()}"] += weighted[mask, :].sum(axis=0)

            for zone in zones:
                mask = sample_zones == zone
                if mask.any():
                    zone_weight = weighted[mask, :].sum(axis=0)
                    values[f"overlap_raytrace_weight_zone_{ray.safe_id(zone)}"] += zone_weight
                    zone_time_weights[(zone, time_group)] += zone_weight

    hyperedge_count = np.zeros(len(layouts), dtype=np.int64)
    for vector in zone_time_weights.values():
        hyperedge_count += vector > 1.0e-8
    values["overlap_raytrace_hyperedge_count"] = hyperedge_count.astype(np.float64)

    feature_df = pd.DataFrame(values)
    feature_df["overlap_raytrace_hyperedge_count"] = feature_df["overlap_raytrace_hyperedge_count"].round().astype(int)
    summary = pd.concat(
        [
            layouts[["layout_id", "layout_name", "sample_type", "N_tree"]].reset_index(drop=True),
            feature_df.reset_index(drop=True),
        ],
        axis=1,
    )

    diagnostics = make_diagnostics(summary)

    if return_zone_time:
        rows: list[dict[str, object]] = []
        layout_meta = layouts[["layout_id", "layout_name", "sample_type", "N_tree"]].reset_index(drop=True)
        for layout_index, layout in layout_meta.iterrows():
            for (zone, time_group), vector in zone_time_weights.items():
                rows.append(
                    {
                        "layout_id": layout["layout_id"],
                        "layout_name": layout["layout_name"],
                        "sample_type": layout["sample_type"],
                        "N_tree": int(layout["N_tree"]),
                        "zone": zone,
                        "time_group": time_group,
                        "overlap_raytrace_weight": float(vector[layout_index]),
                    }
                )
        zone_time = pd.DataFrame(rows)
        return summary, diagnostics, zone_time

    return summary, diagnostics


def make_diagnostics(summary: pd.DataFrame) -> pd.DataFrame:
    if not ADDITIVE_RAYTRACE_CSV.exists():
        return pd.DataFrame()
    additive = pd.read_csv(ADDITIVE_RAYTRACE_CSV)[["layout_id", "raytrace_total_weight"]]
    merged = summary.merge(additive, on="layout_id", how="left")
    merged["additive_minus_tree_overlap_abs"] = merged["raytrace_total_weight"] - merged["overlap_raytrace_total_weight"]
    merged["additive_minus_tree_overlap_pct_of_additive"] = np.where(
        merged["raytrace_total_weight"] > 0,
        merged["additive_minus_tree_overlap_abs"] / merged["raytrace_total_weight"] * 100.0,
        0.0,
    )
    diagnostics = (
        merged.groupby("N_tree", as_index=False)
        .agg(
            n_layouts=("layout_id", "count"),
            additive_total_mean=("raytrace_total_weight", "mean"),
            overlap_total_mean=("overlap_raytrace_total_weight", "mean"),
            additive_minus_overlap_pct_mean=("additive_minus_tree_overlap_pct_of_additive", "mean"),
            additive_minus_overlap_pct_median=("additive_minus_tree_overlap_pct_of_additive", "median"),
            additive_minus_overlap_pct_min=("additive_minus_tree_overlap_pct_of_additive", "min"),
            additive_minus_overlap_pct_max=("additive_minus_tree_overlap_pct_of_additive", "max"),
        )
    )
    return diagnostics


def write_report(summary: pd.DataFrame, diagnostics: pd.DataFrame) -> None:
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    lines = [
        "# Layout-level overlap raytrace features",
        "",
        "- Multi-tree overlap is handled at the layout-window-sample level.",
        "- Each selected tree is counted at most once along a ray.",
        "- Combined attenuation uses 1 - tree_tau ** hit_tree_count.",
        f"- Layouts summarized: {len(summary)}.",
        f"- Feature columns: {sum(col.startswith('overlap_raytrace_') for col in summary.columns)}.",
        "",
    ]
    if not diagnostics.empty:
        lines.append("## Additive-to-overlap correction by tree number")
        lines.append("")
        for _, row in diagnostics.iterrows():
            lines.append(
                f"- N={int(row['N_tree'])}: additive-minus-tree-overlap mean={row['additive_minus_overlap_pct_mean']:.2f}% "
                f"(median={row['additive_minus_overlap_pct_median']:.2f}%, "
                f"min={row['additive_minus_overlap_pct_min']:.2f}%, max={row['additive_minus_overlap_pct_max']:.2f}%)."
            )
        lines.append("")
    lines.extend(
        [
            "## Files",
            "",
            "- data/raytrace_hypergraph/layout_overlap_tree_raytrace_summary.csv",
            "- data/raytrace_hypergraph/layout_overlap_tree_raytrace_zone_time_summary.csv",
            "- data/raytrace_hypergraph/overlap_tree_raytrace_diagnostics_by_n.csv",
        ]
    )
    (REPORT_DIR / "overlap_raytrace_feature_summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    summary, diagnostics, zone_time = build_overlap_features(return_zone_time=True)
    summary.to_csv(OUT_DIR / "layout_overlap_tree_raytrace_summary.csv", index=False, encoding="utf-8-sig")
    zone_time.to_csv(OUT_DIR / "layout_overlap_tree_raytrace_zone_time_summary.csv", index=False, encoding="utf-8-sig")
    diagnostics.to_csv(OUT_DIR / "overlap_tree_raytrace_diagnostics_by_n.csv", index=False, encoding="utf-8-sig")
    write_report(summary, diagnostics)
    print(f"Wrote overlap summary: {OUT_DIR / 'layout_overlap_tree_raytrace_summary.csv'}")
    print(f"Wrote diagnostics: {OUT_DIR / 'overlap_tree_raytrace_diagnostics_by_n.csv'}")


if __name__ == "__main__":
    main()
