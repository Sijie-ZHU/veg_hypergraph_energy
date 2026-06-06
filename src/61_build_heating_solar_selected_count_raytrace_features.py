"""Build count-weighted heating-solar selected ray-tracing features.

This is a cleaner companion to src/59_build_heating_solar_contribution_raytrace_features.py.
It uses the same selected winter time groups, but applies the same weighting
logic as the manuscript M7 annual-smoothed groups:

    blocked solar = (1 - tau^n) * beam solar * SHGC * represented hour count

Thus, heating load and available solar are used only to select the time groups,
not to define a new within-group weighting formula.

Outputs:
- data/raytrace_hypergraph/layout_heating_solar_selected_count_raytrace_summary.csv
- outputs/reports/heating_solar_selected_count_raytrace_feature_summary.md
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SOURCE_SCRIPT = PROJECT_ROOT / "src" / "59_build_heating_solar_contribution_raytrace_features.py"
LAYOUTS_CSV = PROJECT_ROOT / "data" / "processed" / "layout_samples.csv"
CANDIDATES_CSV = PROJECT_ROOT / "data" / "processed" / "candidate_positions.csv"
OUT_DIR = PROJECT_ROOT / "data" / "raytrace_hypergraph"
REPORT_DIR = PROJECT_ROOT / "outputs" / "reports"


def load_source():
    spec = importlib.util.spec_from_file_location("heating_solar_contribution_source", SOURCE_SCRIPT)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot load {SOURCE_SCRIPT}")
    module = importlib.util.module_from_spec(spec)
    sys.modules["heating_solar_contribution_source"] = module
    spec.loader.exec_module(module)
    return module


src = load_source()


def feature_columns() -> list[str]:
    cols: list[str] = []
    for group in src.TIME_GROUPS:
        cols.extend(
            [
                f"heating_solar_count_raytrace_abs_total_{group}",
                f"heating_solar_count_raytrace_available_total_{group}",
                f"heating_solar_count_raytrace_ratio_total_{group}",
            ]
        )
        for facade in src.FACADES:
            f = facade.lower()
            cols.extend(
                [
                    f"heating_solar_count_raytrace_abs_{f}_{group}",
                    f"heating_solar_count_raytrace_available_{f}_{group}",
                    f"heating_solar_count_raytrace_ratio_{f}_{group}",
                ]
            )
        for zone_group in src.ZONE_GROUPS:
            cols.extend(
                [
                    f"heating_solar_count_raytrace_zone_abs_{zone_group}_{group}",
                    f"heating_solar_count_raytrace_zone_available_{zone_group}_{group}",
                    f"heating_solar_count_raytrace_zone_ratio_{zone_group}_{group}",
                ]
            )
    return cols


def build_features() -> tuple[pd.DataFrame, pd.DataFrame]:
    layouts = pd.read_csv(LAYOUTS_CSV)
    candidates = src.ray.trees.load_candidates(CANDIDATES_CSV)
    position_ids = [candidate.position_id for candidate in candidates]
    z_matrix = layouts[[f"z_{pid}" for pid in position_ids]].to_numpy(dtype=np.float32)
    entries, hourly = src.make_time_entries()
    cache = src.precompute_time_geometry(entries, candidates)

    cols = feature_columns()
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
            mask = facades == facade
            if mask.any():
                f = facade.lower()
                if "south" in group and facade != "South":
                    continue
                values[f"heating_solar_count_raytrace_abs_{f}_{group}"] += blocked_weight[mask, :].sum(axis=0)
                values[f"heating_solar_count_raytrace_available_{f}_{group}"] += available_weight[mask, :].sum(axis=0)
        for zone_group in src.ZONE_GROUPS:
            mask = zone_groups == zone_group
            if mask.any():
                if "south" in group and zone_group != "south":
                    continue
                values[f"heating_solar_count_raytrace_zone_abs_{zone_group}_{group}"] += blocked_weight[mask, :].sum(axis=0)
                values[f"heating_solar_count_raytrace_zone_available_{zone_group}_{group}"] += available_weight[mask, :].sum(axis=0)

    for group in src.TIME_GROUPS:
        total_abs = values[f"heating_solar_count_raytrace_abs_total_{group}"]
        total_available = values[f"heating_solar_count_raytrace_available_total_{group}"]
        values[f"heating_solar_count_raytrace_ratio_total_{group}"] = np.divide(
            total_abs,
            total_available,
            out=np.zeros_like(total_abs),
            where=total_available > 0,
        )
        for facade in src.FACADES:
            f = facade.lower()
            abs_col = f"heating_solar_count_raytrace_abs_{f}_{group}"
            avail_col = f"heating_solar_count_raytrace_available_{f}_{group}"
            ratio_col = f"heating_solar_count_raytrace_ratio_{f}_{group}"
            values[ratio_col] = np.divide(
                values[abs_col],
                values[avail_col],
                out=np.zeros_like(values[abs_col]),
                where=values[avail_col] > 0,
            )
        for zone_group in src.ZONE_GROUPS:
            abs_col = f"heating_solar_count_raytrace_zone_abs_{zone_group}_{group}"
            avail_col = f"heating_solar_count_raytrace_zone_available_{zone_group}_{group}"
            ratio_col = f"heating_solar_count_raytrace_zone_ratio_{zone_group}_{group}"
            values[ratio_col] = np.divide(
                values[abs_col],
                values[avail_col],
                out=np.zeros_like(values[abs_col]),
                where=values[avail_col] > 0,
            )

    feature_df = pd.concat(
        [
            layouts[["layout_id", "layout_name", "sample_type", "N_tree"]].reset_index(drop=True),
            pd.DataFrame(values),
        ],
        axis=1,
    )
    time_df = pd.DataFrame(
        [
            {
                "time_group": entry.time_group,
                "representative_time": entry.representative_time.isoformat(sep=" "),
                "month": entry.representative_time.month,
                "hour": entry.representative_time.hour,
                "hour_count": entry.hour_count,
                "heating_load_kwh": entry.heating_load_kwh,
                "available_solar_total": entry.available_solar_total,
                "available_solar_south": entry.available_solar_south,
                "selection_score_weight": entry.score_weight,
                "raytrace_weight": entry.hour_count,
                "tree_transmittance": entry.tree_transmittance,
            }
            for entry in entries
        ]
    )
    return feature_df, time_df


def write_report(feature_df: pd.DataFrame, time_df: pd.DataFrame) -> None:
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    group_summary = (
        time_df.groupby("time_group", as_index=False)
        .agg(
            representative_bins=("representative_time", "count"),
            hour_count=("hour_count", "sum"),
            heating_load_kwh=("heating_load_kwh", "sum"),
            available_solar_total=("available_solar_total", "sum"),
            available_solar_south=("available_solar_south", "sum"),
            months=("month", lambda x: ",".join(str(v) for v in sorted(set(x)))),
        )
        .sort_values("time_group")
    )
    lines = [
        "# Heating-solar selected count-weighted raytrace features",
        "",
        f"- Layouts summarized: {len(feature_df)}.",
        f"- Feature columns: {sum(col.startswith('heating_solar_count_') for col in feature_df.columns)}.",
        "- Time groups are selected by heating demand and available solar contribution.",
        "- Within each selected group, ray-tracing weights use represented hour counts, matching M7.",
        "",
        "## Time-group summary",
        "",
    ]
    for row in group_summary.itertuples(index=False):
        lines.append(
            f"- {row.time_group}: {int(row.representative_bins)} bins, {int(row.hour_count)} hours, "
            f"{row.heating_load_kwh:.1f} kWh heating load, months={row.months}."
        )
    (REPORT_DIR / "heating_solar_selected_count_raytrace_feature_summary.md").write_text(
        "\n".join(lines) + "\n", encoding="utf-8"
    )


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    feature_df, time_df = build_features()
    feature_path = OUT_DIR / "layout_heating_solar_selected_count_raytrace_summary.csv"
    time_path = OUT_DIR / "heating_solar_selected_count_raytrace_time_groups.csv"
    feature_df.to_csv(feature_path, index=False, encoding="utf-8-sig")
    time_df.to_csv(time_path, index=False, encoding="utf-8-sig")
    write_report(feature_df, time_df)
    print(f"Wrote count-weighted heating-solar features: {feature_path}")
    print(f"Wrote count-weighted heating-solar time groups: {time_path}")


if __name__ == "__main__":
    main()
