"""Build annual-smoothed overlap ray-tracing features.

The existing ray-traced hypergraph uses a small set of representative time
groups. This script adds broader annual-smoothed groups using weighted
month-hour bins:

- cooling_occupied_solar
- heating_occupied_solar
- transition_occupied_solar
- annual_occupied_solar
- peak_cooling_top5

For every group, the script computes tree-overlap shading over selected layouts
using the crossed-ellipse canopy model. Outputs include both absolute blocked
solar-gain weights and blocked/available ratios by facade and by zone group.

Outputs:
- data/raytrace_hypergraph/layout_annual_smoothed_overlap_raytrace_summary.csv
- data/raytrace_hypergraph/annual_smoothed_raytrace_time_groups.csv
- outputs/reports/annual_smoothed_raytrace_feature_summary.md
"""

from __future__ import annotations

import datetime as dt
import importlib.util
import math
import sqlite3
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
LAYOUTS_CSV = PROJECT_ROOT / "data" / "processed" / "layout_samples.csv"
CANDIDATES_CSV = PROJECT_ROOT / "data" / "processed" / "candidate_positions.csv"
EPLUS_RESULTS_CSV = PROJECT_ROOT / "outputs" / "tables" / "eplus_results_all_samples.csv"
OUT_DIR = PROJECT_ROOT / "data" / "raytrace_hypergraph"
REPORT_DIR = PROJECT_ROOT / "outputs" / "reports"

COOLING_VAR = "Zone Ideal Loads Zone Total Cooling Energy"
OCCUPIED_START_HOUR = 7
OCCUPIED_END_HOUR = 18
TOP_COOLING_FRACTION = 0.05
MIN_ALTITUDE_DEG = 0.0

TIME_GROUPS = [
    "cooling_occupied_solar",
    "heating_occupied_solar",
    "transition_occupied_solar",
    "annual_occupied_solar",
    "peak_cooling_top5",
]
FACADES = ["South", "East", "West", "North"]
ZONE_GROUPS = ["south", "east", "west", "north"]


@dataclass(frozen=True)
class TimeEntry:
    time_group: str
    representative_time: dt.datetime
    actual_hour_count: int
    tree_transmittance: float


def load_module(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot import module from {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


ray = load_module(PROJECT_ROOT / "src" / "39_build_raytrace_hypergraph_features.py", "raytrace_for_annual_smoothing")


def seasonal_tau(month: int) -> float:
    if month in {6, 7, 8, 9}:
        return 0.15
    if month in {11, 12, 1, 2, 3}:
        return 0.60
    return 0.35


def season_group(month: int) -> str:
    if month in {6, 7, 8, 9}:
        return "cooling_occupied_solar"
    if month in {11, 12, 1, 2, 3}:
        return "heating_occupied_solar"
    return "transition_occupied_solar"


def zone_group_from_zone(zone: str) -> str:
    lowered = zone.lower()
    if "zn_1" in lowered:
        return "south"
    if "zn_2" in lowered:
        return "east"
    if "zn_3" in lowered:
        return "north"
    if "zn_4" in lowered:
        return "west"
    return "unknown"


def datetime_from_energyplus(year: int, month: int, day: int, hour: int, minute: int = 0) -> dt.datetime:
    # EnergyPlus SQL reports hourly values by the end of each interval. For sun
    # geometry we use the reported hour directly, matching the previous scripts.
    if hour == 24:
        return dt.datetime(year, month, day, 23, minute)
    return dt.datetime(year, month, day, hour, minute)


def is_workday(local_time: dt.datetime) -> bool:
    return local_time.weekday() < 5


def is_occupied_solar_hour(local_time: dt.datetime) -> bool:
    if not is_workday(local_time):
        return False
    if local_time.hour < OCCUPIED_START_HOUR or local_time.hour > OCCUPIED_END_HOUR:
        return False
    _, altitude, _ = ray.solar_vector_enu(local_time)
    return altitude > MIN_ALTITUDE_DEG


def bin_to_representative_time(month: int, hour: int) -> dt.datetime:
    day = 15
    if hour == 24:
        hour = 23
    return dt.datetime(2017, month, day, hour, 0)


def add_binned_entries(rows: list[TimeEntry], time_group: str, times: list[dt.datetime]) -> None:
    counts: dict[tuple[int, int], int] = {}
    for local_time in times:
        key = (local_time.month, local_time.hour)
        counts[key] = counts.get(key, 0) + 1
    for (month, hour), count in sorted(counts.items()):
        representative = bin_to_representative_time(month, hour)
        _, altitude, _ = ray.solar_vector_enu(representative)
        if altitude <= MIN_ALTITUDE_DEG:
            continue
        rows.append(
            TimeEntry(
                time_group=time_group,
                representative_time=representative,
                actual_hour_count=count,
                tree_transmittance=seasonal_tau(month),
            )
        )


def occupied_solar_entries() -> list[TimeEntry]:
    actual_times: dict[str, list[dt.datetime]] = {group: [] for group in TIME_GROUPS if group != "peak_cooling_top5"}
    start = dt.datetime(2017, 1, 1, 1, 0)
    for offset in range(8760):
        local_time = start + dt.timedelta(hours=offset)
        if not is_occupied_solar_hour(local_time):
            continue
        actual_times[season_group(local_time.month)].append(local_time)
        actual_times["annual_occupied_solar"].append(local_time)

    entries: list[TimeEntry] = []
    for group in ["cooling_occupied_solar", "heating_occupied_solar", "transition_occupied_solar", "annual_occupied_solar"]:
        add_binned_entries(entries, group, actual_times[group])
    return entries


def baseline_sql_path() -> Path:
    results = pd.read_csv(EPLUS_RESULTS_CSV)
    row = results[results["layout_id"].eq("L0000")].iloc[0]
    return Path(str(row["run_dir"])) / "eplusout.sql"


def peak_cooling_entries() -> list[TimeEntry]:
    sql_path = baseline_sql_path()
    if not sql_path.exists():
        raise FileNotFoundError(sql_path)
    con = sqlite3.connect(sql_path)
    query = """
        SELECT
            MIN(t.Year) AS year,
            MIN(t.Month) AS month,
            MIN(t.Day) AS day,
            MIN(t.Hour) AS hour,
            SUM(rd.Value) AS cooling_j
        FROM ReportData rd
        JOIN ReportDataDictionary rdd
          ON rd.ReportDataDictionaryIndex = rdd.ReportDataDictionaryIndex
        JOIN Time t
          ON rd.TimeIndex = t.TimeIndex
        WHERE rdd.Name = ?
        GROUP BY rd.TimeIndex
        HAVING cooling_j > 0
        ORDER BY cooling_j DESC
    """
    data = pd.read_sql_query(query, con, params=(COOLING_VAR,))
    con.close()
    n_top = max(1, int(math.ceil(len(data) * TOP_COOLING_FRACTION)))
    times = []
    for row in data.head(n_top).itertuples(index=False):
        local_time = datetime_from_energyplus(int(row.year), int(row.month), int(row.day), int(row.hour))
        _, altitude, _ = ray.solar_vector_enu(local_time)
        if altitude > MIN_ALTITUDE_DEG:
            times.append(local_time)
    entries: list[TimeEntry] = []
    add_binned_entries(entries, "peak_cooling_top5", times)
    return entries


def make_time_entries() -> list[TimeEntry]:
    entries = occupied_solar_entries()
    entries.extend(peak_cooling_entries())
    return entries


def feature_columns() -> list[str]:
    cols = []
    for group in TIME_GROUPS:
        cols.extend(
            [
                f"annual_smooth_overlap_raytrace_abs_total_{group}",
                f"annual_smooth_overlap_raytrace_available_total_{group}",
                f"annual_smooth_overlap_raytrace_ratio_total_{group}",
            ]
        )
        for facade in FACADES:
            f = facade.lower()
            cols.extend(
                [
                    f"annual_smooth_overlap_raytrace_abs_{f}_{group}",
                    f"annual_smooth_overlap_raytrace_available_{f}_{group}",
                    f"annual_smooth_overlap_raytrace_ratio_{f}_{group}",
                ]
            )
        for zone_group in ZONE_GROUPS:
            cols.extend(
                [
                    f"annual_smooth_overlap_raytrace_zone_abs_{zone_group}_{group}",
                    f"annual_smooth_overlap_raytrace_zone_available_{zone_group}_{group}",
                    f"annual_smooth_overlap_raytrace_zone_ratio_{zone_group}_{group}",
                ]
            )
    return cols


def precompute_time_geometry(
    entries: list[TimeEntry],
    candidates: list[ray.trees.Candidate],
) -> dict[dt.datetime, dict[str, object]]:
    unique_times = sorted({entry.representative_time for entry in entries})
    cache: dict[dt.datetime, dict[str, object]] = {}
    for index, local_time in enumerate(unique_times, start=1):
        sun_vector, altitude, _ = ray.solar_vector_enu(local_time)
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
        cache[local_time] = {
            "hit_trees": hit_trees,
            "beam_shgc": beam_shgc,
            "facades": np.array([sample.facade for sample in samples], dtype=object),
            "zone_groups": np.array([zone_group_from_zone(sample.zone) for sample in samples], dtype=object),
            "altitude": altitude,
        }
        if index % 12 == 0 or index == len(unique_times):
            print(f"Precomputed annual-smoothed ray geometry: {index}/{len(unique_times)} times", flush=True)
    return cache


def build_features() -> tuple[pd.DataFrame, pd.DataFrame]:
    layouts = pd.read_csv(LAYOUTS_CSV)
    candidates = ray.trees.load_candidates(CANDIDATES_CSV)
    position_ids = [candidate.position_id for candidate in candidates]
    z_matrix = layouts[[f"z_{pid}" for pid in position_ids]].to_numpy(dtype=np.float32)
    entries = make_time_entries()
    cache = precompute_time_geometry(entries, candidates)

    cols = feature_columns()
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
        for facade in FACADES:
            mask = facades == facade
            if mask.any():
                f = facade.lower()
                values[f"annual_smooth_overlap_raytrace_abs_{f}_{group}"] += blocked_weight[mask, :].sum(axis=0)
                values[f"annual_smooth_overlap_raytrace_available_{f}_{group}"] += available_weight[mask, :].sum(axis=0)
        for zone_group in ZONE_GROUPS:
            mask = zone_groups == zone_group
            if mask.any():
                values[f"annual_smooth_overlap_raytrace_zone_abs_{zone_group}_{group}"] += blocked_weight[mask, :].sum(axis=0)
                values[f"annual_smooth_overlap_raytrace_zone_available_{zone_group}_{group}"] += available_weight[mask, :].sum(axis=0)

    for group in TIME_GROUPS:
        total_abs = values[f"annual_smooth_overlap_raytrace_abs_total_{group}"]
        total_available = values[f"annual_smooth_overlap_raytrace_available_total_{group}"]
        values[f"annual_smooth_overlap_raytrace_ratio_total_{group}"] = np.divide(
            total_abs,
            total_available,
            out=np.zeros_like(total_abs),
            where=total_available > 0,
        )
        for facade in FACADES:
            f = facade.lower()
            abs_col = f"annual_smooth_overlap_raytrace_abs_{f}_{group}"
            avail_col = f"annual_smooth_overlap_raytrace_available_{f}_{group}"
            ratio_col = f"annual_smooth_overlap_raytrace_ratio_{f}_{group}"
            values[ratio_col] = np.divide(values[abs_col], values[avail_col], out=np.zeros_like(values[abs_col]), where=values[avail_col] > 0)
        for zone_group in ZONE_GROUPS:
            abs_col = f"annual_smooth_overlap_raytrace_zone_abs_{zone_group}_{group}"
            avail_col = f"annual_smooth_overlap_raytrace_zone_available_{zone_group}_{group}"
            ratio_col = f"annual_smooth_overlap_raytrace_zone_ratio_{zone_group}_{group}"
            values[ratio_col] = np.divide(values[abs_col], values[avail_col], out=np.zeros_like(values[abs_col]), where=values[avail_col] > 0)

    feature_df = pd.concat(
        [
            layouts[["layout_id", "layout_name", "sample_type", "N_tree"]].reset_index(drop=True),
            pd.DataFrame(values),
        ],
        axis=1,
    )
    time_rows = [
        {
            "time_group": entry.time_group,
            "representative_time": entry.representative_time.isoformat(sep=" "),
            "month": entry.representative_time.month,
            "hour": entry.representative_time.hour,
            "actual_hour_count": entry.actual_hour_count,
            "tree_transmittance": entry.tree_transmittance,
        }
        for entry in entries
    ]
    time_df = pd.DataFrame(time_rows)
    return feature_df, time_df


def write_report(feature_df: pd.DataFrame, time_df: pd.DataFrame) -> None:
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    group_summary = (
        time_df.groupby("time_group", as_index=False)
        .agg(
            representative_bins=("representative_time", "count"),
            actual_hour_count=("actual_hour_count", "sum"),
            months=("month", lambda x: ",".join(str(v) for v in sorted(set(x)))),
        )
        .sort_values("time_group")
    )
    lines = [
        "# Annual-smoothed overlap raytrace features",
        "",
        f"- Layouts summarized: {len(feature_df)}.",
        f"- Feature columns: {sum(col.startswith('annual_smooth_') for col in feature_df.columns)}.",
        "- Absolute columns are blocked beam-solar weights multiplied by the month-hour occurrence count.",
        "- Ratio columns divide the blocked weight by the available beam-solar weight for the same facade or zone group.",
        "- Peak cooling top 5% is derived from the no-tree baseline EnergyPlus SQL and then compressed to weighted month-hour bins.",
        "",
        "## Time-group summary",
        "",
    ]
    for row in group_summary.itertuples(index=False):
        lines.append(
            f"- {row.time_group}: {int(row.representative_bins)} representative month-hour bins, "
            f"{int(row.actual_hour_count)} actual hours, months={row.months}."
        )
    lines.extend(
        [
            "",
            "## Files",
            "",
            "- data/raytrace_hypergraph/layout_annual_smoothed_overlap_raytrace_summary.csv",
            "- data/raytrace_hypergraph/annual_smoothed_raytrace_time_groups.csv",
        ]
    )
    (REPORT_DIR / "annual_smoothed_raytrace_feature_summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    feature_df, time_df = build_features()
    feature_path = OUT_DIR / "layout_annual_smoothed_overlap_raytrace_summary.csv"
    time_path = OUT_DIR / "annual_smoothed_raytrace_time_groups.csv"
    feature_df.to_csv(feature_path, index=False, encoding="utf-8-sig")
    time_df.to_csv(time_path, index=False, encoding="utf-8-sig")
    write_report(feature_df, time_df)
    print(f"Wrote annual-smoothed raytrace features: {feature_path}")
    print(f"Wrote annual-smoothed time groups: {time_path}")


if __name__ == "__main__":
    main()
