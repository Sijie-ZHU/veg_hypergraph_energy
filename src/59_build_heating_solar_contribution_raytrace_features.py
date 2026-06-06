"""Build heating-solar-contribution winter ray-tracing features.

This non-overwriting branch tests a narrower winter-heating hypothesis:
vegetation should penalize heating most during hours that simultaneously have
baseline heating demand and substantial available window solar gains.

Compared with src/56_build_heating_weighted_raytrace_features.py, this script
does not weight winter shading by heating load alone. It first estimates the
no-tree available window solar signal for each baseline heating hour, then
weights month-hour bins by:

    normalized baseline heating load * normalized available window solar gain

Outputs:
- data/raytrace_hypergraph/layout_heating_solar_contribution_raytrace_summary.csv
- data/raytrace_hypergraph/heating_solar_contribution_raytrace_time_groups.csv
- outputs/reports/heating_solar_contribution_raytrace_feature_summary.md
"""

from __future__ import annotations

import datetime as dt
import importlib.util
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

HEATING_VAR = "Zone Ideal Loads Zone Total Heating Energy"
OCCUPIED_START_HOUR = 7
OCCUPIED_END_HOUR = 18
MIN_ALTITUDE_DEG = 0.0
HEATING_MONTHS = {11, 12, 1, 2, 3}
TREE_TRANSMITTANCE_HEATING = 0.60
FACADES = ["South", "East", "West", "North"]
ZONE_GROUPS = ["south", "east", "west", "north"]
TIME_GROUPS = [
    "heating_solar_all",
    "heating_solar_top50",
    "heating_solar_top30",
    "heating_solar_south_top50",
    "heating_solar_south_top30",
]


@dataclass(frozen=True)
class TimeEntry:
    time_group: str
    representative_time: dt.datetime
    hour_count: int
    heating_load_kwh: float
    available_solar_total: float
    available_solar_south: float
    score_weight: float
    tree_transmittance: float = TREE_TRANSMITTANCE_HEATING


def load_module(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot import module from {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


ray = load_module(PROJECT_ROOT / "src" / "39_build_raytrace_hypergraph_features.py", "raytrace_for_heating_solar")


def baseline_sql_path() -> Path:
    results = pd.read_csv(EPLUS_RESULTS_CSV)
    row = results[results["layout_id"].eq("L0000")].iloc[0]
    return Path(str(row["run_dir"])) / "eplusout.sql"


def datetime_from_energyplus(year: int, month: int, day: int, hour: int) -> dt.datetime:
    if hour == 24:
        return dt.datetime(year, month, day, 23, 0)
    return dt.datetime(year, month, day, hour, 0)


def is_workday(local_time: dt.datetime) -> bool:
    return local_time.weekday() < 5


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


def available_window_solar(local_time: dt.datetime) -> tuple[float, float]:
    """Return total and south-facade no-tree beam-solar window weights."""

    sun_vector, altitude, _ = ray.solar_vector_enu(local_time)
    if altitude <= MIN_ALTITUDE_DEG:
        return 0.0, 0.0
    samples = ray.window_samples_by_time(sun_vector)
    total = 0.0
    south = 0.0
    for sample in samples:
        value = float(sample.beam_weight * ray.SHGC_BY_FACADE[sample.facade])
        total += value
        if sample.facade == "South":
            south += value
    return total, south


def load_baseline_heating_hours() -> pd.DataFrame:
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
            SUM(rd.Value) AS heating_j
        FROM ReportData rd
        JOIN ReportDataDictionary rdd
          ON rd.ReportDataDictionaryIndex = rdd.ReportDataDictionaryIndex
        JOIN Time t
          ON rd.TimeIndex = t.TimeIndex
        WHERE rdd.Name = ?
        GROUP BY rd.TimeIndex
        HAVING heating_j > 0
        ORDER BY year, month, day, hour
    """
    data = pd.read_sql_query(query, con, params=(HEATING_VAR,))
    con.close()
    data["local_time"] = [
        datetime_from_energyplus(int(row.year), int(row.month), int(row.day), int(row.hour))
        for row in data.itertuples(index=False)
    ]
    data["heating_kwh"] = data["heating_j"] / 3_600_000.0
    data["altitude_deg"] = [ray.solar_vector_enu(t)[1] for t in data["local_time"]]
    data["is_workday"] = [is_workday(t) for t in data["local_time"]]
    data["occupied"] = data["local_time"].map(lambda t: OCCUPIED_START_HOUR <= t.hour <= OCCUPIED_END_HOUR)
    data["heating_month"] = data["local_time"].map(lambda t: t.month in HEATING_MONTHS)
    filtered = data[
        data["heating_month"]
        & data["is_workday"]
        & data["occupied"]
        & (data["altitude_deg"] > MIN_ALTITUDE_DEG)
    ].copy()
    solar_pairs = [available_window_solar(t) for t in filtered["local_time"]]
    filtered["available_solar_total"] = [pair[0] for pair in solar_pairs]
    filtered["available_solar_south"] = [pair[1] for pair in solar_pairs]
    filtered = filtered[filtered["available_solar_total"] > 0].copy()
    return filtered


def representative_time(month: int, hour: int) -> dt.datetime:
    if hour == 24:
        hour = 23
    return dt.datetime(2017, month, 15, hour, 0)


def add_binned_entries(entries: list[TimeEntry], data: pd.DataFrame, group_name: str, score_column: str) -> None:
    if data.empty:
        return
    work = data.copy()
    work["month"] = work["local_time"].map(lambda t: t.month)
    work["hour_bin"] = work["local_time"].map(lambda t: t.hour)
    grouped = (
        work.groupby(["month", "hour_bin"], as_index=False)
        .agg(
            hour_count=("local_time", "count"),
            heating_load_kwh=("heating_kwh", "sum"),
            available_solar_total=("available_solar_total", "sum"),
            available_solar_south=("available_solar_south", "sum"),
            score_weight=(score_column, "sum"),
        )
        .sort_values(["month", "hour_bin"])
    )
    for row in grouped.itertuples(index=False):
        rt = representative_time(int(row.month), int(row.hour_bin))
        _, altitude, _ = ray.solar_vector_enu(rt)
        if altitude <= MIN_ALTITUDE_DEG:
            continue
        entries.append(
            TimeEntry(
                time_group=group_name,
                representative_time=rt,
                hour_count=int(row.hour_count),
                heating_load_kwh=float(row.heating_load_kwh),
                available_solar_total=float(row.available_solar_total),
                available_solar_south=float(row.available_solar_south),
                score_weight=float(row.score_weight),
            )
        )


def make_time_entries() -> tuple[list[TimeEntry], pd.DataFrame]:
    hourly = load_baseline_heating_hours()
    if hourly.empty:
        return [], hourly

    heating_scale = max(float(hourly["heating_kwh"].quantile(0.95)), 1e-9)
    total_solar_scale = max(float(hourly["available_solar_total"].quantile(0.95)), 1e-9)
    south_solar_scale = max(float(hourly["available_solar_south"].quantile(0.95)), 1e-9)
    hourly["heating_norm"] = np.clip(hourly["heating_kwh"] / heating_scale, 0.0, 1.0)
    hourly["solar_total_norm"] = np.clip(hourly["available_solar_total"] / total_solar_scale, 0.0, 1.0)
    hourly["solar_south_norm"] = np.clip(hourly["available_solar_south"] / south_solar_scale, 0.0, 1.0)
    hourly["score_total"] = hourly["heating_norm"] * hourly["solar_total_norm"]
    hourly["score_south"] = hourly["heating_norm"] * hourly["solar_south_norm"]

    total_threshold_50 = float(hourly["available_solar_total"].quantile(0.50))
    total_threshold_70 = float(hourly["available_solar_total"].quantile(0.70))
    south_positive = hourly[hourly["available_solar_south"] > 0]
    south_threshold_50 = float(south_positive["available_solar_south"].quantile(0.50)) if not south_positive.empty else np.inf
    south_threshold_70 = float(south_positive["available_solar_south"].quantile(0.70)) if not south_positive.empty else np.inf

    entries: list[TimeEntry] = []
    add_binned_entries(entries, hourly, "heating_solar_all", "score_total")
    add_binned_entries(
        entries,
        hourly[hourly["available_solar_total"] >= total_threshold_50],
        "heating_solar_top50",
        "score_total",
    )
    add_binned_entries(
        entries,
        hourly[hourly["available_solar_total"] >= total_threshold_70],
        "heating_solar_top30",
        "score_total",
    )
    add_binned_entries(
        entries,
        hourly[hourly["available_solar_south"] >= south_threshold_50],
        "heating_solar_south_top50",
        "score_south",
    )
    add_binned_entries(
        entries,
        hourly[hourly["available_solar_south"] >= south_threshold_70],
        "heating_solar_south_top30",
        "score_south",
    )
    return entries, hourly


def feature_columns() -> list[str]:
    cols: list[str] = []
    for group in TIME_GROUPS:
        cols.extend(
            [
                f"heating_solar_raytrace_abs_total_{group}",
                f"heating_solar_raytrace_available_total_{group}",
                f"heating_solar_raytrace_ratio_total_{group}",
            ]
        )
        for facade in FACADES:
            f = facade.lower()
            cols.extend(
                [
                    f"heating_solar_raytrace_abs_{f}_{group}",
                    f"heating_solar_raytrace_available_{f}_{group}",
                    f"heating_solar_raytrace_ratio_{f}_{group}",
                ]
            )
        for zone_group in ZONE_GROUPS:
            cols.extend(
                [
                    f"heating_solar_raytrace_zone_abs_{zone_group}_{group}",
                    f"heating_solar_raytrace_zone_available_{zone_group}_{group}",
                    f"heating_solar_raytrace_zone_ratio_{zone_group}_{group}",
                ]
            )
    return cols


def precompute_time_geometry(entries: list[TimeEntry], candidates: list[ray.trees.Candidate]) -> dict[dt.datetime, dict[str, object]]:
    unique_times = sorted({entry.representative_time for entry in entries})
    cache: dict[dt.datetime, dict[str, object]] = {}
    for idx, local_time in enumerate(unique_times, start=1):
        sun_vector, altitude, _ = ray.solar_vector_enu(local_time)
        samples = ray.window_samples_by_time(sun_vector)
        n_samples = len(samples)
        hit_trees = np.zeros((n_samples, len(candidates)), dtype=np.int8)
        for c_idx, candidate in enumerate(candidates):
            for s_idx, sample in enumerate(samples):
                if ray.crossed_ellipse_intersections(sample.point, sun_vector, candidate) > 0:
                    hit_trees[s_idx, c_idx] = 1
        cache[local_time] = {
            "hit_trees": hit_trees,
            "beam_shgc": np.array([sample.beam_weight * ray.SHGC_BY_FACADE[sample.facade] for sample in samples], dtype=np.float64),
            "facades": np.array([sample.facade for sample in samples], dtype=object),
            "zone_groups": np.array([zone_group_from_zone(sample.zone) for sample in samples], dtype=object),
            "altitude": altitude,
        }
        if idx % 12 == 0 or idx == len(unique_times):
            print(f"Precomputed heating-solar ray geometry: {idx}/{len(unique_times)} times", flush=True)
    return cache


def build_features() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    layouts = pd.read_csv(LAYOUTS_CSV)
    candidates = ray.trees.load_candidates(CANDIDATES_CSV)
    position_ids = [candidate.position_id for candidate in candidates]
    z_matrix = layouts[[f"z_{pid}" for pid in position_ids]].to_numpy(dtype=np.float32)
    entries, hourly = make_time_entries()
    cache = precompute_time_geometry(entries, candidates)

    cols = feature_columns()
    values = {col: np.zeros(len(layouts), dtype=np.float64) for col in cols}
    for entry in entries:
        geom = cache[entry.representative_time]
        total_hit_trees = geom["hit_trees"].astype(np.float32) @ z_matrix.T
        blocked = 1.0 - np.power(entry.tree_transmittance, total_hit_trees, dtype=np.float64)
        beam_shgc = geom["beam_shgc"]
        blocked_weight = blocked * beam_shgc[:, None] * entry.score_weight
        available_weight = beam_shgc[:, None] * entry.score_weight
        group = entry.time_group

        values[f"heating_solar_raytrace_abs_total_{group}"] += blocked_weight.sum(axis=0)
        values[f"heating_solar_raytrace_available_total_{group}"] += available_weight.sum(axis=0)
        facades = geom["facades"]
        zone_groups = geom["zone_groups"]
        for facade in FACADES:
            mask = facades == facade
            if mask.any():
                f = facade.lower()
                if "south" in group and facade != "South":
                    continue
                values[f"heating_solar_raytrace_abs_{f}_{group}"] += blocked_weight[mask, :].sum(axis=0)
                values[f"heating_solar_raytrace_available_{f}_{group}"] += available_weight[mask, :].sum(axis=0)
        for zone_group in ZONE_GROUPS:
            mask = zone_groups == zone_group
            if mask.any():
                if "south" in group and zone_group != "south":
                    continue
                values[f"heating_solar_raytrace_zone_abs_{zone_group}_{group}"] += blocked_weight[mask, :].sum(axis=0)
                values[f"heating_solar_raytrace_zone_available_{zone_group}_{group}"] += available_weight[mask, :].sum(axis=0)

    for group in TIME_GROUPS:
        total_abs = values[f"heating_solar_raytrace_abs_total_{group}"]
        total_available = values[f"heating_solar_raytrace_available_total_{group}"]
        values[f"heating_solar_raytrace_ratio_total_{group}"] = np.divide(
            total_abs,
            total_available,
            out=np.zeros_like(total_abs),
            where=total_available > 0,
        )
        for facade in FACADES:
            f = facade.lower()
            abs_col = f"heating_solar_raytrace_abs_{f}_{group}"
            avail_col = f"heating_solar_raytrace_available_{f}_{group}"
            ratio_col = f"heating_solar_raytrace_ratio_{f}_{group}"
            values[ratio_col] = np.divide(
                values[abs_col],
                values[avail_col],
                out=np.zeros_like(values[abs_col]),
                where=values[avail_col] > 0,
            )
        for zone_group in ZONE_GROUPS:
            abs_col = f"heating_solar_raytrace_zone_abs_{zone_group}_{group}"
            avail_col = f"heating_solar_raytrace_zone_available_{zone_group}_{group}"
            ratio_col = f"heating_solar_raytrace_zone_ratio_{zone_group}_{group}"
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
                "score_weight": entry.score_weight,
                "tree_transmittance": entry.tree_transmittance,
            }
            for entry in entries
        ]
    )
    return feature_df, time_df, hourly


def write_report(feature_df: pd.DataFrame, time_df: pd.DataFrame, hourly: pd.DataFrame) -> None:
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    group_summary = (
        time_df.groupby("time_group", as_index=False)
        .agg(
            representative_bins=("representative_time", "count"),
            hour_count=("hour_count", "sum"),
            heating_load_kwh=("heating_load_kwh", "sum"),
            available_solar_total=("available_solar_total", "sum"),
            available_solar_south=("available_solar_south", "sum"),
            score_weight=("score_weight", "sum"),
            months=("month", lambda x: ",".join(str(v) for v in sorted(set(x)))),
        )
        .sort_values("time_group")
    )
    lines = [
        "# Heating-solar-contribution raytrace features",
        "",
        f"- Layouts summarized: {len(feature_df)}.",
        f"- Baseline heating solar hours considered before grouping: {len(hourly)}.",
        f"- Feature columns: {sum(col.startswith('heating_solar_') for col in feature_df.columns)}.",
        "- Weights are normalized baseline heating load multiplied by normalized available window solar gain.",
        "",
        "## Time-group summary",
        "",
    ]
    for row in group_summary.itertuples(index=False):
        lines.append(
            f"- {row.time_group}: {int(row.representative_bins)} bins, {int(row.hour_count)} hours, "
            f"{row.heating_load_kwh:.1f} kWh heating load, score={row.score_weight:.2f}, months={row.months}."
        )
    lines.extend(
        [
            "",
            "## Files",
            "",
            "- data/raytrace_hypergraph/layout_heating_solar_contribution_raytrace_summary.csv",
            "- data/raytrace_hypergraph/heating_solar_contribution_raytrace_time_groups.csv",
        ]
    )
    (REPORT_DIR / "heating_solar_contribution_raytrace_feature_summary.md").write_text(
        "\n".join(lines) + "\n", encoding="utf-8"
    )


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    feature_df, time_df, hourly = build_features()
    feature_path = OUT_DIR / "layout_heating_solar_contribution_raytrace_summary.csv"
    time_path = OUT_DIR / "heating_solar_contribution_raytrace_time_groups.csv"
    feature_df.to_csv(feature_path, index=False, encoding="utf-8-sig")
    time_df.to_csv(time_path, index=False, encoding="utf-8-sig")
    write_report(feature_df, time_df, hourly)
    print(f"Wrote heating-solar raytrace features: {feature_path}")
    print(f"Wrote heating-solar time groups: {time_path}")


if __name__ == "__main__":
    main()
