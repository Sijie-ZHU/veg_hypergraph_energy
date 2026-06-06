"""Compare EnergyPlus window transmitted solar gains for canopy models.

Default comparison:
- Baseline no-tree
- L0016 single ellipse
- L0016 crossed ellipses
- L0016 18-face ellipsoid

Outputs:
- outputs/tables/peak_hour_window_solar_L0016.csv
- outputs/tables/annual_window_solar_L0016.csv
- outputs/figures/peak_hour_window_solar_L0016.png
"""

from __future__ import annotations

import csv
import importlib.util
import sqlite3
import sys
from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[1]
IDF_PATH = PROJECT_ROOT / "data" / "prototype" / "medium_office_base.idf"
TABLE_DIR = PROJECT_ROOT / "outputs" / "tables"
FIG_DIR = PROJECT_ROOT / "outputs" / "figures"

LAYOUT_ID = "L0016"
TARGET_MONTH = 7
TARGET_DAY = 31
TARGET_HOUR = 10

J_TO_KWH = 1.0 / 3_600_000.0
WINDOW_SOLAR_VAR = "Surface Window Transmitted Solar Radiation Energy"
COOLING_VAR = "Zone Ideal Loads Zone Total Cooling Energy"


@dataclass(frozen=True)
class ModelRun:
    mode: str
    label: str
    sql_path: Path


RUNS = [
    ModelRun("baseline", "No trees", Path(r"E:\eplus_runs\typical\L0000_no_tree\eplusout.sql")),
    ModelRun("single", "Single ellipse", Path(r"E:\eplus_runs\canopy_geometry_compare\single_L0016_near_only_12\eplusout.sql")),
    ModelRun("cross2", "Crossed ellipses", Path(r"E:\eplus_runs\canopy_geometry_compare\cross2_L0016_near_only_12\eplusout.sql")),
    ModelRun("face18", "18-face ellipsoid", Path(r"E:\eplus_runs\typical\L0016_near_only_12\eplusout.sql")),
]

ORIENTATIONS = ["East", "South", "West", "North"]
COLORS = {
    "baseline": "#4b5563",
    "single": "#7f8c8d",
    "cross2": "#d9902f",
    "face18": "#1f78b4",
}


def load_module(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot import module from {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


viz = load_module(PROJECT_ROOT / "src" / "04_visualize_prototype.py", "prototype_viz_peak_solar")


def window_orientation_map() -> dict[str, str]:
    objects = viz.parse_idf(IDF_PATH)
    building_surfaces, fenestration_surfaces = viz.parse_surfaces(objects)
    surface_by_name = {surface.name: surface for surface in building_surfaces}
    mapping = {}
    for window in fenestration_surfaces:
        if window.surface_type.lower() != "window":
            continue
        parent = surface_by_name.get(window.parent)
        if parent is None:
            continue
        mapping[window.name.upper()] = viz.surface_orientation_from_name(parent.name) or "Unknown"
    return mapping


def time_index_for(cur: sqlite3.Cursor) -> int:
    row = cur.execute(
        """
        SELECT TimeIndex
        FROM Time
        WHERE Month = ? AND Day = ? AND Hour = ? AND Minute = 0
        LIMIT 1
        """,
        (TARGET_MONTH, TARGET_DAY, TARGET_HOUR),
    ).fetchone()
    if row is None:
        raise ValueError(f"Could not find target time {TARGET_MONTH}/{TARGET_DAY} {TARGET_HOUR}:00")
    return int(row[0])


def sum_window_solar_by_orientation(
    cur: sqlite3.Cursor,
    orientation_by_window: dict[str, str],
    time_index: int | None = None,
) -> dict[str, float]:
    time_filter = "AND rd.TimeIndex = ?" if time_index is not None else ""
    params: tuple[object, ...] = (WINDOW_SOLAR_VAR, time_index) if time_index is not None else (WINDOW_SOLAR_VAR,)
    rows = cur.execute(
        f"""
        SELECT rdd.KeyValue, SUM(rd.Value)
        FROM ReportData rd
        JOIN ReportDataDictionary rdd
          ON rd.ReportDataDictionaryIndex = rdd.ReportDataDictionaryIndex
        WHERE rdd.Name = ?
          {time_filter}
        GROUP BY rdd.KeyValue
        """,
        params,
    ).fetchall()
    totals = {orientation: 0.0 for orientation in ORIENTATIONS}
    totals["Unknown"] = 0.0
    for key_value, value_j in rows:
        orientation = orientation_by_window.get(str(key_value).upper(), "Unknown")
        totals[orientation] = totals.get(orientation, 0.0) + (value_j or 0.0) * J_TO_KWH
    return totals


def sum_cooling_kwh(cur: sqlite3.Cursor, time_index: int | None = None) -> float:
    time_filter = "AND rd.TimeIndex = ?" if time_index is not None else ""
    params: tuple[object, ...] = (COOLING_VAR, time_index) if time_index is not None else (COOLING_VAR,)
    value = cur.execute(
        f"""
        SELECT SUM(rd.Value)
        FROM ReportData rd
        JOIN ReportDataDictionary rdd
          ON rd.ReportDataDictionaryIndex = rdd.ReportDataDictionaryIndex
        WHERE rdd.Name = ?
          {time_filter}
        """,
        params,
    ).fetchone()[0]
    return (value or 0.0) * J_TO_KWH


def extract_run(run: ModelRun, orientation_by_window: dict[str, str]) -> tuple[dict[str, object], dict[str, object]]:
    if not run.sql_path.exists():
        raise FileNotFoundError(run.sql_path)
    con = sqlite3.connect(run.sql_path)
    cur = con.cursor()
    target_time_index = time_index_for(cur)
    peak_orientation = sum_window_solar_by_orientation(cur, orientation_by_window, time_index=target_time_index)
    annual_orientation = sum_window_solar_by_orientation(cur, orientation_by_window, time_index=None)
    peak_total = sum(peak_orientation.get(orientation, 0.0) for orientation in ORIENTATIONS)
    annual_total = sum(annual_orientation.get(orientation, 0.0) for orientation in ORIENTATIONS)
    peak_cooling = sum_cooling_kwh(cur, target_time_index)
    annual_cooling = sum_cooling_kwh(cur, None)
    con.close()

    peak_row = {
        "layout_id": LAYOUT_ID if run.mode != "baseline" else "L0000",
        "mode": run.mode,
        "label": run.label,
        "time": f"2017-{TARGET_MONTH:02d}-{TARGET_DAY:02d} {TARGET_HOUR:02d}:00",
        "total_window_solar_kwh": peak_total,
        "cooling_load_kw_equiv": peak_cooling,
        "sql_path": str(run.sql_path),
    }
    annual_row = {
        "layout_id": LAYOUT_ID if run.mode != "baseline" else "L0000",
        "mode": run.mode,
        "label": run.label,
        "annual_total_window_solar_kwh": annual_total,
        "annual_cooling_kwh": annual_cooling,
        "sql_path": str(run.sql_path),
    }
    for orientation in ORIENTATIONS:
        peak_row[f"{orientation.lower()}_window_solar_kwh"] = peak_orientation.get(orientation, 0.0)
        annual_row[f"annual_{orientation.lower()}_window_solar_kwh"] = annual_orientation.get(orientation, 0.0)
    return peak_row, annual_row


def add_reductions(rows: list[dict[str, object]], total_key: str, prefix: str) -> None:
    baseline = next(row for row in rows if row["mode"] == "baseline")
    baseline_total = float(baseline[total_key])
    for row in rows:
        total = float(row[total_key])
        row[f"{prefix}_delta_kwh"] = total - baseline_total
        row[f"{prefix}_pct_change"] = ((total - baseline_total) / baseline_total * 100.0) if baseline_total else 0.0


def write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(rows[0].keys())
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def plot_peak(rows: list[dict[str, object]]) -> Path:
    labels = [str(row["label"]) for row in rows]
    x = np.arange(len(rows))

    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.0), dpi=260)

    bottom = np.zeros(len(rows))
    orientation_colors = {"East": "#56B4E9", "South": "#009E73", "West": "#E69F00", "North": "#CC79A7"}
    for orientation in ORIENTATIONS:
        values = np.array([float(row[f"{orientation.lower()}_window_solar_kwh"]) for row in rows])
        axes[0].bar(x, values, bottom=bottom, color=orientation_colors[orientation], label=orientation)
        bottom += values
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(labels, rotation=18, ha="right")
    axes[0].set_ylabel("Window transmitted solar (kWh)")
    axes[0].set_title(f"Peak hour window solar, {TARGET_MONTH:02d}-{TARGET_DAY:02d} {TARGET_HOUR:02d}:00")
    axes[0].legend(frameon=False, ncol=2, fontsize=8.4)
    axes[0].grid(axis="y", linestyle="--", linewidth=0.5, alpha=0.35)

    cooling = [float(row["cooling_load_kw_equiv"]) for row in rows]
    axes[1].bar(x, cooling, color=[COLORS[str(row["mode"])] for row in rows])
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(labels, rotation=18, ha="right")
    axes[1].set_ylabel("Hourly cooling load (kW-equivalent)")
    axes[1].set_title("Same-hour cooling load")
    axes[1].grid(axis="y", linestyle="--", linewidth=0.5, alpha=0.35)

    fig.tight_layout()
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    output = FIG_DIR / f"peak_hour_window_solar_{LAYOUT_ID}.png"
    fig.savefig(output, bbox_inches="tight")
    plt.close(fig)
    return output


def main() -> None:
    orientation_by_window = window_orientation_map()
    peak_rows = []
    annual_rows = []
    for run in RUNS:
        peak_row, annual_row = extract_run(run, orientation_by_window)
        peak_rows.append(peak_row)
        annual_rows.append(annual_row)
    add_reductions(peak_rows, "total_window_solar_kwh", "peak_window_solar")
    add_reductions(annual_rows, "annual_total_window_solar_kwh", "annual_window_solar")

    peak_path = TABLE_DIR / f"peak_hour_window_solar_{LAYOUT_ID}.csv"
    annual_path = TABLE_DIR / f"annual_window_solar_{LAYOUT_ID}.csv"
    write_csv(peak_path, peak_rows)
    write_csv(annual_path, annual_rows)
    fig_path = plot_peak(peak_rows)

    print(f"Target hour: 2017-{TARGET_MONTH:02d}-{TARGET_DAY:02d} {TARGET_HOUR:02d}:00")
    for row in peak_rows:
        print(
            f"{row['mode']}: window solar={row['total_window_solar_kwh']:.3f} kWh "
            f"({row['peak_window_solar_pct_change']:.2f}%), cooling={row['cooling_load_kw_equiv']:.3f}"
        )
    print(f"Wrote peak-hour table to: {peak_path}")
    print(f"Wrote annual table to: {annual_path}")
    print(f"Wrote figure to: {fig_path}")


if __name__ == "__main__":
    main()
