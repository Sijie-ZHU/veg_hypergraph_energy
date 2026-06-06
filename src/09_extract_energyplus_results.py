"""Extract building- and zone-level metrics from EnergyPlus SQL outputs.

Default input is the run manifest created by 08_run_energyplus_batch.py for the
baseline plus typical layouts.

Outputs:
- outputs/tables/eplus_results_<scope>.csv
- outputs/tables/eplus_zone_results_<scope>.csv
"""

from __future__ import annotations

import argparse
import csv
import re
import sqlite3
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
LAYOUTS_CSV = PROJECT_ROOT / "data" / "processed" / "layout_samples.csv"
TABLE_DIR = PROJECT_ROOT / "outputs" / "tables"
DEFAULT_RUN_ROOT = Path(r"E:\eplus_runs")

J_TO_KWH = 1.0 / 3_600_000.0
HOURLY_J_TO_KW = 1.0 / 3_600_000.0

COOLING_VAR = "Zone Ideal Loads Zone Total Cooling Energy"
HEATING_VAR = "Zone Ideal Loads Zone Total Heating Energy"


def read_csv_dicts(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def write_csv_dicts(path: Path, rows: list[dict[str, object]], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def clean_zone_name(key_value: str) -> str:
    return re.sub(r"\s+IDEAL\s+LOADS\s+AIR\s+SYSTEM$", "", key_value, flags=re.IGNORECASE)


def sum_energy_kwh(cur: sqlite3.Cursor, variable_name: str) -> float:
    value = cur.execute(
        """
        SELECT SUM(rd.Value)
        FROM ReportData rd
        JOIN ReportDataDictionary rdd
          ON rd.ReportDataDictionaryIndex = rdd.ReportDataDictionaryIndex
        WHERE rdd.Name = ?
        """,
        (variable_name,),
    ).fetchone()[0]
    return (value or 0.0) * J_TO_KWH


def zone_energy_kwh(cur: sqlite3.Cursor, variable_name: str) -> dict[str, float]:
    rows = cur.execute(
        """
        SELECT rdd.KeyValue, SUM(rd.Value)
        FROM ReportData rd
        JOIN ReportDataDictionary rdd
          ON rd.ReportDataDictionaryIndex = rdd.ReportDataDictionaryIndex
        WHERE rdd.Name = ?
        GROUP BY rdd.KeyValue
        """,
        (variable_name,),
    ).fetchall()
    return {clean_zone_name(key): (value or 0.0) * J_TO_KWH for key, value in rows}


def peak_hourly_load_kw(cur: sqlite3.Cursor, variable_name: str) -> tuple[float, str]:
    row = cur.execute(
        """
        SELECT
            SUM(rd.Value) AS hourly_energy_j,
            printf('%04d-%02d-%02d %02d:%02d',
                   MIN(t.Year), MIN(t.Month), MIN(t.Day), MIN(t.Hour), MIN(t.Minute)) AS timestamp
        FROM ReportData rd
        JOIN ReportDataDictionary rdd
          ON rd.ReportDataDictionaryIndex = rdd.ReportDataDictionaryIndex
        JOIN Time t
          ON rd.TimeIndex = t.TimeIndex
        WHERE rdd.Name = ?
        GROUP BY rd.TimeIndex
        ORDER BY hourly_energy_j DESC
        LIMIT 1
        """,
        (variable_name,),
    ).fetchone()
    if row is None:
        return 0.0, ""
    hourly_energy_j, timestamp = row
    return (hourly_energy_j or 0.0) * HOURLY_J_TO_KW, timestamp or ""


def count_errors_from_sql(cur: sqlite3.Cursor) -> tuple[int, int]:
    # In EnergyPlus SQL, ErrorType=0 is warning and ErrorType=1/2 are severe/fatal
    # in typical outputs. Messages with ErrorType=-1 are summary/detail lines.
    rows = cur.execute(
        """
        SELECT ErrorType, SUM(Count)
        FROM Errors
        GROUP BY ErrorType
        """
    ).fetchall()
    warnings = 0
    severe = 0
    for error_type, count in rows:
        if error_type == 0:
            warnings += int(count or 0)
        elif error_type and error_type > 0:
            severe += int(count or 0)
    return warnings, severe


def extract_one(sql_path: Path) -> tuple[dict[str, object], list[dict[str, object]]]:
    con = sqlite3.connect(sql_path)
    cur = con.cursor()

    cooling_kwh = sum_energy_kwh(cur, COOLING_VAR)
    heating_kwh = sum_energy_kwh(cur, HEATING_VAR)
    peak_cooling_kw, peak_cooling_time = peak_hourly_load_kw(cur, COOLING_VAR)
    peak_heating_kw, peak_heating_time = peak_hourly_load_kw(cur, HEATING_VAR)
    warning_count, severe_count = count_errors_from_sql(cur)

    cooling_by_zone = zone_energy_kwh(cur, COOLING_VAR)
    heating_by_zone = zone_energy_kwh(cur, HEATING_VAR)
    zone_rows: list[dict[str, object]] = []
    for zone in sorted(set(cooling_by_zone) | set(heating_by_zone)):
        c = cooling_by_zone.get(zone, 0.0)
        h = heating_by_zone.get(zone, 0.0)
        zone_rows.append(
            {
                "zone": zone,
                "zone_cooling_kwh": c,
                "zone_heating_kwh": h,
                "zone_total_hvac_kwh": c + h,
            }
        )

    con.close()
    building_row = {
        "annual_cooling_kwh": cooling_kwh,
        "annual_heating_kwh": heating_kwh,
        "annual_total_hvac_kwh": cooling_kwh + heating_kwh,
        "peak_cooling_kw": peak_cooling_kw,
        "peak_cooling_time": peak_cooling_time,
        "peak_heating_kw": peak_heating_kw,
        "peak_heating_time": peak_heating_time,
        "sql_warning_count": warning_count,
        "sql_severe_count": severe_count,
    }
    return building_row, zone_rows


def attach_baseline_deltas(rows: list[dict[str, object]]) -> None:
    baseline = next((row for row in rows if row["layout_id"] == "L0000"), None)
    if not baseline:
        return
    metrics = [
        "annual_cooling_kwh",
        "annual_heating_kwh",
        "annual_total_hvac_kwh",
        "peak_cooling_kw",
        "peak_heating_kw",
    ]
    for row in rows:
        for metric in metrics:
            value = float(row[metric])
            base = float(baseline[metric])
            row[f"{metric}_delta"] = value - base
            row[f"{metric}_pct_change"] = ((value - base) / base * 100.0) if base else 0.0


def extract_results(scope: str, run_root: Path, manifest_path: Path | None) -> tuple[Path, Path]:
    layouts = {row["layout_id"]: row for row in read_csv_dicts(LAYOUTS_CSV)}
    if manifest_path is None:
        manifest_path = TABLE_DIR / f"eplus_run_manifest_{scope}.csv"
    manifest = read_csv_dicts(manifest_path)

    building_rows: list[dict[str, object]] = []
    zone_rows_all: list[dict[str, object]] = []

    for run in sorted(manifest, key=lambda row: row["layout_id"]):
        if run.get("status") not in {"success", "skipped_success_exists"}:
            continue
        layout_id = run["layout_id"]
        layout = layouts.get(layout_id, {})
        run_dir = Path(run["run_dir"]) if run.get("run_dir") else run_root / scope / layout_id
        sql_path = run_dir / "eplusout.sql"
        if not sql_path.exists():
            continue

        building_metrics, zone_metrics = extract_one(sql_path)
        common = {
            "layout_id": layout_id,
            "layout_name": run.get("layout_name") or layout.get("layout_name", ""),
            "sample_type": run.get("sample_type") or layout.get("sample_type", ""),
            "N_tree": int(run.get("N_tree") or layout.get("N_tree") or 0),
            "run_dir": str(run_dir),
        }
        building_rows.append({**common, **building_metrics})
        for zone_row in zone_metrics:
            zone_rows_all.append({**common, **zone_row})

    attach_baseline_deltas(building_rows)

    building_fields = [
        "layout_id",
        "layout_name",
        "sample_type",
        "N_tree",
        "annual_cooling_kwh",
        "annual_cooling_kwh_delta",
        "annual_cooling_kwh_pct_change",
        "annual_heating_kwh",
        "annual_heating_kwh_delta",
        "annual_heating_kwh_pct_change",
        "annual_total_hvac_kwh",
        "annual_total_hvac_kwh_delta",
        "annual_total_hvac_kwh_pct_change",
        "peak_cooling_kw",
        "peak_cooling_kw_delta",
        "peak_cooling_kw_pct_change",
        "peak_cooling_time",
        "peak_heating_kw",
        "peak_heating_kw_delta",
        "peak_heating_kw_pct_change",
        "peak_heating_time",
        "sql_warning_count",
        "sql_severe_count",
        "run_dir",
    ]
    zone_fields = [
        "layout_id",
        "layout_name",
        "sample_type",
        "N_tree",
        "zone",
        "zone_cooling_kwh",
        "zone_heating_kwh",
        "zone_total_hvac_kwh",
        "run_dir",
    ]

    building_output = TABLE_DIR / f"eplus_results_{scope}.csv"
    zone_output = TABLE_DIR / f"eplus_zone_results_{scope}.csv"
    write_csv_dicts(building_output, building_rows, building_fields)
    write_csv_dicts(zone_output, zone_rows_all, zone_fields)
    return building_output, zone_output


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scope", default="typical")
    parser.add_argument("--run-root", type=Path, default=DEFAULT_RUN_ROOT)
    parser.add_argument("--manifest", type=Path)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    building_output, zone_output = extract_results(args.scope, args.run_root, args.manifest)
    print(f"Wrote building-level results to: {building_output}")
    print(f"Wrote zone-level results to: {zone_output}")


if __name__ == "__main__":
    main()
