"""Run and extract EnergyPlus results for the CoA full-method dataset."""

from __future__ import annotations

import concurrent.futures as cf
import importlib.util
import json
import shutil
import sqlite3
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_81 = PROJECT_ROOT / "src" / "81_coa_complex_applicability_demo.py"

DATA_DIR = PROJECT_ROOT / "data" / "complex_geometry" / "coa_full_method"
IDF_DIR = DATA_DIR / "simulation_idfs"
LAYOUTS_CSV = DATA_DIR / "coa_full_layout_samples.csv"
RUN_ROOT = Path(r"E:\eplus_runs\coa_full_method_geometry_band_601_orientation_patterns")
TABLE_DIR = PROJECT_ROOT / "outputs" / "tables"
RUN_MANIFEST_CSV = TABLE_DIR / "coa_full_eplus_run_manifest.csv"
RESULTS_CSV = TABLE_DIR / "coa_full_eplus_results.csv"
ZONE_RESULTS_CSV = TABLE_DIR / "coa_full_zone_eplus_results.csv"

MAX_WORKERS = 4
FORCE = False
J_TO_KWH = 1.0 / 3_600_000.0


def load_coa_module():
    spec = importlib.util.spec_from_file_location("coa_applicability_runner_base", SRC_81)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot load {SRC_81}")
    module = importlib.util.module_from_spec(spec)
    sys.modules["coa_applicability_runner_base"] = module
    spec.loader.exec_module(module)
    return module


coa = load_coa_module()


def successful_run(run_dir: Path) -> bool:
    end = run_dir / "eplusout.end"
    sql = run_dir / "eplusout.sql"
    if not end.exists() or not sql.exists():
        return False
    return "EnergyPlus Completed Successfully" in end.read_text(encoding="utf-8", errors="ignore")


def run_one(layout: dict[str, object]) -> dict[str, object]:
    layout_id = str(layout["layout_id"])
    layout_name = str(layout["layout_name"])
    source_idf = IDF_DIR / f"{layout_id}_{coa.sanitize_filename(layout_name)}.idf"
    run_dir = RUN_ROOT / f"{layout_id}_{coa.sanitize_filename(layout_name)}"
    run_dir.mkdir(parents=True, exist_ok=True)
    local_idf = run_dir / "in.idf"
    local_schedule = run_dir / coa.SOURCE_SCHEDULE.name
    weather = RUN_ROOT / "weather.epw"
    shutil.copy2(source_idf, local_idf)
    shutil.copy2(coa.SOURCE_SCHEDULE, local_schedule)

    start = time.time()
    status = "skipped_success_exists"
    return_code = 0
    if FORCE or not successful_run(run_dir):
        command = [str(coa.ENERGYPLUS_EXE), "-w", str(weather), "-d", str(run_dir), str(local_idf)]
        with (run_dir / "energyplus_stdout.txt").open("w", encoding="utf-8", errors="ignore") as stdout, (
            run_dir / "energyplus_stderr.txt"
        ).open("w", encoding="utf-8", errors="ignore") as stderr:
            completed = subprocess.run(command, cwd=run_dir, stdout=stdout, stderr=stderr, text=True, check=False)
        return_code = completed.returncode
        status = "success" if return_code == 0 and successful_run(run_dir) else "failed"
        (run_dir / "run_metadata.json").write_text(
            json.dumps(
                {
                    "layout_id": layout_id,
                    "layout_name": layout_name,
                    "N_tree": layout["N_tree"],
                    "source_idf": str(source_idf),
                    "run_dir": str(run_dir),
                    "command": command,
                    "status": status,
                    "return_code": return_code,
                },
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )
    return {
        "layout_id": layout_id,
        "layout_name": layout_name,
        "sample_type": layout["sample_type"],
        "N_tree": int(layout["N_tree"]),
        "orientation_pattern": layout.get("orientation_pattern", ""),
        "distance_pattern": layout.get("distance_pattern", ""),
        "run_dir": str(run_dir),
        "status": status,
        "return_code": return_code,
        "runtime_sec": round(time.time() - start, 2),
    }


def run_energyplus() -> pd.DataFrame:
    RUN_ROOT.mkdir(parents=True, exist_ok=True)
    weather = RUN_ROOT / "weather.epw"
    if not weather.exists() or weather.stat().st_size != coa.SOURCE_EPW.stat().st_size:
        shutil.copy2(coa.SOURCE_EPW, weather)

    layouts = pd.read_csv(LAYOUTS_CSV).to_dict(orient="records")
    rows: list[dict[str, object]] = []
    with cf.ProcessPoolExecutor(max_workers=MAX_WORKERS) as executor:
        future_map = {executor.submit(run_one, layout): layout for layout in layouts}
        for future in cf.as_completed(future_map):
            row = future.result()
            rows.append(row)
            print(f"{row['layout_id']} {row['status']} {row['runtime_sec']}s")
    df = pd.DataFrame(rows).sort_values("layout_id")
    df.to_csv(RUN_MANIFEST_CSV, index=False, encoding="utf-8-sig")
    return df


def sum_variable_kwh(cur: sqlite3.Cursor, variable_name: str) -> float:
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
    return float(value or 0.0) * J_TO_KWH


def peak_variable_kw(cur: sqlite3.Cursor, variable_name: str) -> tuple[float, str]:
    row = cur.execute(
        """
        SELECT
            SUM(rd.Value) AS hourly_energy_j,
            printf('%04d-%02d-%02d %02d:%02d', MIN(t.Year), MIN(t.Month), MIN(t.Day), MIN(t.Hour), MIN(t.Minute)) AS timestamp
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
    return float(row[0] or 0.0) * J_TO_KWH, str(row[1] or "")


def zone_energy(cur: sqlite3.Cursor, variable_name: str) -> dict[str, float]:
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
    return {str(key).replace(" IDEAL LOADS AIR SYSTEM", ""): float(value or 0.0) * J_TO_KWH for key, value in rows}


def extract_results(run_df: pd.DataFrame) -> pd.DataFrame:
    building_rows = []
    zone_rows = []
    for run in run_df.to_dict(orient="records"):
        if run["status"] not in {"success", "skipped_success_exists"}:
            continue
        sql_path = Path(str(run["run_dir"])) / "eplusout.sql"
        con = sqlite3.connect(sql_path)
        cur = con.cursor()
        cooling = sum_variable_kwh(cur, coa.COOLING_VAR)
        heating = sum_variable_kwh(cur, coa.HEATING_VAR)
        window_solar = sum_variable_kwh(cur, coa.WINDOW_SOLAR_VAR)
        peak_cooling, peak_time = peak_variable_kw(cur, coa.COOLING_VAR)
        peak_heating, heat_peak_time = peak_variable_kw(cur, coa.HEATING_VAR)
        building_rows.append(
            {
                **{k: run.get(k, "") for k in ["layout_id", "layout_name", "sample_type", "N_tree", "orientation_pattern", "distance_pattern"]},
                "annual_cooling_kwh": cooling,
                "annual_heating_kwh": heating,
                "annual_total_hvac_kwh": cooling + heating,
                "window_transmitted_solar_kwh": window_solar,
                "peak_cooling_kw": peak_cooling,
                "peak_cooling_time": peak_time,
                "peak_heating_kw": peak_heating,
                "peak_heating_time": heat_peak_time,
                "run_dir": run["run_dir"],
            }
        )
        cooling_zone = zone_energy(cur, coa.COOLING_VAR)
        heating_zone = zone_energy(cur, coa.HEATING_VAR)
        for zone in sorted(set(cooling_zone) | set(heating_zone)):
            zone_rows.append(
                {
                    "layout_id": run["layout_id"],
                    "layout_name": run["layout_name"],
                    "zone": zone,
                    "zone_cooling_kwh": cooling_zone.get(zone, 0.0),
                    "zone_heating_kwh": heating_zone.get(zone, 0.0),
                    "zone_total_hvac_kwh": cooling_zone.get(zone, 0.0) + heating_zone.get(zone, 0.0),
                }
            )
        con.close()

    df = pd.DataFrame(building_rows).sort_values("layout_id")
    baseline = df[df["layout_id"].eq("CF000")].iloc[0]
    for col in [
        "annual_cooling_kwh",
        "annual_heating_kwh",
        "annual_total_hvac_kwh",
        "window_transmitted_solar_kwh",
        "peak_cooling_kw",
        "peak_heating_kw",
    ]:
        df[f"{col}_delta"] = df[col] - float(baseline[col])
        df[f"{col}_pct_change"] = np.where(float(baseline[col]) != 0, df[f"{col}_delta"] / float(baseline[col]) * 100.0, 0.0)

    zone_df = pd.DataFrame(zone_rows)
    zone_base = zone_df[zone_df["layout_id"].eq("CF000")][["zone", "zone_cooling_kwh", "zone_heating_kwh", "zone_total_hvac_kwh"]].rename(
        columns={
            "zone_cooling_kwh": "base_zone_cooling_kwh",
            "zone_heating_kwh": "base_zone_heating_kwh",
            "zone_total_hvac_kwh": "base_zone_total_hvac_kwh",
        }
    )
    zone_df = zone_df.merge(zone_base, on="zone", how="left")
    for metric in ["zone_cooling_kwh", "zone_heating_kwh", "zone_total_hvac_kwh"]:
        base_col = f"base_{metric}"
        zone_df[f"{metric}_pct_change"] = np.where(zone_df[base_col] != 0, (zone_df[metric] - zone_df[base_col]) / zone_df[base_col] * 100.0, 0.0)

    TABLE_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(RESULTS_CSV, index=False, encoding="utf-8-sig")
    zone_df.to_csv(ZONE_RESULTS_CSV, index=False, encoding="utf-8-sig")
    return df


def main() -> None:
    run_df = run_energyplus()
    failed = run_df[run_df["status"].eq("failed")]
    if len(failed):
        raise RuntimeError(f"{len(failed)} EnergyPlus runs failed; inspect {RUN_MANIFEST_CSV}")
    results = extract_results(run_df)
    print(RUN_MANIFEST_CSV)
    print(RESULTS_CSV)
    print(ZONE_RESULTS_CSV)
    print(results[["layout_id", "layout_name", "N_tree", "annual_total_hvac_kwh_pct_change", "peak_cooling_kw_pct_change"]].head().to_string(index=False))


if __name__ == "__main__":
    main()
