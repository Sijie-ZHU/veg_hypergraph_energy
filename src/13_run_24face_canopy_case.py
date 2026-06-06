"""Run one EnergyPlus diagnostic case with 24-face ellipsoid tree canopies.

This does not change the production simulation IDFs. It creates a separate
diagnostic IDF for one vegetation layout, runs it in an ASCII-only directory,
and compares it with a no-tree baseline under the current localized prototype.

Outputs:
- data/diagnostic_idfs/C24_*.idf
- outputs/tables/canopy_24face_case_results.csv
- E:/eplus_runs/canopy24/<case>/eplusout.*
"""

from __future__ import annotations

import csv
import json
import math
import shutil
import sqlite3
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
BASE_IDF = PROJECT_ROOT / "data" / "prototype" / "medium_office_base.idf"
CANDIDATES_CSV = PROJECT_ROOT / "data" / "processed" / "candidate_positions.csv"
LAYOUTS_CSV = PROJECT_ROOT / "data" / "processed" / "layout_samples.csv"
OUTPUT_IDF_DIR = PROJECT_ROOT / "data" / "diagnostic_idfs"
OUTPUT_CSV = PROJECT_ROOT / "outputs" / "tables" / "canopy_24face_case_results.csv"

ENERGYPLUS_EXE = Path(r"E:\EnergyPlusV22-1-0\energyplus.exe")
EPW_SOURCE = Path(r"E:\能耗优化\TMYx\CHN_JS_Nanjing.582380_TMYx.2009-2023.epw")
RUN_ROOT = Path(r"E:\eplus_runs\canopy24")

TREE_SCHEDULE_NAME = "Diagnostic_24Face_Tree_Transmittance"
TREE_HEIGHT_M = 9.0
CROWN_BOTTOM_M = 2.5
CROWN_DIAMETER_M = 6.0
AZIMUTH_SEGMENTS = 8
POLAR_ANGLES = [0.0, math.pi / 3.0, 2.0 * math.pi / 3.0, math.pi]
TARGET_TRANSMITTANCE = {
    "summer": 0.15,
    "shoulder": 0.35,
    "winter": 0.60,
}

J_TO_KWH = 1.0 / 3_600_000.0
HOURLY_J_TO_KW = 1.0 / 3_600_000.0

COOLING_VAR = "Zone Ideal Loads Zone Total Cooling Energy"
HEATING_VAR = "Zone Ideal Loads Zone Total Heating Energy"
WINDOW_SOLAR_VAR = "Surface Window Transmitted Solar Radiation Energy"
OUTSIDE_SOLAR_GAIN_VAR = "Surface Outside Face Solar Radiation Heat Gain Energy"


@dataclass(frozen=True)
class Candidate:
    position_id: str
    facade: str
    x: float
    y: float
    z: float


@dataclass(frozen=True)
class Case:
    case_id: str
    layout_id: str
    label: str


def read_csv_dicts(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def write_csv_dicts(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "case_id",
        "layout_id",
        "layout_name",
        "label",
        "N_tree",
        "tree_position_ids",
        "tree_faces_per_tree",
        "tree_shading_surface_count",
        "status",
        "runtime_sec",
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
        "window_transmitted_solar_kwh",
        "window_transmitted_solar_kwh_delta",
        "outside_face_solar_gain_kwh",
        "outside_face_solar_gain_kwh_delta",
        "sql_warning_count",
        "sql_severe_count",
        "idf_path",
        "run_dir",
    ]
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def load_candidates() -> dict[str, Candidate]:
    return {
        row["position_id"]: Candidate(
            position_id=row["position_id"],
            facade=row["facade"],
            x=float(row["x"]),
            y=float(row["y"]),
            z=float(row["z"]),
        )
        for row in read_csv_dicts(CANDIDATES_CSV)
    }


def selected_candidate_ids(layout: dict[str, str], candidates: dict[str, Candidate]) -> list[str]:
    return [
        position_id
        for position_id in sorted(candidates)
        if str(layout.get(f"z_{position_id}", "0")).strip() == "1"
    ]


def per_face_transmittance(target: float) -> float:
    return math.sqrt(target)


def transmittance_schedule_idf() -> str:
    winter = per_face_transmittance(TARGET_TRANSMITTANCE["winter"])
    shoulder = per_face_transmittance(TARGET_TRANSMITTANCE["shoulder"])
    summer = per_face_transmittance(TARGET_TRANSMITTANCE["summer"])
    return f"""
Schedule:Compact,
  {TREE_SCHEDULE_NAME},            !- Name
  Fraction,                        !- Schedule Type Limits Name
  Through: 03/31,
  For: AllDays,
  Until: 24:00, {winter:.6f},
  Through: 05/31,
  For: AllDays,
  Until: 24:00, {shoulder:.6f},
  Through: 09/30,
  For: AllDays,
  Until: 24:00, {summer:.6f},
  Through: 10/31,
  For: AllDays,
  Until: 24:00, {shoulder:.6f},
  Through: 12/31,
  For: AllDays,
  Until: 24:00, {winter:.6f};
""".strip()


def canopy_ring_points(candidate: Candidate, polar_angle: float) -> list[tuple[float, float, float]]:
    horizontal_radius = CROWN_DIAMETER_M / 2.0
    vertical_radius = (TREE_HEIGHT_M - CROWN_BOTTOM_M) / 2.0
    center_z = (TREE_HEIGHT_M + CROWN_BOTTOM_M) / 2.0
    max_discrete_sin = max(math.sin(angle) for angle in POLAR_ANGLES)
    ring_radius = horizontal_radius * math.sin(polar_angle) / max_discrete_sin
    z = center_z + vertical_radius * math.cos(polar_angle)
    points = []
    for i in range(AZIMUTH_SEGMENTS):
        azimuth = 2.0 * math.pi * i / AZIMUTH_SEGMENTS
        points.append((candidate.x + ring_radius * math.cos(azimuth), candidate.y + ring_radius * math.sin(azimuth), z))
    return points


def canopy_faces(candidate: Candidate) -> list[list[tuple[float, float, float]]]:
    rings = [canopy_ring_points(candidate, angle) for angle in POLAR_ANGLES]
    faces: list[list[tuple[float, float, float]]] = []
    for ring_index in range(len(rings) - 1):
        upper = rings[ring_index]
        lower = rings[ring_index + 1]
        for i in range(AZIMUTH_SEGMENTS):
            j = (i + 1) % AZIMUTH_SEGMENTS
            if ring_index == 0:
                faces.append([upper[i], lower[i], lower[j]])
            elif ring_index == len(rings) - 2:
                faces.append([upper[i], upper[j], lower[j]])
            else:
                faces.append([upper[i], upper[j], lower[j], lower[i]])
    return faces


def shading_surface_idf(case_id: str, candidate: Candidate, face_index: int, vertices: list[tuple[float, float, float]]) -> str:
    vertex_lines = []
    for i, (x, y, z) in enumerate(vertices, start=1):
        suffix = ";" if i == len(vertices) else ","
        vertex_lines.append(f"  {x:.4f}, {y:.4f}, {z:.4f}{suffix}  !- Vertex {i} X,Y,Z-coordinate")
    return "\n".join(
        [
            "Shading:Site:Detailed,",
            f"  Tree_{case_id}_{candidate.position_id}_F{face_index:02d},   !- Name",
            f"  {TREE_SCHEDULE_NAME},            !- Transmittance Schedule Name",
            f"  {len(vertices)},                 !- Number of Vertices",
            *vertex_lines,
        ]
    )


def build_idf_text(base_text: str, case: Case, layout: dict[str, str], selected: list[Candidate]) -> str:
    header = f"""

!- ================================================================
!- 24-face ellipsoid tree-canopy diagnostic IDF
!- Case: {case.case_id} | {case.label}
!- Layout: {case.layout_id} | {layout['layout_name']}
!- Tree module: height={TREE_HEIGHT_M:.1f} m, crown bottom={CROWN_BOTTOM_M:.1f} m,
!- crown diameter={CROWN_DIAMETER_M:.1f} m, {len(canopy_faces(selected[0])) if selected else 0} faces/tree
!- Per-face transmittance=sqrt(target), target seasonal transmittance=0.15/0.35/0.60.
!- ================================================================
""".rstrip()
    if not selected:
        return base_text.rstrip() + header + "\n"

    objects = [transmittance_schedule_idf()]
    for candidate in selected:
        for face_index, vertices in enumerate(canopy_faces(candidate), start=1):
            objects.append(shading_surface_idf(case.case_id, candidate, face_index, vertices))
    return base_text.rstrip() + header + "\n\n" + "\n\n".join(objects) + "\n"


def safe_name(text: str) -> str:
    return "".join(c if c.isalnum() or c in "-_." else "_" for c in text).strip("_")


def prepare_weather_copy() -> Path:
    weather_dir = RUN_ROOT / "_weather"
    weather_dir.mkdir(parents=True, exist_ok=True)
    weather_path = weather_dir / safe_name(EPW_SOURCE.name)
    if not weather_path.exists() or weather_path.stat().st_size != EPW_SOURCE.stat().st_size:
        shutil.copy2(EPW_SOURCE, weather_path)
    return weather_path


def run_energyplus(case: Case, idf_path: Path, weather_path: Path) -> tuple[str, float, Path]:
    run_dir = RUN_ROOT / f"{case.case_id}_{safe_name(case.label)}"
    run_dir.mkdir(parents=True, exist_ok=True)
    local_idf = run_dir / "in.idf"
    shutil.copy2(idf_path, local_idf)
    command = [str(ENERGYPLUS_EXE), "-w", str(weather_path), "-d", str(run_dir), str(local_idf)]
    start = time.time()
    with (run_dir / "energyplus_stdout.txt").open("w", encoding="utf-8", errors="ignore") as stdout, (
        run_dir / "energyplus_stderr.txt"
    ).open("w", encoding="utf-8", errors="ignore") as stderr:
        completed = subprocess.run(command, cwd=run_dir, stdout=stdout, stderr=stderr, text=True, check=False)
    runtime = round(time.time() - start, 2)
    end_file = run_dir / "eplusout.end"
    success = end_file.exists() and "EnergyPlus Completed Successfully" in end_file.read_text(encoding="utf-8", errors="ignore")
    status = "success" if completed.returncode == 0 and success else "failed"
    metadata = {
        "case_id": case.case_id,
        "layout_id": case.layout_id,
        "label": case.label,
        "idf_path": str(idf_path),
        "weather_path": str(weather_path),
        "run_dir": str(run_dir),
        "command": command,
        "status": status,
        "return_code": completed.returncode,
        "runtime_sec": runtime,
    }
    (run_dir / "run_metadata.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
    return status, runtime, run_dir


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
    return (value or 0.0) * J_TO_KWH


def peak_hourly_load_kw(cur: sqlite3.Cursor, variable_name: str) -> float:
    row = cur.execute(
        """
        SELECT SUM(rd.Value) AS hourly_energy_j
        FROM ReportData rd
        JOIN ReportDataDictionary rdd
          ON rd.ReportDataDictionaryIndex = rdd.ReportDataDictionaryIndex
        WHERE rdd.Name = ?
        GROUP BY rd.TimeIndex
        ORDER BY hourly_energy_j DESC
        LIMIT 1
        """,
        (variable_name,),
    ).fetchone()
    return ((row[0] if row else 0.0) or 0.0) * HOURLY_J_TO_KW


def count_errors(cur: sqlite3.Cursor) -> tuple[int, int]:
    rows = cur.execute("SELECT ErrorType, SUM(Count) FROM Errors GROUP BY ErrorType").fetchall()
    warnings = 0
    severe = 0
    for error_type, count in rows:
        if error_type == 0:
            warnings += int(count or 0)
        elif error_type and error_type > 0:
            severe += int(count or 0)
    return warnings, severe


def extract_metrics(sql_path: Path) -> dict[str, float | int]:
    con = sqlite3.connect(sql_path)
    cur = con.cursor()
    cooling = sum_variable_kwh(cur, COOLING_VAR)
    heating = sum_variable_kwh(cur, HEATING_VAR)
    warnings, severe = count_errors(cur)
    metrics: dict[str, float | int] = {
        "annual_cooling_kwh": cooling,
        "annual_heating_kwh": heating,
        "annual_total_hvac_kwh": cooling + heating,
        "peak_cooling_kw": peak_hourly_load_kw(cur, COOLING_VAR),
        "window_transmitted_solar_kwh": sum_variable_kwh(cur, WINDOW_SOLAR_VAR),
        "outside_face_solar_gain_kwh": sum_variable_kwh(cur, OUTSIDE_SOLAR_GAIN_VAR),
        "sql_warning_count": warnings,
        "sql_severe_count": severe,
    }
    con.close()
    return metrics


def add_baseline_deltas(rows: list[dict[str, object]]) -> None:
    baseline = next(row for row in rows if row["case_id"] == "C2400")
    metrics = [
        "annual_cooling_kwh",
        "annual_heating_kwh",
        "annual_total_hvac_kwh",
        "peak_cooling_kw",
        "window_transmitted_solar_kwh",
        "outside_face_solar_gain_kwh",
    ]
    for row in rows:
        for metric in metrics:
            value = float(row[metric])
            base = float(baseline[metric])
            row[f"{metric}_delta"] = value - base
            if metric in {"annual_cooling_kwh", "annual_heating_kwh", "annual_total_hvac_kwh", "peak_cooling_kw"}:
                row[f"{metric}_pct_change"] = ((value - base) / base * 100.0) if base else 0.0


def main() -> None:
    if not ENERGYPLUS_EXE.exists():
        raise FileNotFoundError(f"EnergyPlus executable not found: {ENERGYPLUS_EXE}")
    if not EPW_SOURCE.exists():
        raise FileNotFoundError(f"EPW file not found: {EPW_SOURCE}")
    if not BASE_IDF.exists():
        raise FileNotFoundError(f"Base IDF not found: {BASE_IDF}")

    candidates = load_candidates()
    layouts = {row["layout_id"]: row for row in read_csv_dicts(LAYOUTS_CSV)}
    cases = [
        Case("C2400", "L0000", "no_tree_baseline"),
        Case("C2401", "L0001", "south_near_row_4_24face"),
    ]

    OUTPUT_IDF_DIR.mkdir(parents=True, exist_ok=True)
    base_text = BASE_IDF.read_text(encoding="utf-8", errors="ignore")
    weather_path = prepare_weather_copy()
    rows: list[dict[str, object]] = []

    print(f"EnergyPlus: {ENERGYPLUS_EXE}")
    print(f"Weather copy: {weather_path}")
    print(f"Run root: {RUN_ROOT}")

    for case in cases:
        layout = layouts[case.layout_id]
        selected_ids = selected_candidate_ids(layout, candidates)
        selected = [candidates[position_id] for position_id in selected_ids]
        idf_text = build_idf_text(base_text, case, layout, selected)
        idf_path = OUTPUT_IDF_DIR / f"{case.case_id}_{case.label}.idf"
        idf_path.write_text(idf_text, encoding="utf-8")

        status, runtime, run_dir = run_energyplus(case, idf_path, weather_path)
        print(f"{case.case_id} {case.label}: {status} ({runtime} s)")
        row: dict[str, object] = {
            "case_id": case.case_id,
            "layout_id": case.layout_id,
            "layout_name": layout["layout_name"],
            "label": case.label,
            "N_tree": len(selected),
            "tree_position_ids": " ".join(selected_ids),
            "tree_faces_per_tree": len(canopy_faces(selected[0])) if selected else 0,
            "tree_shading_surface_count": len(selected) * (len(canopy_faces(selected[0])) if selected else 0),
            "status": status,
            "runtime_sec": runtime,
            "idf_path": str(idf_path),
            "run_dir": str(run_dir),
        }
        if status == "success":
            row.update(extract_metrics(run_dir / "eplusout.sql"))
        rows.append(row)

    if all(row.get("status") == "success" for row in rows):
        add_baseline_deltas(rows)
    write_csv_dicts(OUTPUT_CSV, rows)
    print(f"Wrote results to: {OUTPUT_CSV}")


if __name__ == "__main__":
    main()
