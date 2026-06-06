"""Diagnose whether the current 3D tree-canopy shading model is physical.

The production tree model uses a closed faceted semi-transparent canopy body.
The first EnergyPlus batch showed an unexpected response: trees reduced solar
transmission but increased annual cooling load. This script creates a small
diagnostic set with a simpler single vertical shading plane per tree and runs
EnergyPlus in ASCII-only folders.

Outputs:
- data/diagnostic_idfs/*.idf
- outputs/tables/tree_shading_diagnostic_results.csv
- E:/eplus_runs/diagnostics/<case>/eplusout.*
"""

from __future__ import annotations

import csv
import json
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
DIAGNOSTIC_IDF_DIR = PROJECT_ROOT / "data" / "diagnostic_idfs"
OUTPUT_CSV = PROJECT_ROOT / "outputs" / "tables" / "tree_shading_diagnostic_results.csv"

ENERGYPLUS_EXE = Path(r"E:\EnergyPlusV22-1-0\energyplus.exe")
EPW_SOURCE = Path(r"E:\能耗优化\TMYx\CHN_JS_Nanjing.582380_TMYx.2009-2023.epw")
RUN_ROOT = Path(r"E:\eplus_runs\diagnostics")

TREE_SCHEDULE_NAME = "Diagnostic_Tree_Transmittance"
PERFORATED_ALL_YEAR_SCHEDULE = "Diagnostic_Tree_Block_AllYear"
PERFORATED_SHOULDER_SUMMER_SCHEDULE = "Diagnostic_Tree_Block_ShoulderSummer"
PERFORATED_SUMMER_SCHEDULE = "Diagnostic_Tree_Block_Summer"
CROWN_BOTTOM_M = 2.5
CROWN_TOP_M = 9.0
CROWN_DIAMETER_M = 6.0
CROWN_HALF_WIDTH_M = CROWN_DIAMETER_M / 2.0
PERFORATED_STRIP_COUNT = 20

J_TO_KWH = 1.0 / 3_600_000.0
HOURLY_J_TO_KW = 1.0 / 3_600_000.0

COOLING_VAR = "Zone Ideal Loads Zone Total Cooling Energy"
HEATING_VAR = "Zone Ideal Loads Zone Total Heating Energy"
WINDOW_SOLAR_VAR = "Surface Window Transmitted Solar Radiation Energy"
OUTSIDE_SOLAR_GAIN_VAR = "Surface Outside Face Solar Radiation Heat Gain Energy"
ELECTRICITY_METER = "Electricity:Facility"


@dataclass(frozen=True)
class Candidate:
    position_id: str
    facade: str
    x: float
    y: float
    z: float


@dataclass(frozen=True)
class DiagnosticCase:
    case_id: str
    label: str
    layout_id: str
    schedule_mode: str
    base_mode: str = "as_is"


def read_csv_dicts(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def write_csv_dicts(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "case_id",
        "label",
        "layout_id",
        "layout_name",
        "N_tree",
        "schedule_mode",
        "base_mode",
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
        "electricity_facility_kwh",
        "electricity_facility_kwh_delta",
        "run_dir",
        "idf_path",
    ]
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def load_candidates() -> dict[str, Candidate]:
    rows = read_csv_dicts(CANDIDATES_CSV)
    return {
        row["position_id"]: Candidate(
            position_id=row["position_id"],
            facade=row["facade"],
            x=float(row["x"]),
            y=float(row["y"]),
            z=float(row["z"]),
        )
        for row in rows
    }


def selected_candidate_ids(layout: dict[str, str], candidates: dict[str, Candidate]) -> list[str]:
    ids = []
    for position_id in sorted(candidates):
        if str(layout.get(f"z_{position_id}", "0")).strip() == "1":
            ids.append(position_id)
    return ids


def transmittance_schedule_idf(mode: str) -> str:
    if mode == "direct":
        winter = 0.60
        shoulder = 0.35
        summer = 0.15
    elif mode == "opaque":
        winter = shoulder = summer = 0.0
    elif mode == "transparent":
        winter = shoulder = summer = 1.0
    else:
        raise ValueError(f"Unknown diagnostic schedule mode: {mode}")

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


def perforated_schedule_idfs() -> list[str]:
    return [
        f"""
Schedule:Compact,
  {PERFORATED_ALL_YEAR_SCHEDULE},  !- Name
  Fraction,                        !- Schedule Type Limits Name
  Through: 12/31,
  For: AllDays,
  Until: 24:00, 0.0;
""".strip(),
        f"""
Schedule:Compact,
  {PERFORATED_SHOULDER_SUMMER_SCHEDULE},  !- Name
  Fraction,                        !- Schedule Type Limits Name
  Through: 03/31,
  For: AllDays,
  Until: 24:00, 1.0,
  Through: 10/31,
  For: AllDays,
  Until: 24:00, 0.0,
  Through: 12/31,
  For: AllDays,
  Until: 24:00, 1.0;
""".strip(),
        f"""
Schedule:Compact,
  {PERFORATED_SUMMER_SCHEDULE},    !- Name
  Fraction,                        !- Schedule Type Limits Name
  Through: 05/31,
  For: AllDays,
  Until: 24:00, 1.0,
  Through: 09/30,
  For: AllDays,
  Until: 24:00, 0.0,
  Through: 12/31,
  For: AllDays,
  Until: 24:00, 1.0;
""".strip(),
    ]


def strip_idf_objects(text: str, object_types: set[str]) -> tuple[str, dict[str, int]]:
    """Remove complete IDF objects whose type matches one of object_types."""

    kept: list[str] = []
    removed_counts = {object_type: 0 for object_type in sorted(object_types)}
    current: list[str] = []
    in_object = False

    for line in text.splitlines():
        stripped = line.strip()
        if not in_object:
            if not stripped or stripped.startswith("!"):
                kept.append(line)
                continue
            in_object = True
            current = [line]
            if stripped.endswith(";"):
                object_type = stripped.split(",", 1)[0].rstrip(";").strip()
                if object_type in object_types:
                    removed_counts[object_type] += 1
                else:
                    kept.extend(current)
                in_object = False
                current = []
            continue

        current.append(line)
        if stripped.endswith(";"):
            first = current[0].strip()
            object_type = first.split(",", 1)[0].rstrip(";").strip()
            if object_type in object_types:
                removed_counts[object_type] += 1
            else:
                kept.extend(current)
            in_object = False
            current = []

    if current:
        kept.extend(current)
    return "\n".join(kept) + "\n", removed_counts


def prepare_base_text(base_text: str, base_mode: str) -> str:
    if base_mode == "as_is":
        return base_text
    if base_mode == "no_daylighting":
        stripped, removed = strip_idf_objects(base_text, {"Daylighting:Controls", "Daylighting:ReferencePoint"})
        note = (
            "\n!- Diagnostic base modification: removed daylighting controls "
            f"({removed.get('Daylighting:Controls', 0)}) and reference points "
            f"({removed.get('Daylighting:ReferencePoint', 0)}).\n"
        )
        return stripped.rstrip() + note
    if base_mode == "no_daylighting_full_exterior":
        stripped, removed = strip_idf_objects(base_text, {"Daylighting:Controls", "Daylighting:ReferencePoint"})
        if "FullInteriorAndExterior" not in stripped:
            raise ValueError("Expected FullInteriorAndExterior solar distribution was not found.")
        stripped = stripped.replace("FullInteriorAndExterior", "FullExterior", 1)
        note = (
            "\n!- Diagnostic base modification: removed daylighting controls "
            f"({removed.get('Daylighting:Controls', 0)}) and reference points "
            f"({removed.get('Daylighting:ReferencePoint', 0)}); "
            "changed Building Solar Distribution to FullExterior.\n"
        )
        return stripped.rstrip() + note
    raise ValueError(f"Unknown diagnostic base mode: {base_mode}")


def plane_vertices(candidate: Candidate) -> list[tuple[float, float, float]]:
    """Return one vertical shading plane with normal facing the main sun side."""

    r = CROWN_HALF_WIDTH_M
    z_top = CROWN_TOP_M
    z_bottom = CROWN_BOTTOM_M

    if candidate.facade == "South":
        # Normal points toward south (-Y), so the main sun-facing side is used.
        return [
            (candidate.x - r, candidate.y, z_top),
            (candidate.x - r, candidate.y, z_bottom),
            (candidate.x + r, candidate.y, z_bottom),
            (candidate.x + r, candidate.y, z_top),
        ]
    if candidate.facade == "East":
        # Normal points toward east (+X).
        return [
            (candidate.x, candidate.y - r, z_top),
            (candidate.x, candidate.y - r, z_bottom),
            (candidate.x, candidate.y + r, z_bottom),
            (candidate.x, candidate.y + r, z_top),
        ]
    if candidate.facade == "West":
        # Normal points toward west (-X).
        return [
            (candidate.x, candidate.y - r, z_top),
            (candidate.x, candidate.y + r, z_top),
            (candidate.x, candidate.y + r, z_bottom),
            (candidate.x, candidate.y - r, z_bottom),
        ]
    raise ValueError(f"Unsupported facade for diagnostic tree plane: {candidate.facade}")


def shading_surface_idf(case_id: str, candidate: Candidate) -> str:
    vertices = plane_vertices(candidate)
    vertex_lines = []
    for i, (x, y, z) in enumerate(vertices, start=1):
        suffix = ";" if i == len(vertices) else ","
        vertex_lines.append(f"  {x:.4f}, {y:.4f}, {z:.4f}{suffix}  !- Vertex {i} X,Y,Z-coordinate")
    return "\n".join(
        [
            "Shading:Site:Detailed,",
            f"  Tree_{case_id}_{candidate.position_id},   !- Name",
            f"  {TREE_SCHEDULE_NAME},            !- Transmittance Schedule Name",
            f"  {len(vertices)},                 !- Number of Vertices",
            *vertex_lines,
        ]
    )


def strip_group(strip_index: int) -> str | None:
    # 20 strips approximate target transmittance as geometric porosity:
    # winter: 8/20 blocked -> tau=0.60
    # shoulder: 13/20 blocked -> tau=0.35
    # summer: 17/20 blocked -> tau=0.15
    all_year = {1, 4, 6, 9, 12, 14, 17, 19}
    shoulder_summer = {2, 8, 11, 15, 18}
    summer = {3, 7, 13, 16}
    if strip_index in all_year:
        return PERFORATED_ALL_YEAR_SCHEDULE
    if strip_index in shoulder_summer:
        return PERFORATED_SHOULDER_SUMMER_SCHEDULE
    if strip_index in summer:
        return PERFORATED_SUMMER_SCHEDULE
    return None


def perforated_strip_vertices(candidate: Candidate, strip_index: int) -> list[tuple[float, float, float]]:
    strip_width = CROWN_DIAMETER_M / PERFORATED_STRIP_COUNT
    start = -CROWN_HALF_WIDTH_M + strip_index * strip_width
    end = start + strip_width
    z_top = CROWN_TOP_M
    z_bottom = CROWN_BOTTOM_M

    if candidate.facade == "South":
        x0 = candidate.x + start
        x1 = candidate.x + end
        return [
            (x0, candidate.y, z_top),
            (x0, candidate.y, z_bottom),
            (x1, candidate.y, z_bottom),
            (x1, candidate.y, z_top),
        ]
    if candidate.facade == "East":
        y0 = candidate.y + start
        y1 = candidate.y + end
        return [
            (candidate.x, y0, z_top),
            (candidate.x, y0, z_bottom),
            (candidate.x, y1, z_bottom),
            (candidate.x, y1, z_top),
        ]
    if candidate.facade == "West":
        y0 = candidate.y + start
        y1 = candidate.y + end
        return [
            (candidate.x, y0, z_top),
            (candidate.x, y1, z_top),
            (candidate.x, y1, z_bottom),
            (candidate.x, y0, z_bottom),
        ]
    raise ValueError(f"Unsupported facade for diagnostic tree strip: {candidate.facade}")


def perforated_shading_surface_idfs(case_id: str, candidate: Candidate) -> list[str]:
    objects: list[str] = []
    for strip_index in range(PERFORATED_STRIP_COUNT):
        schedule_name = strip_group(strip_index)
        if schedule_name is None:
            continue
        vertices = perforated_strip_vertices(candidate, strip_index)
        vertex_lines = []
        for i, (x, y, z) in enumerate(vertices, start=1):
            suffix = ";" if i == len(vertices) else ","
            vertex_lines.append(f"  {x:.4f}, {y:.4f}, {z:.4f}{suffix}  !- Vertex {i} X,Y,Z-coordinate")
        objects.append(
            "\n".join(
                [
                    "Shading:Site:Detailed,",
                    f"  Tree_{case_id}_{candidate.position_id}_S{strip_index:02d},   !- Name",
                    f"  {schedule_name},            !- Transmittance Schedule Name",
                    f"  {len(vertices)},                 !- Number of Vertices",
                    *vertex_lines,
                ]
            )
        )
    return objects


def build_idf_text(
    base_text: str,
    case: DiagnosticCase,
    layout: dict[str, str],
    selected: list[Candidate],
) -> str:
    header = f"""

!- ================================================================
!- Diagnostic tree shading generated by src/11_diagnose_tree_shading_model.py
!- Case: {case.case_id} | {case.label}
!- Layout: {case.layout_id} | {layout['layout_name']}
!- Base mode: {case.base_mode}
!- Tree model: one vertical plane per tree; direct seasonal transmittance schedule.
!- Crown equivalent: width={CROWN_DIAMETER_M:.1f} m, z={CROWN_BOTTOM_M:.1f}-{CROWN_TOP_M:.1f} m
!- ================================================================
""".rstrip()

    if not selected:
        return base_text.rstrip() + header + "\n"

    if case.schedule_mode == "perforated":
        objects = perforated_schedule_idfs()
        for candidate in selected:
            objects.extend(perforated_shading_surface_idfs(case.case_id, candidate))
    else:
        objects = [transmittance_schedule_idf(case.schedule_mode)]
        objects.extend(shading_surface_idf(case.case_id, candidate) for candidate in selected)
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


def successful_run(run_dir: Path) -> bool:
    end_file = run_dir / "eplusout.end"
    sql_file = run_dir / "eplusout.sql"
    if not end_file.exists() or not sql_file.exists():
        return False
    return "EnergyPlus Completed Successfully" in end_file.read_text(encoding="utf-8", errors="ignore")


def run_energyplus(case: DiagnosticCase, idf_path: Path, weather_path: Path) -> tuple[str, float, Path]:
    run_dir = RUN_ROOT / f"{case.case_id}_{safe_name(case.label)}"
    run_dir.mkdir(parents=True, exist_ok=True)
    if successful_run(run_dir):
        return "skipped_success_exists", 0.0, run_dir

    local_idf = run_dir / "in.idf"
    shutil.copy2(idf_path, local_idf)
    command = [str(ENERGYPLUS_EXE), "-w", str(weather_path), "-d", str(run_dir), str(local_idf)]

    start = time.time()
    with (run_dir / "energyplus_stdout.txt").open("w", encoding="utf-8", errors="ignore") as stdout, (
        run_dir / "energyplus_stderr.txt"
    ).open("w", encoding="utf-8", errors="ignore") as stderr:
        completed = subprocess.run(
            command,
            cwd=run_dir,
            stdout=stdout,
            stderr=stderr,
            text=True,
            check=False,
        )
    runtime = round(time.time() - start, 2)
    status = "success" if completed.returncode == 0 and successful_run(run_dir) else "failed"
    metadata = {
        "case_id": case.case_id,
        "label": case.label,
        "layout_id": case.layout_id,
        "schedule_mode": case.schedule_mode,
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


def sum_meter_kwh(cur: sqlite3.Cursor, meter_name: str) -> float:
    value = cur.execute(
        """
        SELECT SUM(rd.Value)
        FROM ReportData rd
        JOIN ReportDataDictionary rdd
          ON rd.ReportDataDictionaryIndex = rdd.ReportDataDictionaryIndex
        WHERE rdd.Name = ?
        """,
        (meter_name,),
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


def extract_metrics(sql_path: Path) -> dict[str, float]:
    con = sqlite3.connect(sql_path)
    cur = con.cursor()
    cooling = sum_variable_kwh(cur, COOLING_VAR)
    heating = sum_variable_kwh(cur, HEATING_VAR)
    metrics = {
        "annual_cooling_kwh": cooling,
        "annual_heating_kwh": heating,
        "annual_total_hvac_kwh": cooling + heating,
        "peak_cooling_kw": peak_hourly_load_kw(cur, COOLING_VAR),
        "window_transmitted_solar_kwh": sum_variable_kwh(cur, WINDOW_SOLAR_VAR),
        "outside_face_solar_gain_kwh": sum_variable_kwh(cur, OUTSIDE_SOLAR_GAIN_VAR),
        "electricity_facility_kwh": sum_meter_kwh(cur, ELECTRICITY_METER),
    }
    con.close()
    return metrics


def add_baseline_deltas(rows: list[dict[str, object]]) -> None:
    baselines = {
        row["base_mode"]: row
        for row in rows
        if row["layout_id"] == "L0000"
    }
    metrics = [
        "annual_cooling_kwh",
        "annual_heating_kwh",
        "annual_total_hvac_kwh",
        "peak_cooling_kw",
        "window_transmitted_solar_kwh",
        "outside_face_solar_gain_kwh",
        "electricity_facility_kwh",
    ]
    for row in rows:
        baseline = baselines.get(str(row["base_mode"]))
        if baseline is None:
            continue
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
        DiagnosticCase("D0000", "no_tree_baseline", "L0000", "direct"),
        DiagnosticCase("D0001", "south4_plane_direct", "L0001", "direct"),
        DiagnosticCase("D0002", "south8_plane_direct", "L0002", "direct"),
        DiagnosticCase("D0003", "west4_plane_direct", "L0004", "direct"),
        DiagnosticCase("D0004", "east4_plane_direct", "L0006", "direct"),
        DiagnosticCase("D0005", "south4_plane_opaque", "L0001", "opaque"),
        DiagnosticCase("D0100", "nodaylight_no_tree_baseline", "L0000", "direct", "no_daylighting"),
        DiagnosticCase("D0101", "nodaylight_south4_plane_direct", "L0001", "direct", "no_daylighting"),
        DiagnosticCase("D0102", "nodaylight_south8_plane_direct", "L0002", "direct", "no_daylighting"),
        DiagnosticCase("D0103", "nodaylight_south4_plane_opaque", "L0001", "opaque", "no_daylighting"),
        DiagnosticCase("D0104", "nodaylight_south4_plane_transparent", "L0001", "transparent", "no_daylighting"),
        DiagnosticCase("D0201", "nodaylight_south4_perforated", "L0001", "perforated", "no_daylighting"),
        DiagnosticCase("D0202", "nodaylight_south8_perforated", "L0002", "perforated", "no_daylighting"),
        DiagnosticCase("D0400", "fullexterior_no_tree_baseline", "L0000", "direct", "no_daylighting_full_exterior"),
        DiagnosticCase("D0401", "fullexterior_south4_plane_direct", "L0001", "direct", "no_daylighting_full_exterior"),
        DiagnosticCase("D0402", "fullexterior_south4_plane_opaque", "L0001", "opaque", "no_daylighting_full_exterior"),
        DiagnosticCase("D0403", "fullexterior_south4_perforated", "L0001", "perforated", "no_daylighting_full_exterior"),
    ]

    DIAGNOSTIC_IDF_DIR.mkdir(parents=True, exist_ok=True)
    base_text = BASE_IDF.read_text(encoding="utf-8", errors="ignore")
    weather_path = prepare_weather_copy()
    rows: list[dict[str, object]] = []

    print(f"EnergyPlus: {ENERGYPLUS_EXE}")
    print(f"Weather copy: {weather_path}")
    print(f"Diagnostic run root: {RUN_ROOT}")

    for case in cases:
        layout = layouts[case.layout_id]
        selected_ids = selected_candidate_ids(layout, candidates)
        selected = [candidates[position_id] for position_id in selected_ids]
        case_base_text = prepare_base_text(base_text, case.base_mode)
        idf_text = build_idf_text(case_base_text, case, layout, selected)
        idf_path = DIAGNOSTIC_IDF_DIR / f"{case.case_id}_{case.label}.idf"
        idf_path.write_text(idf_text, encoding="utf-8")

        status, runtime, run_dir = run_energyplus(case, idf_path, weather_path)
        print(f"{case.case_id} {case.label}: {status} ({runtime} s)")
        if status not in {"success", "skipped_success_exists"}:
            rows.append(
                {
                    "case_id": case.case_id,
                    "label": case.label,
                    "layout_id": case.layout_id,
                    "layout_name": layout["layout_name"],
                    "N_tree": int(layout["N_tree"]),
                    "schedule_mode": case.schedule_mode,
                    "base_mode": case.base_mode,
                    "status": status,
                    "runtime_sec": runtime,
                    "run_dir": str(run_dir),
                    "idf_path": str(idf_path),
                }
            )
            continue

        metrics = extract_metrics(run_dir / "eplusout.sql")
        rows.append(
            {
                "case_id": case.case_id,
                "label": case.label,
                "layout_id": case.layout_id,
                "layout_name": layout["layout_name"],
                "N_tree": len(selected),
                "schedule_mode": case.schedule_mode,
                "base_mode": case.base_mode,
                "status": status,
                "runtime_sec": runtime,
                "run_dir": str(run_dir),
                "idf_path": str(idf_path),
                **metrics,
            }
        )

    successful_rows = [row for row in rows if row.get("status") in {"success", "skipped_success_exists"}]
    if any(row["case_id"] == "D0000" for row in successful_rows):
        add_baseline_deltas(successful_rows)
        by_case = {row["case_id"]: row for row in successful_rows}
        rows = [{**row, **by_case.get(row["case_id"], {})} for row in rows]

    write_csv_dicts(OUTPUT_CSV, rows)
    print(f"Wrote diagnostic results to: {OUTPUT_CSV}")


if __name__ == "__main__":
    main()
