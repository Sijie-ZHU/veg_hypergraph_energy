"""Compare tree-canopy geometry simplifications on selected typical layouts.

The production model now uses crossed two-ellipse canopies. This script keeps
single-ellipse, crossed two-ellipse, and faceted-ellipsoid variants available
for sensitivity tests and historical result comparisons.

Outputs:
- data/comparison_idfs/tree_geometry/*.idf
- outputs/tables/canopy_geometry_comparison_manifest.csv
- outputs/tables/canopy_geometry_comparison_results.csv
- outputs/figures/canopy_geometry_comparison.png
"""

from __future__ import annotations

import csv
import importlib.util
import json
import math
import shutil
import sqlite3
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[1]
BASE_IDF = PROJECT_ROOT / "data" / "prototype" / "medium_office_base.idf"
CANDIDATES_CSV = PROJECT_ROOT / "data" / "processed" / "candidate_positions.csv"
LAYOUTS_CSV = PROJECT_ROOT / "data" / "processed" / "layout_samples.csv"
TYPICAL_RESULTS_CSV = PROJECT_ROOT / "outputs" / "tables" / "eplus_results_typical.csv"
FACE24_REFERENCE_CSV = PROJECT_ROOT / "outputs" / "tables" / "canopy_geometry_comparison_results_face24_reference.csv"
PRE48_REFERENCE_CSV = PROJECT_ROOT / "outputs" / "tables" / "canopy_geometry_comparison_results_pre48_reference.csv"
OUTPUT_IDF_DIR = PROJECT_ROOT / "data" / "comparison_idfs" / "tree_geometry"
TABLE_DIR = PROJECT_ROOT / "outputs" / "tables"
FIG_DIR = PROJECT_ROOT / "outputs" / "figures"

ENERGYPLUS_EXE = Path(r"E:\EnergyPlusV22-1-0\energyplus.exe")
EPW = Path(r"E:\能耗优化\TMYx\CHN_JS_Nanjing.582380_TMYx.2009-2023.epw")
RUN_ROOT = Path(r"E:\eplus_runs\canopy_geometry_compare")
EPW = PROJECT_ROOT.parent / "TMYx" / "CHN_JS_Nanjing.582380_TMYx.2009-2023.epw"
WEATHER_CACHE_DIR = Path(r"E:\eplus_runs\_weather")

TARGET_LAYOUT_IDS = ["L0001", "L0010", "L0016", "L0032"]
MODES_TO_RUN = ["face48"]

TREE_SCHEDULE_NAME_PREFIX = "Deciduous_Tree_Transmittance"
TREE_HEIGHT_M = 9.0
CROWN_BOTTOM_M = 2.5
CROWN_DIAMETER_M = 6.0
ELLIPSE_SEGMENTS = 16
TARGET_TRANSMITTANCE = {
    "summer": 0.15,
    "shoulder": 0.35,
    "winter": 0.60,
}

J_TO_KWH = 1.0 / 3_600_000.0
HOURLY_J_TO_KW = 1.0 / 3_600_000.0
COOLING_VAR = "Zone Ideal Loads Zone Total Cooling Energy"
HEATING_VAR = "Zone Ideal Loads Zone Total Heating Energy"


def load_module(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot import module from {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


trees = load_module(PROJECT_ROOT / "src" / "05_generate_tree_shading_idfs.py", "tree_shading_compare")


@dataclass(frozen=True)
class CaseRun:
    mode: str
    layout_id: str
    layout_name: str
    n_tree: int
    idf_path: Path
    run_dir: Path


def read_csv_dicts(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def write_csv_dicts(path: Path, rows: list[dict[str, object]], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def selected_candidate_ids(layout: dict[str, str], candidates: list[trees.Candidate]) -> list[str]:
    return [
        candidate.position_id
        for candidate in candidates
        if str(layout.get(f"z_{candidate.position_id}", "0")).strip() == "1"
    ]


def per_face_transmittance(mode: str, target: float) -> float:
    if mode == "single":
        return target
    if mode in {"cross2", "face18", "face24", "face48"}:
        return math.sqrt(target)
    raise ValueError(f"Unsupported canopy mode: {mode}")


def tree_transmittance_schedule_idf(mode: str) -> tuple[str, str]:
    schedule_name = f"{TREE_SCHEDULE_NAME_PREFIX}_{mode}"
    winter = per_face_transmittance(mode, TARGET_TRANSMITTANCE["winter"])
    shoulder = per_face_transmittance(mode, TARGET_TRANSMITTANCE["shoulder"])
    summer = per_face_transmittance(mode, TARGET_TRANSMITTANCE["summer"])
    return schedule_name, f"""
Schedule:Compact,
  {schedule_name},                 !- Name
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


def ellipse_plane_face(candidate: trees.Candidate, orientation: str) -> list[tuple[float, float, float]]:
    horizontal_radius = CROWN_DIAMETER_M / 2.0
    vertical_radius = (TREE_HEIGHT_M - CROWN_BOTTOM_M) / 2.0
    center_z = (TREE_HEIGHT_M + CROWN_BOTTOM_M) / 2.0
    vertices = []
    for i in range(ELLIPSE_SEGMENTS):
        angle = 2.0 * math.pi * i / ELLIPSE_SEGMENTS
        horizontal_offset = horizontal_radius * math.cos(angle)
        z = center_z + vertical_radius * math.sin(angle)
        if orientation == "east_west":
            vertices.append((candidate.x + horizontal_offset, candidate.y, z))
        elif orientation == "north_south":
            vertices.append((candidate.x, candidate.y + horizontal_offset, z))
        else:
            raise ValueError(f"Unsupported ellipse-plane orientation: {orientation}")
    return vertices


def single_plane_faces(candidate: trees.Candidate) -> list[list[tuple[float, float, float]]]:
    if candidate.facade == "South":
        return [ellipse_plane_face(candidate, "east_west")]
    return [ellipse_plane_face(candidate, "north_south")]


def crossed_two_plane_faces(candidate: trees.Candidate) -> list[list[tuple[float, float, float]]]:
    return [
        ellipse_plane_face(candidate, "east_west"),
        ellipse_plane_face(candidate, "north_south"),
    ]


def faceted_ellipsoid_faces(
    candidate: trees.Candidate,
    azimuth_segments: int,
    polar_angles: list[float] | None = None,
) -> list[list[tuple[float, float, float]]]:
    if polar_angles is None:
        polar_angles = [0.0, math.pi / 3.0, 2.0 * math.pi / 3.0, math.pi]
    max_discrete_sin = max(math.sin(angle) for angle in polar_angles)
    horizontal_radius = CROWN_DIAMETER_M / 2.0
    vertical_radius = (TREE_HEIGHT_M - CROWN_BOTTOM_M) / 2.0
    center_z = (TREE_HEIGHT_M + CROWN_BOTTOM_M) / 2.0

    rings = []
    for polar_angle in polar_angles:
        ring_radius = horizontal_radius * math.sin(polar_angle) / max_discrete_sin
        z = center_z + vertical_radius * math.cos(polar_angle)
        ring = []
        for i in range(azimuth_segments):
            azimuth = 2.0 * math.pi * i / azimuth_segments
            ring.append((candidate.x + ring_radius * math.cos(azimuth), candidate.y + ring_radius * math.sin(azimuth), z))
        rings.append(ring)

    faces = []
    for ring_index in range(len(rings) - 1):
        upper = rings[ring_index]
        lower = rings[ring_index + 1]
        for i in range(azimuth_segments):
            j = (i + 1) % azimuth_segments
            if ring_index == 0:
                faces.append([upper[i], lower[i], lower[j]])
            elif ring_index == len(rings) - 2:
                faces.append([upper[i], upper[j], lower[j]])
            else:
                faces.append([upper[i], upper[j], lower[j], lower[i]])
    return faces


def canopy_faces(mode: str, candidate: trees.Candidate) -> list[list[tuple[float, float, float]]]:
    if mode == "single":
        return single_plane_faces(candidate)
    if mode == "cross2":
        return crossed_two_plane_faces(candidate)
    if mode == "face18":
        return faceted_ellipsoid_faces(candidate, azimuth_segments=6)
    if mode == "face24":
        return faceted_ellipsoid_faces(candidate, azimuth_segments=8)
    if mode == "face48":
        return faceted_ellipsoid_faces(
            candidate,
            azimuth_segments=12,
            polar_angles=[0.0, math.pi / 4.0, math.pi / 2.0, 3.0 * math.pi / 4.0, math.pi],
        )
    raise ValueError(f"Unsupported canopy mode: {mode}")


def shading_surface_idf(
    mode: str,
    layout_id: str,
    candidate: trees.Candidate,
    face_index: int,
    vertices: list[tuple[float, float, float]],
    schedule_name: str,
) -> str:
    name = f"Tree_{mode}_{layout_id}_{candidate.position_id}_F{face_index:02d}"
    vertex_lines = []
    for i, (x, y, z) in enumerate(vertices, start=1):
        suffix = ";" if i == len(vertices) else ","
        vertex_lines.append(f"  {x:.4f}, {y:.4f}, {z:.4f}{suffix}  !- Vertex {i} X,Y,Z-coordinate")
    return "\n".join(
        [
            "Shading:Site:Detailed,",
            f"  {name},                        !- Name",
            f"  {schedule_name},                !- Transmittance Schedule Name",
            f"  {len(vertices)},                !- Number of Vertices",
            *vertex_lines,
        ]
    )


def append_tree_shading(base_text: str, mode: str, layout: dict[str, str], selected: list[trees.Candidate]) -> str:
    schedule_name, schedule_idf = tree_transmittance_schedule_idf(mode)
    summer = per_face_transmittance(mode, TARGET_TRANSMITTANCE["summer"])
    shoulder = per_face_transmittance(mode, TARGET_TRANSMITTANCE["shoulder"])
    winter = per_face_transmittance(mode, TARGET_TRANSMITTANCE["winter"])
    header = f"""

!- ================================================================
!- Tree geometry comparison generated by src/16_compare_tree_geometry_cases.py
!- Layout: {layout['layout_id']} | {layout['layout_name']}
!- Mode: {mode}
!- Target seasonal canopy transmittance=0.15/0.35/0.60.
!- Per-surface transmittance summer/shoulder/winter={summer:.6f}/{shoulder:.6f}/{winter:.6f}.
!- ================================================================
""".rstrip()
    if not selected:
        return base_text.rstrip() + header + "\n"
    objects = [schedule_idf]
    for candidate in selected:
        for face_index, vertices in enumerate(canopy_faces(mode, candidate), start=1):
            objects.append(shading_surface_idf(mode, layout["layout_id"], candidate, face_index, vertices, schedule_name))
    return base_text.rstrip() + header + "\n\n" + "\n\n".join(objects) + "\n"


def prepare_cases() -> list[CaseRun]:
    if not BASE_IDF.exists():
        raise FileNotFoundError(BASE_IDF)
    candidates = trees.load_candidates(CANDIDATES_CSV)
    candidate_by_id = {candidate.position_id: candidate for candidate in candidates}
    layouts = {row["layout_id"]: row for row in read_csv_dicts(LAYOUTS_CSV)}
    base_text = BASE_IDF.read_text(encoding="utf-8", errors="ignore")

    OUTPUT_IDF_DIR.mkdir(parents=True, exist_ok=True)
    for old_idf in OUTPUT_IDF_DIR.glob("*.idf"):
        old_idf.unlink()

    cases: list[CaseRun] = []
    for mode in MODES_TO_RUN:
        for layout_id in TARGET_LAYOUT_IDS:
            layout = layouts[layout_id]
            selected_ids = selected_candidate_ids(layout, candidates)
            selected = [candidate_by_id[position_id] for position_id in selected_ids]
            idf_text = append_tree_shading(base_text, mode, layout, selected)
            idf_path = OUTPUT_IDF_DIR / f"{mode}_{layout_id}_{layout['layout_name']}.idf"
            idf_path.write_text(idf_text, encoding="utf-8")
            cases.append(
                CaseRun(
                    mode=mode,
                    layout_id=layout_id,
                    layout_name=layout["layout_name"],
                    n_tree=len(selected),
                    idf_path=idf_path,
                    run_dir=RUN_ROOT / f"{mode}_{layout_id}_{layout['layout_name']}",
                )
            )
    return cases


def is_successful_run(run_dir: Path) -> bool:
    end_file = run_dir / "eplusout.end"
    sql_file = run_dir / "eplusout.sql"
    if not end_file.exists() or not sql_file.exists():
        return False
    text = end_file.read_text(encoding="utf-8", errors="ignore")
    return "EnergyPlus Completed Successfully" in text


def run_one(case: CaseRun) -> dict[str, object]:
    start = time.time()
    case.run_dir.mkdir(parents=True, exist_ok=True)
    local_idf = case.run_dir / "in.idf"
    shutil.copy2(case.idf_path, local_idf)
    command = [
        str(ENERGYPLUS_EXE),
        "-w",
        str(prepare_weather()),
        "-d",
        str(case.run_dir),
        str(local_idf),
    ]
    with (case.run_dir / "energyplus_stdout.txt").open("w", encoding="utf-8", errors="ignore") as stdout, (
        case.run_dir / "energyplus_stderr.txt"
    ).open("w", encoding="utf-8", errors="ignore") as stderr:
        completed = subprocess.run(
            command,
            cwd=case.run_dir,
            stdout=stdout,
            stderr=stderr,
            text=True,
            check=False,
        )
    local_idf.unlink(missing_ok=True)
    status = "success" if completed.returncode == 0 and is_successful_run(case.run_dir) else "failed"
    row = {
        "mode": case.mode,
        "layout_id": case.layout_id,
        "layout_name": case.layout_name,
        "N_tree": case.n_tree,
        "idf_path": str(case.idf_path),
        "run_dir": str(case.run_dir),
        "status": status,
        "return_code": completed.returncode,
        "runtime_sec": round(time.time() - start, 2),
    }
    (case.run_dir / "run_metadata.json").write_text(json.dumps(row, indent=2), encoding="utf-8")
    return row


def prepare_weather() -> Path:
    WEATHER_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    target = WEATHER_CACHE_DIR / EPW.name
    if not target.exists() or target.stat().st_size != EPW.stat().st_size:
        shutil.copy2(EPW, target)
    return target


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
    if row is None:
        return 0.0
    return (row[0] or 0.0) * HOURLY_J_TO_KW


def extract_sql(sql_path: Path) -> dict[str, float]:
    con = sqlite3.connect(sql_path)
    cur = con.cursor()
    cooling = sum_energy_kwh(cur, COOLING_VAR)
    heating = sum_energy_kwh(cur, HEATING_VAR)
    peak_cooling = peak_hourly_load_kw(cur, COOLING_VAR)
    con.close()
    return {
        "annual_cooling_kwh": cooling,
        "annual_heating_kwh": heating,
        "annual_total_hvac_kwh": cooling + heating,
        "peak_cooling_kw": peak_cooling,
    }


def build_results(manifest_rows: list[dict[str, object]]) -> list[dict[str, object]]:
    typical_rows = read_csv_dicts(TYPICAL_RESULTS_CSV)
    typical_by_id = {row["layout_id"]: row for row in typical_rows}
    baseline = typical_by_id["L0000"]
    baseline_values = {
        "annual_cooling_kwh": float(baseline["annual_cooling_kwh"]),
        "annual_heating_kwh": float(baseline["annual_heating_kwh"]),
        "annual_total_hvac_kwh": float(baseline["annual_total_hvac_kwh"]),
        "peak_cooling_kw": float(baseline["peak_cooling_kw"]),
    }

    rows: list[dict[str, object]] = []
    for run in manifest_rows:
        if run["status"] != "success":
            continue
        metrics = extract_sql(Path(str(run["run_dir"])) / "eplusout.sql")
        rows.append({**run, **metrics})

    existing_keys = {(str(row["layout_id"]), str(row["mode"])) for row in rows}
    if PRE48_REFERENCE_CSV.exists():
        for reference in read_csv_dicts(PRE48_REFERENCE_CSV):
            key = (reference.get("layout_id", ""), reference.get("mode", ""))
            if key[0] not in TARGET_LAYOUT_IDS or key in existing_keys or key[1] == "face18":
                continue
            rows.append(
                {
                    "mode": reference["mode"],
                    "layout_id": reference["layout_id"],
                    "layout_name": reference["layout_name"],
                    "N_tree": int(float(reference["N_tree"])),
                    "idf_path": reference.get("idf_path", ""),
                    "run_dir": reference.get("run_dir", ""),
                    "status": f"existing_{reference['mode']}_result",
                    "return_code": 0,
                    "runtime_sec": reference.get("runtime_sec", ""),
                    "annual_cooling_kwh": float(reference["annual_cooling_kwh"]),
                    "annual_heating_kwh": float(reference["annual_heating_kwh"]),
                    "annual_total_hvac_kwh": float(reference["annual_total_hvac_kwh"]),
                    "peak_cooling_kw": float(reference["peak_cooling_kw"]),
                }
            )
            existing_keys.add(key)

    for layout_id in TARGET_LAYOUT_IDS:
        typical = typical_by_id[layout_id]
        rows.append(
            {
                "mode": "face18",
                "layout_id": layout_id,
                "layout_name": typical["layout_name"],
                "N_tree": int(typical["N_tree"]),
                "idf_path": "",
                "run_dir": typical["run_dir"],
                "status": "existing_typical_result",
                "return_code": 0,
                "runtime_sec": "",
                "annual_cooling_kwh": float(typical["annual_cooling_kwh"]),
                "annual_heating_kwh": float(typical["annual_heating_kwh"]),
                "annual_total_hvac_kwh": float(typical["annual_total_hvac_kwh"]),
                "peak_cooling_kw": float(typical["peak_cooling_kw"]),
            }
        )

    if FACE24_REFERENCE_CSV.exists():
        for reference in read_csv_dicts(FACE24_REFERENCE_CSV):
            key = (reference.get("layout_id", ""), reference.get("mode", ""))
            if reference.get("mode") != "face24" or reference.get("layout_id") not in TARGET_LAYOUT_IDS or key in existing_keys:
                continue
            rows.append(
                {
                    "mode": "face24",
                    "layout_id": reference["layout_id"],
                    "layout_name": reference["layout_name"],
                    "N_tree": int(float(reference["N_tree"])),
                    "idf_path": reference.get("idf_path", ""),
                    "run_dir": reference.get("run_dir", ""),
                    "status": "existing_24face_result",
                    "return_code": 0,
                    "runtime_sec": reference.get("runtime_sec", ""),
                    "annual_cooling_kwh": float(reference["annual_cooling_kwh"]),
                    "annual_heating_kwh": float(reference["annual_heating_kwh"]),
                    "annual_total_hvac_kwh": float(reference["annual_total_hvac_kwh"]),
                    "peak_cooling_kw": float(reference["peak_cooling_kw"]),
                }
            )

    for row in rows:
        for metric, baseline_value in baseline_values.items():
            value = float(row[metric])
            row[f"{metric}_delta"] = value - baseline_value
            row[f"{metric}_pct_change"] = ((value - baseline_value) / baseline_value * 100.0) if baseline_value else 0.0
    return sorted(rows, key=lambda row: (str(row["layout_id"]), str(row["mode"])))


def plot_results(rows: list[dict[str, object]]) -> tuple[Path, Path]:
    layout_ids = TARGET_LAYOUT_IDS
    modes = ["single", "cross2", "face18", "face24", "face48"]
    mode_labels = {
        "single": "Single ellipse",
        "cross2": "Crossed ellipses",
        "face18": "18 faces",
        "face24": "24 faces",
        "face48": "48 faces",
    }
    colors = {"single": "#7f8c8d", "cross2": "#d9902f", "face18": "#1f78b4", "face24": "#009E73", "face48": "#CC79A7"}
    result_by_key = {(str(row["layout_id"]), str(row["mode"])): row for row in rows}

    x = np.arange(len(layout_ids))
    width = 0.15
    fig, axes = plt.subplots(2, 1, figsize=(11.3, 7.2), dpi=260, sharex=True)
    metrics = [
        ("annual_total_hvac_kwh_pct_change", "Annual total HVAC change (%)"),
        ("peak_cooling_kw_pct_change", "Peak cooling load change (%)"),
    ]
    for ax, (metric, ylabel) in zip(axes, metrics):
        for idx, mode in enumerate(modes):
            values = [float(result_by_key[(layout_id, mode)][metric]) for layout_id in layout_ids]
            offset = (idx - (len(modes) - 1) / 2.0) * width
            ax.bar(x + offset, values, width, label=mode_labels[mode], color=colors[mode])
        ax.axhline(0.0, color="#222222", linewidth=0.8)
        ax.set_ylabel(ylabel)
        ax.grid(axis="y", linestyle="--", linewidth=0.5, alpha=0.35)
    axes[0].legend(ncol=5, frameon=False, loc="lower left")
    axes[-1].set_xticks(x)
    axes[-1].set_xticklabels(layout_ids)
    axes[-1].set_xlabel("Typical layout ID")
    fig.tight_layout()

    FIG_DIR.mkdir(parents=True, exist_ok=True)
    png = FIG_DIR / "canopy_geometry_comparison.png"
    pdf = FIG_DIR / "canopy_geometry_comparison.pdf"
    fig.savefig(png, bbox_inches="tight")
    fig.savefig(pdf, bbox_inches="tight")
    plt.close(fig)
    return png, pdf


def main() -> None:
    cases = prepare_cases()
    print(f"Prepared {len(cases)} comparison IDFs")
    manifest_rows: list[dict[str, object]] = []
    with ProcessPoolExecutor(max_workers=4) as executor:
        futures = {executor.submit(run_one, case): case for case in cases}
        for future in as_completed(futures):
            case = futures[future]
            try:
                row = future.result()
            except Exception as exc:  # noqa: BLE001
                row = {
                    "mode": case.mode,
                    "layout_id": case.layout_id,
                    "layout_name": case.layout_name,
                    "N_tree": case.n_tree,
                    "idf_path": str(case.idf_path),
                    "run_dir": str(case.run_dir),
                    "status": f"exception: {exc}",
                    "return_code": -1,
                    "runtime_sec": "",
                }
            manifest_rows.append(row)
            print(f"{row['mode']} {row['layout_id']} {row['status']} ({row['runtime_sec']} s)")

    manifest_path = TABLE_DIR / "canopy_geometry_comparison_manifest.csv"
    write_csv_dicts(
        manifest_path,
        sorted(manifest_rows, key=lambda row: (str(row["layout_id"]), str(row["mode"]))),
        ["mode", "layout_id", "layout_name", "N_tree", "idf_path", "run_dir", "status", "return_code", "runtime_sec"],
    )
    failures = [row for row in manifest_rows if row["status"] != "success"]
    if failures:
        raise SystemExit(f"{len(failures)} comparison run(s) failed")

    results = build_results(manifest_rows)
    result_path = TABLE_DIR / "canopy_geometry_comparison_results.csv"
    write_csv_dicts(
        result_path,
        results,
        [
            "mode",
            "layout_id",
            "layout_name",
            "N_tree",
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
            "run_dir",
            "idf_path",
        ],
    )
    png, pdf = plot_results(results)
    print(f"Wrote manifest to: {manifest_path}")
    print(f"Wrote results to: {result_path}")
    print(f"Wrote figure to: {png}")
    print(f"Wrote figure to: {pdf}")


if __name__ == "__main__":
    main()
