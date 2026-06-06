"""One-day comparison of canopy geometries with identical per-surface tau.

This isolates geometry effects by assigning the same seasonal transmittance
schedule to every tree shading surface, regardless of whether the tree is
represented by a single ellipse, crossed ellipses, or a faceted ellipsoid.
EnergyPlus itself is run only for the selected peak day.

Outputs:
- data/comparison_idfs/same_tau_geometry_peak_day/*.idf
- outputs/tables/same_tau_peak_day_run_manifest_L0016.csv
- outputs/tables/same_tau_peak_day_hourly_L0016.csv
- outputs/tables/same_tau_peak_day_summary_L0016.csv
- outputs/figures/same_tau_peak_day_L0016.png
"""

from __future__ import annotations

import csv
import importlib.util
import json
import re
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
IDF_PATH = BASE_IDF
CANDIDATES_CSV = PROJECT_ROOT / "data" / "processed" / "candidate_positions.csv"
LAYOUTS_CSV = PROJECT_ROOT / "data" / "processed" / "layout_samples.csv"
OUTPUT_IDF_DIR = PROJECT_ROOT / "data" / "comparison_idfs" / "same_tau_geometry_peak_day"
TABLE_DIR = PROJECT_ROOT / "outputs" / "tables"
FIG_DIR = PROJECT_ROOT / "outputs" / "figures"

ENERGYPLUS_EXE = Path(r"E:\EnergyPlusV22-1-0\energyplus.exe")
EPW = PROJECT_ROOT.parent / "TMYx" / "CHN_JS_Nanjing.582380_TMYx.2009-2023.epw"
WEATHER_CACHE_DIR = Path(r"E:\eplus_runs\_weather")
RUN_ROOT = Path(r"E:\eplus_runs\same_tau_geometry_peak_day")

LAYOUT_ID = "L0016"
PEAK_MONTH = 7
PEAK_DAY = 31
TREE_MODES_TO_RUN = ["single", "cross2", "face18", "face48"]
MODES_TO_PLOT = ["baseline", *TREE_MODES_TO_RUN]
MODE_LABELS = {
    "baseline": "No trees",
    "single": "Single ellipse",
    "cross2": "Crossed ellipses",
    "face18": "18-face ellipsoid",
    "face48": "48-face ellipsoid",
}
MODE_COLORS = {
    "baseline": "#4b5563",
    "single": "#7f8c8d",
    "cross2": "#d9902f",
    "face18": "#1f78b4",
    "face48": "#CC79A7",
}
ORIENTATIONS = ["East", "South", "West", "North"]
ORIENTATION_COLORS = {"East": "#56B4E9", "South": "#009E73", "West": "#E69F00", "North": "#CC79A7"}

TREE_SCHEDULE_NAME = "Same_Tau_Tree_Transmittance"
TARGET_TRANSMITTANCE = {"summer": 0.15, "shoulder": 0.35, "winter": 0.60}

J_TO_KWH = 1.0 / 3_600_000.0
WINDOW_SOLAR_VAR = "Surface Window Transmitted Solar Radiation Energy"
COOLING_VAR = "Zone Ideal Loads Zone Total Cooling Energy"


@dataclass(frozen=True)
class CaseRun:
    mode: str
    layout_id: str
    layout_name: str
    n_tree: int
    idf_path: Path
    run_dir: Path


def load_module(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot import module from {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


compare = load_module(PROJECT_ROOT / "src" / "16_compare_tree_geometry_cases.py", "canopy_compare_same_tau")
trees = compare.trees
viz = load_module(PROJECT_ROOT / "src" / "04_visualize_prototype.py", "prototype_viz_same_tau")


def read_csv_dicts(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def write_csv_dicts(path: Path, rows: list[dict[str, object]], fieldnames: list[str] | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if fieldnames is None:
        fieldnames = []
        for row in rows:
            for key in row.keys():
                if key not in fieldnames:
                    fieldnames.append(key)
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


def same_tau_schedule_idf() -> str:
    return f"""
Schedule:Compact,
  {TREE_SCHEDULE_NAME},            !- Name
  Fraction,                        !- Schedule Type Limits Name
  Through: 03/31,
  For: AllDays,
  Until: 24:00, {TARGET_TRANSMITTANCE['winter']:.6f},
  Through: 05/31,
  For: AllDays,
  Until: 24:00, {TARGET_TRANSMITTANCE['shoulder']:.6f},
  Through: 09/30,
  For: AllDays,
  Until: 24:00, {TARGET_TRANSMITTANCE['summer']:.6f},
  Through: 10/31,
  For: AllDays,
  Until: 24:00, {TARGET_TRANSMITTANCE['shoulder']:.6f},
  Through: 12/31,
  For: AllDays,
  Until: 24:00, {TARGET_TRANSMITTANCE['winter']:.6f};
""".strip()


def set_peak_day_runperiod(idf_text: str) -> str:
    """Limit generated comparison IDFs to the selected one-day run period."""
    replacement = f"""RunPeriod,
  PEAK_DAY_{PEAK_MONTH:02d}_{PEAK_DAY:02d},  !- Name
  {PEAK_MONTH},                       !- Begin Month
  {PEAK_DAY},                         !- Begin Day of Month
  ,                                   !- Begin Year
  {PEAK_MONTH},                       !- End Month
  {PEAK_DAY},                         !- End Day of Month
  ,                                   !- End Year
  Monday,                             !- Day of Week for Start Day
  No,                                 !- Use Weather File Holidays and Special Days
  No,                                 !- Use Weather File Daylight Saving Period
  No,                                 !- Apply Weekend Holiday Rule
  Yes,                                !- Use Weather File Rain Indicators
  Yes;                                !- Use Weather File Snow Indicators"""
    return re.sub(r"RunPeriod,\s*.*?;", replacement, idf_text, count=1, flags=re.IGNORECASE | re.DOTALL)


def shading_surface_idf(
    mode: str,
    layout_id: str,
    candidate: trees.Candidate,
    face_index: int,
    vertices: list[tuple[float, float, float]],
) -> str:
    name = f"SameTau_Tree_{mode}_{layout_id}_{candidate.position_id}_F{face_index:02d}"
    vertex_lines = []
    for i, (x, y, z) in enumerate(vertices, start=1):
        suffix = ";" if i == len(vertices) else ","
        vertex_lines.append(f"  {x:.4f}, {y:.4f}, {z:.4f}{suffix}  !- Vertex {i} X,Y,Z-coordinate")
    return "\n".join(
        [
            "Shading:Site:Detailed,",
            f"  {name},                        !- Name",
            f"  {TREE_SCHEDULE_NAME},           !- Transmittance Schedule Name",
            f"  {len(vertices)},                !- Number of Vertices",
            *vertex_lines,
        ]
    )


def append_same_tau_tree_shading(
    base_text: str,
    mode: str,
    layout: dict[str, str],
    selected: list[trees.Candidate],
) -> str:
    header = f"""

!- ================================================================
!- Same-tau tree geometry comparison generated by src/20_compare_peak_day_same_tau.py
!- Layout: {layout['layout_id']} | {layout['layout_name']}
!- Mode: {mode}
!- Every shading surface uses the same seasonal transmittance schedule:
!- summer/shoulder/winter={TARGET_TRANSMITTANCE['summer']:.2f}/{TARGET_TRANSMITTANCE['shoulder']:.2f}/{TARGET_TRANSMITTANCE['winter']:.2f}.
!- ================================================================
""".rstrip()
    if not selected:
        return base_text.rstrip() + header + "\n"
    objects = [same_tau_schedule_idf()]
    for candidate in selected:
        for face_index, vertices in enumerate(compare.canopy_faces(mode, candidate), start=1):
            objects.append(shading_surface_idf(mode, layout["layout_id"], candidate, face_index, vertices))
    return base_text.rstrip() + header + "\n\n" + "\n\n".join(objects) + "\n"


def prepare_cases() -> list[CaseRun]:
    candidates = trees.load_candidates(CANDIDATES_CSV)
    candidate_by_id = {candidate.position_id: candidate for candidate in candidates}
    layouts = {row["layout_id"]: row for row in read_csv_dicts(LAYOUTS_CSV)}
    layout = layouts[LAYOUT_ID]
    selected_ids = selected_candidate_ids(layout, candidates)
    selected = [candidate_by_id[position_id] for position_id in selected_ids]
    base_text = set_peak_day_runperiod(BASE_IDF.read_text(encoding="utf-8", errors="ignore"))

    OUTPUT_IDF_DIR.mkdir(parents=True, exist_ok=True)
    cases = [
        CaseRun(
            mode="baseline",
            layout_id="L0000",
            layout_name="no_tree_peak_day",
            n_tree=0,
            idf_path=OUTPUT_IDF_DIR / f"same_tau_baseline_{LAYOUT_ID}_no_tree_peak_day.idf",
            run_dir=RUN_ROOT / f"same_tau_baseline_{LAYOUT_ID}_no_tree_peak_day",
        )
    ]
    cases[0].idf_path.write_text(append_same_tau_tree_shading(base_text, "baseline", layout, []), encoding="utf-8")
    for mode in TREE_MODES_TO_RUN:
        idf_text = append_same_tau_tree_shading(base_text, mode, layout, selected)
        idf_path = OUTPUT_IDF_DIR / f"same_tau_{mode}_{LAYOUT_ID}_{layout['layout_name']}_peak_day.idf"
        idf_path.write_text(idf_text, encoding="utf-8")
        cases.append(
            CaseRun(
                mode=mode,
                layout_id=LAYOUT_ID,
                layout_name=layout["layout_name"],
                n_tree=len(selected),
                idf_path=idf_path,
                run_dir=RUN_ROOT / f"same_tau_{mode}_{LAYOUT_ID}_{layout['layout_name']}_peak_day",
            )
        )
    return cases


def prepare_weather() -> Path:
    WEATHER_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    target = WEATHER_CACHE_DIR / EPW.name
    if not target.exists() or target.stat().st_size != EPW.stat().st_size:
        shutil.copy2(EPW, target)
    return target


def is_successful_run(run_dir: Path) -> bool:
    end_file = run_dir / "eplusout.end"
    sql_file = run_dir / "eplusout.sql"
    if not end_file.exists() or not sql_file.exists():
        return False
    return "EnergyPlus Completed Successfully" in end_file.read_text(encoding="utf-8", errors="ignore")


def run_one(case: CaseRun) -> dict[str, object]:
    if is_successful_run(case.run_dir):
        metadata_path = case.run_dir / "run_metadata.json"
        previous_runtime = ""
        if metadata_path.exists():
            try:
                previous_runtime = json.loads(metadata_path.read_text(encoding="utf-8")).get("runtime_sec", "")
            except json.JSONDecodeError:
                previous_runtime = ""
        return {
            "mode": case.mode,
            "layout_id": case.layout_id,
            "layout_name": case.layout_name,
            "N_tree": case.n_tree,
            "idf_path": str(case.idf_path),
            "run_dir": str(case.run_dir),
            "status": "success",
            "return_code": 0,
            "runtime_sec": previous_runtime,
            "cached_existing": "yes",
        }
    start = time.time()
    case.run_dir.mkdir(parents=True, exist_ok=True)
    local_idf = case.run_dir / "in.idf"
    shutil.copy2(case.idf_path, local_idf)
    command = [str(ENERGYPLUS_EXE), "-w", str(prepare_weather()), "-d", str(case.run_dir), str(local_idf)]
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
        "cached_existing": "no",
    }
    (case.run_dir / "run_metadata.json").write_text(json.dumps(row, indent=2), encoding="utf-8")
    return row


def run_cases(cases: list[CaseRun]) -> list[dict[str, object]]:
    rows = []
    with ProcessPoolExecutor(max_workers=min(3, len(cases))) as executor:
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
            rows.append(row)
            print(f"{row['mode']} {row['status']} ({row['runtime_sec']} s)")
    order = {mode: i for i, mode in enumerate(MODES_TO_PLOT)}
    return sorted(rows, key=lambda row: order.get(str(row["mode"]), 99))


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


def day_time_indices(cur: sqlite3.Cursor) -> dict[int, int]:
    rows = cur.execute(
        """
        SELECT TimeIndex, Hour
        FROM Time
        WHERE Month = ? AND Day = ? AND Minute = 0
        ORDER BY Hour
        """,
        (PEAK_MONTH, PEAK_DAY),
    ).fetchall()
    return {int(hour): int(time_index) for time_index, hour in rows}


def sum_variable(cur: sqlite3.Cursor, variable_name: str, time_index: int) -> float:
    value = cur.execute(
        """
        SELECT SUM(rd.Value)
        FROM ReportData rd
        JOIN ReportDataDictionary rdd
          ON rd.ReportDataDictionaryIndex = rdd.ReportDataDictionaryIndex
        WHERE rdd.Name = ?
          AND rd.TimeIndex = ?
        """,
        (variable_name, time_index),
    ).fetchone()[0]
    return (value or 0.0) * J_TO_KWH


def sum_window_solar_by_orientation(
    cur: sqlite3.Cursor,
    orientation_by_window: dict[str, str],
    time_index: int,
) -> dict[str, float]:
    rows = cur.execute(
        """
        SELECT rdd.KeyValue, SUM(rd.Value)
        FROM ReportData rd
        JOIN ReportDataDictionary rdd
          ON rd.ReportDataDictionaryIndex = rdd.ReportDataDictionaryIndex
        WHERE rdd.Name = ?
          AND rd.TimeIndex = ?
        GROUP BY rdd.KeyValue
        """,
        (WINDOW_SOLAR_VAR, time_index),
    ).fetchall()
    totals = {orientation: 0.0 for orientation in ORIENTATIONS}
    for key_value, value_j in rows:
        orientation = orientation_by_window.get(str(key_value).upper())
        if orientation in totals:
            totals[orientation] += (value_j or 0.0) * J_TO_KWH
    return totals


def extract_hourly(manifest_rows: list[dict[str, object]]) -> tuple[list[dict[str, object]], list[dict[str, object]]]:
    orientation_by_window = window_orientation_map()
    order = {mode: i for i, mode in enumerate(MODES_TO_PLOT)}
    run_sources = []
    for row in sorted(manifest_rows, key=lambda item: order.get(str(item["mode"]), 99)):
        if row["status"] != "success":
            continue
        run_sources.append(
            {
                "mode": row["mode"],
                "label": MODE_LABELS[str(row["mode"])],
                "run_dir": row["run_dir"],
                "sql_path": str(Path(str(row["run_dir"])) / "eplusout.sql"),
                "runtime_sec": row["runtime_sec"],
            }
        )

    hourly_rows = []
    summary_rows = []
    baseline_hourly: dict[int, dict[str, float]] = {}
    for source in run_sources:
        sql_path = Path(str(source["sql_path"]))
        con = sqlite3.connect(sql_path)
        cur = con.cursor()
        indices = day_time_indices(cur)
        day_window_solar = 0.0
        day_cooling = 0.0
        peak_cooling = -1.0
        peak_hour = None
        for hour in range(1, 25):
            time_index = indices[hour]
            orientation_solar = sum_window_solar_by_orientation(cur, orientation_by_window, time_index)
            total_window_solar = sum(orientation_solar.values())
            cooling = sum_variable(cur, COOLING_VAR, time_index)
            day_window_solar += total_window_solar
            day_cooling += cooling
            if cooling > peak_cooling:
                peak_cooling = cooling
                peak_hour = hour
            row = {
                "layout_id": LAYOUT_ID if source["mode"] != "baseline" else "L0000",
                "mode": source["mode"],
                "label": source["label"],
                "date": f"2017-{PEAK_MONTH:02d}-{PEAK_DAY:02d}",
                "hour_ending": hour,
                "total_window_solar_kwh": total_window_solar,
                "cooling_kwh": cooling,
                "run_dir": source["run_dir"],
                "sql_path": source["sql_path"],
            }
            for orientation in ORIENTATIONS:
                row[f"{orientation.lower()}_window_solar_kwh"] = orientation_solar[orientation]
            if source["mode"] == "baseline":
                baseline_hourly[hour] = {
                    "total_window_solar_kwh": total_window_solar,
                    "cooling_kwh": cooling,
                    **{f"{orientation.lower()}_window_solar_kwh": orientation_solar[orientation] for orientation in ORIENTATIONS},
                }
            else:
                base = baseline_hourly[hour]
                row["total_window_solar_delta_kwh"] = total_window_solar - base["total_window_solar_kwh"]
                row["cooling_delta_kwh"] = cooling - base["cooling_kwh"]
            hourly_rows.append(row)
        con.close()

        summary_rows.append(
            {
                "layout_id": LAYOUT_ID if source["mode"] != "baseline" else "L0000",
                "mode": source["mode"],
                "label": source["label"],
                "date": f"2017-{PEAK_MONTH:02d}-{PEAK_DAY:02d}",
                "day_total_window_solar_kwh": day_window_solar,
                "day_cooling_kwh": day_cooling,
                "peak_cooling_hour_ending": peak_hour,
                "peak_cooling_kw_equiv": peak_cooling,
                "runtime_sec": source["runtime_sec"],
                "run_dir": source["run_dir"],
                "sql_path": source["sql_path"],
            }
        )

    baseline_summary = next(row for row in summary_rows if row["mode"] == "baseline")
    for row in summary_rows:
        for metric in ["day_total_window_solar_kwh", "day_cooling_kwh", "peak_cooling_kw_equiv"]:
            base = float(baseline_summary[metric])
            value = float(row[metric])
            row[f"{metric}_delta"] = value - base
            row[f"{metric}_pct_change"] = ((value - base) / base * 100.0) if base else 0.0
    return hourly_rows, summary_rows


def plot_peak_day(hourly_rows: list[dict[str, object]], summary_rows: list[dict[str, object]]) -> Path:
    modes = MODES_TO_PLOT
    fig, axes = plt.subplots(3, 1, figsize=(10.8, 9.0), dpi=260, sharex=False)

    for mode in modes:
        rows = [row for row in hourly_rows if row["mode"] == mode]
        hours = [int(row["hour_ending"]) for row in rows]
        solar = [float(row["total_window_solar_kwh"]) for row in rows]
        cooling = [float(row["cooling_kwh"]) for row in rows]
        axes[0].plot(hours, solar, marker="o", linewidth=1.9, markersize=3.8, color=MODE_COLORS[mode], label=MODE_LABELS[mode])
        axes[1].plot(hours, cooling, marker="o", linewidth=1.9, markersize=3.8, color=MODE_COLORS[mode], label=MODE_LABELS[mode])

    axes[0].set_ylabel("Window transmitted solar (kWh)")
    axes[1].set_ylabel("Cooling load (kW-equivalent)")
    for ax in axes[:2]:
        ax.set_xlim(1, 24)
        ax.set_xticks(range(1, 25, 2))
        ax.grid(axis="y", linestyle="--", linewidth=0.5, alpha=0.35)
    axes[0].legend(frameon=False, ncol=4, fontsize=8.8, loc="upper left")

    x = np.arange(len(modes))
    labels = [MODE_LABELS[mode] for mode in modes]
    solar_daily = [float(next(row for row in summary_rows if row["mode"] == mode)["day_total_window_solar_kwh"]) for mode in modes]
    cooling_daily = [float(next(row for row in summary_rows if row["mode"] == mode)["day_cooling_kwh"]) for mode in modes]
    width = 0.36
    axes[2].bar(x - width / 2, solar_daily, width, color="#56B4E9", label="Daily window solar")
    axes[2].bar(x + width / 2, cooling_daily, width, color="#D55E00", label="Daily cooling")
    axes[2].set_xticks(x)
    axes[2].set_xticklabels(labels, rotation=12, ha="right")
    axes[2].set_ylabel("Daily total (kWh)")
    axes[2].grid(axis="y", linestyle="--", linewidth=0.5, alpha=0.35)
    axes[2].legend(frameon=False, ncol=2, fontsize=8.8)
    axes[2].set_xlabel("Canopy geometry model, same per-surface tau")

    axes[1].set_xlabel("Hour ending")
    axes[0].set_title(
        f"One-day EnergyPlus run, same-tau geometry comparison | {LAYOUT_ID} | {PEAK_MONTH:02d}-{PEAK_DAY:02d} | "
        f"surface tau={TARGET_TRANSMITTANCE['summer']:.2f}",
        fontsize=11.5,
    )
    fig.tight_layout()
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    output = FIG_DIR / f"same_tau_peak_day_{LAYOUT_ID}.png"
    fig.savefig(output, bbox_inches="tight")
    plt.close(fig)
    return output


def main() -> None:
    cases = prepare_cases()
    print(f"Prepared {len(cases)} same-tau comparison IDFs for {LAYOUT_ID}")
    manifest_rows = run_cases(cases)
    manifest_path = TABLE_DIR / f"same_tau_peak_day_run_manifest_{LAYOUT_ID}.csv"
    write_csv_dicts(
        manifest_path,
        manifest_rows,
        [
            "mode",
            "layout_id",
            "layout_name",
            "N_tree",
            "idf_path",
            "run_dir",
            "status",
            "return_code",
            "runtime_sec",
            "cached_existing",
        ],
    )
    failures = [row for row in manifest_rows if row["status"] != "success"]
    if failures:
        raise SystemExit(f"{len(failures)} same-tau run(s) failed")

    hourly_rows, summary_rows = extract_hourly(manifest_rows)
    hourly_path = TABLE_DIR / f"same_tau_peak_day_hourly_{LAYOUT_ID}.csv"
    summary_path = TABLE_DIR / f"same_tau_peak_day_summary_{LAYOUT_ID}.csv"
    write_csv_dicts(hourly_path, hourly_rows)
    write_csv_dicts(summary_path, summary_rows)
    fig_path = plot_peak_day(hourly_rows, summary_rows)

    print(f"Wrote manifest to: {manifest_path}")
    print(f"Wrote hourly table to: {hourly_path}")
    print(f"Wrote summary table to: {summary_path}")
    print(f"Wrote figure to: {fig_path}")
    print("Summary:")
    for row in summary_rows:
        print(
            f"{row['mode']}: day solar={row['day_total_window_solar_kwh']:.2f} kWh "
            f"({row['day_total_window_solar_kwh_pct_change']:.2f}%), "
            f"day cooling={row['day_cooling_kwh']:.2f} kWh "
            f"({row['day_cooling_kwh_pct_change']:.2f}%), "
            f"peak={row['peak_cooling_kw_equiv']:.2f} kW at HE{row['peak_cooling_hour_ending']}"
        )


if __name__ == "__main__":
    main()
