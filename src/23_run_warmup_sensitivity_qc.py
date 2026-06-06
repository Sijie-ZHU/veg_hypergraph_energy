"""Rerun selected layouts with increased maximum warmup days for QC.

Outputs:
- outputs/tables/qc_warmup_sensitivity_results.csv
- outputs/figures/qc_warmup_sensitivity_metric_delta.png/pdf
"""

from __future__ import annotations

import argparse
import csv
import re
import shutil
import sqlite3
import subprocess
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[1]
LAYOUTS_CSV = PROJECT_ROOT / "data" / "processed" / "layout_samples.csv"
RESULTS_CSV = PROJECT_ROOT / "outputs" / "tables" / "eplus_results_all_samples.csv"
SIM_IDF_DIR = PROJECT_ROOT / "data" / "simulation_idfs"
TABLE_DIR = PROJECT_ROOT / "outputs" / "tables"
FIG_DIR = PROJECT_ROOT / "outputs" / "figures"
TMP_IDF_DIR = PROJECT_ROOT / "tmp" / "warmup_qc_idfs"

DEFAULT_ENERGYPLUS_EXE = Path(r"E:\EnergyPlusV22-1-0\energyplus.exe")
DEFAULT_EPW = Path(r"E:\eplus_runs\_weather\CHN_JS_Nanjing.582380_TMYx.2009-2023.epw")
DEFAULT_RUN_ROOT = Path(r"E:\eplus_runs\warmup_qc")
DEFAULT_LAYOUT_IDS = ["L0000", "L0002", "L0433", "L0489"]

J_TO_KWH = 1.0 / 3_600_000.0
HOURLY_J_TO_KW = 1.0 / 3_600_000.0
COOLING_VAR = "Zone Ideal Loads Zone Total Cooling Energy"
HEATING_VAR = "Zone Ideal Loads Zone Total Heating Energy"


def read_csv_dicts(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def write_csv_dicts(path: Path, rows: list[dict[str, object]], fieldnames: list[str] | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if fieldnames is None:
        seen: set[str] = set()
        fieldnames = []
        for row in rows:
            for key in row:
                if key not in seen:
                    seen.add(key)
                    fieldnames.append(key)
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def safe_name(text: str) -> str:
    return "".join(char if char.isalnum() or char in ("-", "_", ".") else "_" for char in text).strip("_")


def source_idf_for_layout(layout: dict[str, str]) -> Path:
    path = SIM_IDF_DIR / f"{layout['layout_id']}_{layout['layout_name']}.idf"
    if not path.exists():
        raise FileNotFoundError(path)
    return path


def replace_value_line(line: str, value: int) -> str:
    match = re.match(r"^(\s*)[^,;!]*([,;].*)$", line)
    if not match:
        raise ValueError(f"Cannot replace IDF field line: {line}")
    return f"{match.group(1)}{value}{match.group(2)}"


def set_building_warmup_days(text: str, max_warmup_days: int, min_warmup_days: int | None = None) -> str:
    lines = text.splitlines()
    for index, line in enumerate(lines):
        if line.strip().lower() != "building,":
            continue
        value_lines = []
        cursor = index + 1
        while cursor < len(lines):
            value_lines.append(cursor)
            if ";" in lines[cursor]:
                break
            cursor += 1
        if len(value_lines) < 8:
            raise ValueError("Building object has fewer fields than expected")
        lines[value_lines[6]] = replace_value_line(lines[value_lines[6]], max_warmup_days)
        if min_warmup_days is not None:
            lines[value_lines[7]] = replace_value_line(lines[value_lines[7]], min_warmup_days)
        return "\n".join(lines) + "\n"
    raise ValueError("Building object not found")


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
    return (row[0] or 0.0) * HOURLY_J_TO_KW if row else 0.0


def extract_metrics(sql_path: Path) -> dict[str, float]:
    con = sqlite3.connect(sql_path)
    cur = con.cursor()
    cooling = sum_energy_kwh(cur, COOLING_VAR)
    heating = sum_energy_kwh(cur, HEATING_VAR)
    peak_cooling = peak_hourly_load_kw(cur, COOLING_VAR)
    peak_heating = peak_hourly_load_kw(cur, HEATING_VAR)
    con.close()
    return {
        "annual_cooling_kwh": cooling,
        "annual_heating_kwh": heating,
        "annual_total_hvac_kwh": cooling + heating,
        "peak_cooling_kw": peak_cooling,
        "peak_heating_kw": peak_heating,
    }


def parse_err_counts(run_dir: Path) -> tuple[int, int, str]:
    err = run_dir / "eplusout.err"
    if not err.exists():
        return 0, 0, ""
    warnings = 0
    severe = 0
    severe_messages = []
    for line in err.read_text(encoding="utf-8", errors="ignore").splitlines():
        if "** Warning" in line:
            warnings += 1
        if "** Severe" in line:
            severe += 1
            severe_messages.append(re.sub(r"\s+", " ", line).replace("** Severe **", "").strip())
    return warnings, severe, " | ".join(sorted(set(severe_messages)))


def run_one(
    layout: dict[str, str],
    energyplus_exe: str,
    epw: str,
    run_root: str,
    max_warmup_days: int,
    force: bool,
) -> dict[str, object]:
    start = time.time()
    run_dir = Path(run_root) / f"{layout['layout_id']}_{safe_name(layout['layout_name'])}_warmup{max_warmup_days}"
    if run_dir.exists() and force:
        shutil.rmtree(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)

    end_file = run_dir / "eplusout.end"
    sql_file = run_dir / "eplusout.sql"
    if (
        not force
        and end_file.exists()
        and sql_file.exists()
        and "EnergyPlus Completed Successfully" in end_file.read_text(encoding="utf-8", errors="ignore")
    ):
        warnings, severe, severe_messages = parse_err_counts(run_dir)
        metrics = extract_metrics(sql_file)
        return {
            "layout_id": layout["layout_id"],
            "layout_name": layout["layout_name"],
            "N_tree": int(layout["N_tree"]),
            "run_dir": str(run_dir),
            "status": "skipped_success_exists",
            "return_code": 0,
            "runtime_sec": round(time.time() - start, 2),
            "warmup_max_days": max_warmup_days,
            "rerun_warning_lines": warnings,
            "rerun_severe_count": severe,
            "rerun_severe_messages": severe_messages,
            **metrics,
        }

    source = source_idf_for_layout(layout)
    idf_text = set_building_warmup_days(source.read_text(encoding="utf-8", errors="ignore"), max_warmup_days)
    local_idf = run_dir / "in.idf"
    local_idf.write_text(idf_text, encoding="utf-8")

    stdout_path = run_dir / "energyplus_stdout.txt"
    stderr_path = run_dir / "energyplus_stderr.txt"
    command = [energyplus_exe, "-w", epw, "-d", str(run_dir), str(local_idf)]
    with stdout_path.open("w", encoding="utf-8", errors="ignore") as stdout, stderr_path.open(
        "w", encoding="utf-8", errors="ignore"
    ) as stderr:
        completed = subprocess.run(command, cwd=run_dir, stdout=stdout, stderr=stderr, text=True, check=False)

    end_file = run_dir / "eplusout.end"
    success = completed.returncode == 0 and end_file.exists() and "EnergyPlus Completed Successfully" in end_file.read_text(
        encoding="utf-8", errors="ignore"
    )
    warnings, severe, severe_messages = parse_err_counts(run_dir)
    metrics = extract_metrics(run_dir / "eplusout.sql") if success else {}
    return {
        "layout_id": layout["layout_id"],
        "layout_name": layout["layout_name"],
        "N_tree": int(layout["N_tree"]),
        "run_dir": str(run_dir),
        "status": "success" if success else "failed",
        "return_code": completed.returncode,
        "runtime_sec": round(time.time() - start, 2),
        "warmup_max_days": max_warmup_days,
        "rerun_warning_lines": warnings,
        "rerun_severe_count": severe,
        "rerun_severe_messages": severe_messages,
        **metrics,
    }


def percentage_change(value: float, baseline: float) -> float:
    return (value - baseline) / baseline * 100.0 if baseline else 0.0


def attach_original_and_deltas(rerun_rows: list[dict[str, object]], original_rows: dict[str, dict[str, str]]) -> list[dict[str, object]]:
    baseline = next(row for row in rerun_rows if row["layout_id"] == "L0000")
    metric_pairs = [
        ("annual_cooling_kwh", "annual_cooling_kwh_pct_change"),
        ("annual_heating_kwh", "annual_heating_kwh_pct_change"),
        ("annual_total_hvac_kwh", "annual_total_hvac_kwh_pct_change"),
        ("peak_cooling_kw", "peak_cooling_kw_pct_change"),
        ("peak_heating_kw", "peak_heating_kw_pct_change"),
    ]
    output = []
    for row in rerun_rows:
        original = original_rows[row["layout_id"]]
        out = dict(row)
        out["original_sql_severe_count"] = original.get("sql_severe_count", "")
        out["original_warning_count"] = original.get("sql_warning_count", "")
        for raw_metric, pct_metric in metric_pairs:
            out[f"original_{raw_metric}"] = original.get(raw_metric, "")
            out[f"rerun_{pct_metric}"] = percentage_change(float(out[raw_metric]), float(baseline[raw_metric]))
            out[f"original_{pct_metric}"] = original.get(pct_metric, "")
            original_pct = float(original.get(pct_metric, 0.0) or 0.0)
            out[f"{pct_metric}_delta_pp"] = float(out[f"rerun_{pct_metric}"]) - original_pct
        output.append(out)
    return output


def plot_warmup_sensitivity(rows: list[dict[str, object]]) -> None:
    nonbaseline = [row for row in rows if row["layout_id"] != "L0000"]
    small_metrics = [
        ("annual_cooling_kwh_pct_change_delta_pp", "Cooling"),
        ("annual_total_hvac_kwh_pct_change_delta_pp", "Total HVAC"),
        ("peak_cooling_kw_pct_change_delta_pp", "Peak cooling"),
    ]
    heating_metric = ("annual_heating_kwh_pct_change_delta_pp", "Heating")
    labels = [row["layout_id"] for row in nonbaseline]
    x = np.arange(len(labels))
    colors = ["#4A90D9", "#5BA58B", "#BF616A"]

    fig, axes = plt.subplots(1, 2, figsize=(9.4, 4.2), dpi=300, gridspec_kw={"width_ratios": [1.45, 1.0]})
    width = 0.22
    for i, (metric, label) in enumerate(small_metrics):
        values = [float(row[metric]) for row in nonbaseline]
        axes[0].bar(x + (i - 1.0) * width, values, width=width, label=label, color=colors[i])
    axes[0].axhline(0, color="#111827", linewidth=0.8)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(labels)
    axes[0].set_ylabel("Delta (percentage points)")
    axes[0].set_title("Cooling, total HVAC, and peak cooling")
    axes[0].legend(ncol=1, frameon=False, loc="lower left")

    heating_values = [float(row[heating_metric[0]]) for row in nonbaseline]
    axes[1].bar(x, heating_values, width=0.5, label=heating_metric[1], color="#D4A252")
    axes[1].axhline(0, color="#111827", linewidth=0.8)
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(labels)
    axes[1].set_title("Heating energy")
    axes[1].set_ylabel("Delta (percentage points)")
    for index, value in enumerate(heating_values):
        axes[1].text(index, value + 0.05, f"{value:.2f}", ha="center", va="bottom", fontsize=8.4)

    fig.suptitle("Effect of increasing maximum warmup days from 25 to 100", fontsize=12.5, fontweight="bold")
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.94))
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG_DIR / "qc_warmup_sensitivity_metric_delta.png", bbox_inches="tight")
    fig.savefig(FIG_DIR / "qc_warmup_sensitivity_metric_delta.pdf", bbox_inches="tight")
    plt.close(fig)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--layout-ids", nargs="*", default=DEFAULT_LAYOUT_IDS)
    parser.add_argument("--max-workers", type=int, default=2)
    parser.add_argument("--max-warmup-days", type=int, default=100)
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--energyplus-exe", type=Path, default=DEFAULT_ENERGYPLUS_EXE)
    parser.add_argument("--epw", type=Path, default=DEFAULT_EPW)
    parser.add_argument("--run-root", type=Path, default=DEFAULT_RUN_ROOT)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    layouts_by_id = {row["layout_id"]: row for row in read_csv_dicts(LAYOUTS_CSV)}
    original_rows = {row["layout_id"]: row for row in read_csv_dicts(RESULTS_CSV)}
    selected = [layouts_by_id[layout_id] for layout_id in args.layout_ids]

    TMP_IDF_DIR.mkdir(parents=True, exist_ok=True)
    results = []
    with ProcessPoolExecutor(max_workers=args.max_workers) as executor:
        futures = {
            executor.submit(
                run_one,
                layout,
                str(args.energyplus_exe),
                str(args.epw),
                str(args.run_root),
                args.max_warmup_days,
                args.force,
            ): layout
            for layout in selected
        }
        for future in as_completed(futures):
            row = future.result()
            results.append(row)
            print(f"[{len(results)}/{len(selected)}] {row['layout_id']} {row['status']} ({row['runtime_sec']} s)")

    results = sorted(results, key=lambda row: args.layout_ids.index(str(row["layout_id"])))
    compared = attach_original_and_deltas(results, original_rows)
    write_csv_dicts(TABLE_DIR / "qc_warmup_sensitivity_results.csv", compared)
    plot_warmup_sensitivity(compared)
    print(f"Wrote warmup sensitivity table to: {TABLE_DIR / 'qc_warmup_sensitivity_results.csv'}")


if __name__ == "__main__":
    main()
