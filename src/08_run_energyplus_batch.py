"""Run EnergyPlus simulations for generated vegetation-layout IDFs.

Default scope is the no-tree baseline plus all typical layouts. The script
copies inputs to an ASCII-only run directory before simulation because
EnergyPlus 22.1 on Windows is fragile with non-ASCII paths.

Outputs:
- outputs/tables/eplus_run_manifest_<scope>.csv
- E:/eplus_runs/<scope>/<layout_id>_<layout_name>/eplusout.*
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import shutil
import subprocess
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
LAYOUTS_CSV = PROJECT_ROOT / "data" / "processed" / "layout_samples.csv"
SIMULATION_IDF_DIR = PROJECT_ROOT / "data" / "simulation_idfs"
TABLE_DIR = PROJECT_ROOT / "outputs" / "tables"

DEFAULT_ENERGYPLUS_EXE = Path(r"E:\EnergyPlusV22-1-0\energyplus.exe")
DEFAULT_EPW = Path(r"E:\能耗优化\TMYx\CHN_JS_Nanjing.582380_TMYx.2009-2023.epw")
DEFAULT_RUN_ROOT = Path(r"E:\eplus_runs")


@dataclass(frozen=True)
class LayoutRun:
    layout_id: str
    layout_name: str
    sample_type: str
    n_tree: int
    source_idf: Path
    run_dir: Path


def read_layouts(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def safe_name(text: str) -> str:
    allowed = []
    for char in text:
        if char.isalnum() or char in ("-", "_", "."):
            allowed.append(char)
        else:
            allowed.append("_")
    return "".join(allowed).strip("_")


def idf_for_layout(layout: dict[str, str]) -> Path:
    pattern = f"{layout['layout_id']}_{layout['layout_name']}.idf"
    path = SIMULATION_IDF_DIR / pattern
    if not path.exists():
        raise FileNotFoundError(f"Missing IDF for {layout['layout_id']}: {path}")
    return path


def choose_layouts(
    layouts: list[dict[str, str]],
    scope: str,
    layout_ids: set[str] | None,
    limit: int | None,
) -> list[dict[str, str]]:
    if layout_ids:
        selected = [row for row in layouts if row["layout_id"] in layout_ids]
        missing = sorted(layout_ids - {row["layout_id"] for row in selected})
        if missing:
            raise ValueError(f"Layout id(s) not found: {', '.join(missing)}")
    elif scope == "typical":
        selected = [row for row in layouts if row["sample_type"] in {"baseline", "typical"}]
    elif scope == "random":
        selected = [row for row in layouts if row["sample_type"] in {"random", "random_stratified"}]
    elif scope == "all":
        selected = layouts
    else:
        selected = [row for row in layouts if row["sample_type"] == scope]

    selected = sorted(selected, key=lambda row: row["layout_id"])
    if limit is not None:
        selected = selected[:limit]
    return selected


def is_successful_run(run_dir: Path) -> bool:
    end_file = run_dir / "eplusout.end"
    sql_file = run_dir / "eplusout.sql"
    if not end_file.exists() or not sql_file.exists():
        return False
    text = end_file.read_text(encoding="utf-8", errors="ignore")
    return "EnergyPlus Completed Successfully" in text


def prepare_common_weather(epw_source: Path, run_root: Path) -> Path:
    weather_dir = run_root / "_weather"
    weather_dir.mkdir(parents=True, exist_ok=True)
    weather_path = weather_dir / safe_name(epw_source.name)
    if not weather_path.exists() or weather_path.stat().st_size != epw_source.stat().st_size:
        shutil.copy2(epw_source, weather_path)
    return weather_path


def build_layout_runs(selected: list[dict[str, str]], run_root: Path, scope: str) -> list[LayoutRun]:
    runs: list[LayoutRun] = []
    scope_dir = run_root / scope
    for layout in selected:
        run_dir = scope_dir / f"{layout['layout_id']}_{safe_name(layout['layout_name'])}"
        runs.append(
            LayoutRun(
                layout_id=layout["layout_id"],
                layout_name=layout["layout_name"],
                sample_type=layout["sample_type"],
                n_tree=int(layout["N_tree"]),
                source_idf=idf_for_layout(layout),
                run_dir=run_dir,
            )
        )
    return runs


def run_one_simulation(
    run: LayoutRun,
    energyplus_exe: str,
    weather_path: str,
    force: bool,
    keep_idf_copy: bool,
) -> dict[str, str | int | float]:
    start = time.time()
    run.run_dir.mkdir(parents=True, exist_ok=True)

    if is_successful_run(run.run_dir) and not force:
        return {
            "layout_id": run.layout_id,
            "layout_name": run.layout_name,
            "sample_type": run.sample_type,
            "N_tree": run.n_tree,
            "run_dir": str(run.run_dir),
            "status": "skipped_success_exists",
            "return_code": 0,
            "runtime_sec": round(time.time() - start, 2),
        }

    local_idf = run.run_dir / "in.idf"
    shutil.copy2(run.source_idf, local_idf)

    stdout_path = run.run_dir / "energyplus_stdout.txt"
    stderr_path = run.run_dir / "energyplus_stderr.txt"
    command = [
        energyplus_exe,
        "-w",
        weather_path,
        "-d",
        str(run.run_dir),
        str(local_idf),
    ]

    with stdout_path.open("w", encoding="utf-8", errors="ignore") as stdout, stderr_path.open(
        "w", encoding="utf-8", errors="ignore"
    ) as stderr:
        completed = subprocess.run(
            command,
            cwd=run.run_dir,
            stdout=stdout,
            stderr=stderr,
            text=True,
            check=False,
        )

    if not keep_idf_copy:
        local_idf.unlink(missing_ok=True)

    status = "success" if completed.returncode == 0 and is_successful_run(run.run_dir) else "failed"
    metadata = {
        "layout_id": run.layout_id,
        "layout_name": run.layout_name,
        "sample_type": run.sample_type,
        "N_tree": run.n_tree,
        "energyplus_exe": energyplus_exe,
        "weather_path": weather_path,
        "source_idf": str(run.source_idf),
        "run_dir": str(run.run_dir),
        "command": command,
        "status": status,
        "return_code": completed.returncode,
        "runtime_sec": round(time.time() - start, 2),
    }
    (run.run_dir / "run_metadata.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return metadata


def write_manifest(rows: list[dict[str, str | int | float]], output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "layout_id",
        "layout_name",
        "sample_type",
        "N_tree",
        "run_dir",
        "status",
        "return_code",
        "runtime_sec",
    ]
    with output_path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scope", default="typical", choices=["typical", "baseline", "random", "all"])
    parser.add_argument("--layout-ids", nargs="*", help="Specific layout ids, e.g. L0000 L0001.")
    parser.add_argument("--limit", type=int, help="Optional limit after scope filtering.")
    parser.add_argument("--max-workers", type=int, default=max(1, min(4, (os.cpu_count() or 2) // 2)))
    parser.add_argument("--force", action="store_true", help="Rerun even if a successful run already exists.")
    parser.add_argument("--dry-run", action="store_true", help="Only write the planned manifest.")
    parser.add_argument("--keep-idf-copy", action="store_true")
    parser.add_argument("--energyplus-exe", type=Path, default=DEFAULT_ENERGYPLUS_EXE)
    parser.add_argument("--epw", type=Path, default=DEFAULT_EPW)
    parser.add_argument("--run-root", type=Path, default=DEFAULT_RUN_ROOT)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    energyplus_exe = args.energyplus_exe
    epw = args.epw
    run_root = args.run_root

    if not energyplus_exe.exists():
        raise FileNotFoundError(f"EnergyPlus executable not found: {energyplus_exe}")
    if not epw.exists():
        raise FileNotFoundError(f"EPW file not found: {epw}")

    layouts = read_layouts(LAYOUTS_CSV)
    layout_ids = set(args.layout_ids) if args.layout_ids else None
    selected = choose_layouts(layouts, args.scope, layout_ids, args.limit)
    weather_path = prepare_common_weather(epw, run_root)
    runs = build_layout_runs(selected, run_root, args.scope)

    planned_rows = [
        {
            "layout_id": run.layout_id,
            "layout_name": run.layout_name,
            "sample_type": run.sample_type,
            "N_tree": run.n_tree,
            "run_dir": str(run.run_dir),
            "status": "planned",
            "return_code": "",
            "runtime_sec": "",
        }
        for run in runs
    ]
    manifest_path = TABLE_DIR / f"eplus_run_manifest_{args.scope}.csv"
    write_manifest(planned_rows, manifest_path)

    print(f"Selected {len(runs)} layout(s) for scope={args.scope}.")
    print(f"EnergyPlus: {energyplus_exe}")
    print(f"Weather copy: {weather_path}")
    print(f"Run root: {run_root / args.scope}")
    print(f"Manifest: {manifest_path}")
    if args.dry_run:
        print("Dry run complete.")
        return

    results: list[dict[str, str | int | float]] = []
    with ProcessPoolExecutor(max_workers=args.max_workers) as executor:
        futures = {
            executor.submit(
                run_one_simulation,
                run,
                str(energyplus_exe),
                str(weather_path),
                args.force,
                args.keep_idf_copy,
            ): run
            for run in runs
        }
        for future in as_completed(futures):
            run = futures[future]
            try:
                result = future.result()
            except Exception as exc:  # noqa: BLE001 - keep batch running and report failures.
                result = {
                    "layout_id": run.layout_id,
                    "layout_name": run.layout_name,
                    "sample_type": run.sample_type,
                    "N_tree": run.n_tree,
                    "run_dir": str(run.run_dir),
                    "status": f"exception: {exc}",
                    "return_code": -1,
                    "runtime_sec": "",
                }
            results.append(result)
            print(
                f"[{len(results):03d}/{len(runs):03d}] "
                f"{result['layout_id']} {result['status']} "
                f"({result['runtime_sec']} s)"
            )
            write_manifest(sorted(results, key=lambda row: str(row["layout_id"])), manifest_path)

    failures = [row for row in results if row["status"] != "success" and row["status"] != "skipped_success_exists"]
    print(f"Completed {len(results)} run(s), failures={len(failures)}.")
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
