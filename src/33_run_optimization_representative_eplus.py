"""Run annual EnergyPlus verification for surrogate-selected representative layouts.

The representative table has 20 design-role rows, but some roles share the
same layout. EnergyPlus is therefore run once per unique layout, and the final
prediction-vs-EnergyPlus table maps the simulated results back to all 20
representative roles.

Outputs:
- data/simulation_idfs_optimization_representatives/*.idf
- outputs/tables/optimization_representative_idf_manifest.csv
- outputs/tables/eplus_run_manifest_optimization_representatives.csv
- outputs/tables/eplus_results_optimization_representatives.csv
- outputs/tables/eplus_zone_results_optimization_representatives.csv
- outputs/tables/optimization_representative_prediction_vs_eplus.csv
- outputs/reports/optimization_representative_eplus_summary.md
"""

from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
DATA_DIR = PROJECT_ROOT / "data"
TABLE_DIR = PROJECT_ROOT / "outputs" / "tables"
REPORT_DIR = PROJECT_ROOT / "outputs" / "reports"

BASE_IDF = DATA_DIR / "prototype" / "medium_office_base.idf"
REPRESENTATIVES_CSV = TABLE_DIR / "optimization_representative_layouts.csv"
BASELINE_RESULTS_CSV = TABLE_DIR / "eplus_results_all_samples.csv"
BASELINE_ZONE_RESULTS_CSV = TABLE_DIR / "eplus_zone_results_all_samples.csv"
OUTPUT_IDF_DIR = DATA_DIR / "simulation_idfs_optimization_representatives"
IDF_MANIFEST_CSV = TABLE_DIR / "optimization_representative_idf_manifest.csv"

SCOPE = "optimization_representatives"
RUN_MANIFEST_CSV = TABLE_DIR / f"eplus_run_manifest_{SCOPE}.csv"
BUILDING_RESULTS_CSV = TABLE_DIR / f"eplus_results_{SCOPE}.csv"
ZONE_RESULTS_CSV = TABLE_DIR / f"eplus_zone_results_{SCOPE}.csv"
PREDICTION_COMPARISON_CSV = TABLE_DIR / "optimization_representative_prediction_vs_eplus.csv"
REPORT_PATH = REPORT_DIR / "optimization_representative_eplus_summary.md"

DEFAULT_ENERGYPLUS_EXE = Path(r"E:\EnergyPlusV22-1-0\energyplus.exe")
DEFAULT_EPW = Path(r"E:\能耗优化\TMYx\CHN_JS_Nanjing.582380_TMYx.2009-2023.epw")
DEFAULT_RUN_ROOT = Path(r"E:\eplus_runs")

BUILDING_METRICS = [
    "annual_cooling_kwh",
    "annual_heating_kwh",
    "annual_total_hvac_kwh",
    "peak_cooling_kw",
    "peak_heating_kw",
]

PREDICTED_TARGETS = [
    "pred_annual_cooling_kwh_pct_change",
    "pred_annual_heating_kwh_pct_change",
    "pred_annual_total_hvac_kwh_pct_change",
    "pred_peak_cooling_kw_pct_change",
]


def load_module(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot import module from {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


tree_idf_mod = load_module(SRC_DIR / "05_generate_tree_shading_idfs.py", "tree_idf_for_optimization_representatives")
run_mod = load_module(SRC_DIR / "08_run_energyplus_batch.py", "run_eplus_for_optimization_representatives")
extract_mod = load_module(SRC_DIR / "09_extract_energyplus_results.py", "extract_eplus_for_optimization_representatives")


def unique_representatives() -> pd.DataFrame:
    reps = pd.read_csv(REPRESENTATIVES_CSV)
    unique = reps.drop_duplicates(subset=["layout_id"]).copy()
    unique = unique.sort_values(["N_tree", "layout_id"]).reset_index(drop=True)
    return unique


def selected_ids_from_layout(layout: dict[str, object], candidates: list[object]) -> list[str]:
    selected = []
    for candidate in candidates:
        if int(layout.get(f"z_{candidate.position_id}", 0)) == 1:
            selected.append(candidate.position_id)
    return selected


def write_csv(path: Path, rows: list[dict[str, object]], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def generate_idfs(representatives: pd.DataFrame) -> pd.DataFrame:
    if not BASE_IDF.exists():
        raise FileNotFoundError(f"Base IDF not found: {BASE_IDF}")
    candidates = tree_idf_mod.load_candidates()
    candidates_by_id = {candidate.position_id: candidate for candidate in candidates}
    base_text = BASE_IDF.read_text(encoding="utf-8", errors="ignore")
    OUTPUT_IDF_DIR.mkdir(parents=True, exist_ok=True)

    rows: list[dict[str, object]] = []
    for _, rep in representatives.iterrows():
        layout = rep.to_dict()
        selected_ids = selected_ids_from_layout(layout, candidates)
        selected = [candidates_by_id[position_id] for position_id in selected_ids]
        idf_text = tree_idf_mod.append_tree_shading(base_text, layout, selected)
        filename = f"{layout['layout_id']}_{tree_idf_mod.sanitize_filename(layout['layout_name'])}.idf"
        idf_path = OUTPUT_IDF_DIR / filename
        idf_path.write_text(idf_text, encoding="utf-8")
        rows.append(
            {
                "layout_id": layout["layout_id"],
                "layout_name": layout["layout_name"],
                "sample_type": layout["sample_type"],
                "N_tree": int(layout["N_tree"]),
                "tree_position_ids": " ".join(selected_ids),
                "idf_path": str(idf_path),
                "tree_count": len(selected_ids),
                "canopy_model": tree_idf_mod.CANOPY_MODEL_NAME,
                "canopy_faces_per_tree": tree_idf_mod.canopy_face_count(),
                "shading_surface_count": len(selected_ids) * tree_idf_mod.canopy_face_count(),
            }
        )

    idf_manifest = pd.DataFrame(rows)
    idf_manifest.to_csv(IDF_MANIFEST_CSV, index=False, encoding="utf-8-sig")
    return idf_manifest


def build_runs(idf_manifest: pd.DataFrame, run_root: Path) -> list[object]:
    runs = []
    for _, row in idf_manifest.iterrows():
        run_dir = run_root / SCOPE / f"{row['layout_id']}_{run_mod.safe_name(row['layout_name'])}"
        runs.append(
            run_mod.LayoutRun(
                layout_id=str(row["layout_id"]),
                layout_name=str(row["layout_name"]),
                sample_type=str(row["sample_type"]),
                n_tree=int(row["N_tree"]),
                source_idf=Path(row["idf_path"]),
                run_dir=run_dir,
            )
        )
    return runs


def write_run_manifest(rows: list[dict[str, object]]) -> None:
    run_mod.write_manifest(rows, RUN_MANIFEST_CSV)


def run_energyplus(
    idf_manifest: pd.DataFrame,
    energyplus_exe: Path,
    epw: Path,
    run_root: Path,
    max_workers: int,
    force: bool,
    keep_idf_copy: bool,
) -> pd.DataFrame:
    if not energyplus_exe.exists():
        raise FileNotFoundError(f"EnergyPlus executable not found: {energyplus_exe}")
    if not epw.exists():
        raise FileNotFoundError(f"EPW file not found: {epw}")

    weather_path = run_mod.prepare_common_weather(epw, run_root)
    runs = build_runs(idf_manifest, run_root)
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
    write_run_manifest(planned_rows)

    print(f"Running {len(runs)} unique representative layout(s) with {max_workers} worker(s).", flush=True)
    print(f"EnergyPlus: {energyplus_exe}", flush=True)
    print(f"Weather: {weather_path}", flush=True)
    print(f"Run root: {run_root / SCOPE}", flush=True)

    results: list[dict[str, object]] = []
    with ProcessPoolExecutor(max_workers=max_workers) as executor:
        futures = {
            executor.submit(
                run_mod.run_one_simulation,
                run,
                str(energyplus_exe),
                str(weather_path),
                force,
                keep_idf_copy,
            ): run
            for run in runs
        }
        for future in as_completed(futures):
            run = futures[future]
            try:
                result = future.result()
            except Exception as exc:  # noqa: BLE001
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
            results_sorted = sorted(results, key=lambda row: str(row["layout_id"]))
            write_run_manifest(results_sorted)
            print(
                f"[{len(results):02d}/{len(runs):02d}] "
                f"{result['layout_id']} {result['status']} ({result['runtime_sec']} s)",
                flush=True,
            )

    manifest = pd.DataFrame(sorted(results, key=lambda row: str(row["layout_id"])))
    failures = manifest[~manifest["status"].isin(["success", "skipped_success_exists"])]
    if not failures.empty:
        raise RuntimeError(f"{len(failures)} EnergyPlus run(s) failed. See {RUN_MANIFEST_CSV}")
    return manifest


def baseline_building_row() -> pd.Series:
    baseline = pd.read_csv(BASELINE_RESULTS_CSV)
    row = baseline[baseline["layout_id"] == "L0000"]
    if row.empty:
        raise ValueError(f"Could not find L0000 baseline in {BASELINE_RESULTS_CSV}")
    return row.iloc[0]


def attach_building_deltas(row: dict[str, object], baseline: pd.Series) -> dict[str, object]:
    out = row.copy()
    for metric in BUILDING_METRICS:
        value = float(out[metric])
        base = float(baseline[metric])
        out[f"{metric}_delta"] = value - base
        out[f"{metric}_pct_change"] = ((value - base) / base * 100.0) if base else 0.0
    return out


def extract_building_results(manifest: pd.DataFrame) -> pd.DataFrame:
    baseline = baseline_building_row()
    rows = []
    for _, run in manifest.sort_values("layout_id").iterrows():
        if run["status"] not in {"success", "skipped_success_exists"}:
            continue
        sql_path = Path(run["run_dir"]) / "eplusout.sql"
        building_metrics, _ = extract_mod.extract_one(sql_path)
        common = {
            "layout_id": run["layout_id"],
            "layout_name": run["layout_name"],
            "sample_type": run["sample_type"],
            "N_tree": int(run["N_tree"]),
            "run_dir": run["run_dir"],
        }
        rows.append(attach_building_deltas({**common, **building_metrics}, baseline))

    ordered_fields = [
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
    result = pd.DataFrame(rows)
    result = result[[col for col in ordered_fields if col in result.columns]]
    result.to_csv(BUILDING_RESULTS_CSV, index=False, encoding="utf-8-sig")
    return result


def pct_delta(value: float, baseline: float) -> float:
    return ((value - baseline) / baseline * 100.0) if baseline else 0.0


def extract_zone_results(manifest: pd.DataFrame) -> pd.DataFrame:
    baseline_zones = pd.read_csv(BASELINE_ZONE_RESULTS_CSV)
    baseline_zones = baseline_zones[baseline_zones["layout_id"] == "L0000"].copy()
    baseline_by_zone = baseline_zones.set_index("zone")
    rows: list[dict[str, object]] = []

    for _, run in manifest.sort_values("layout_id").iterrows():
        if run["status"] not in {"success", "skipped_success_exists"}:
            continue
        sql_path = Path(run["run_dir"]) / "eplusout.sql"
        _, zone_metrics = extract_mod.extract_one(sql_path)
        for zone_row in zone_metrics:
            zone = zone_row["zone"]
            common = {
                "layout_id": run["layout_id"],
                "layout_name": run["layout_name"],
                "sample_type": run["sample_type"],
                "N_tree": int(run["N_tree"]),
                "run_dir": run["run_dir"],
            }
            out = {**common, **zone_row}
            if zone in baseline_by_zone.index:
                base = baseline_by_zone.loc[zone]
                for metric in ["zone_cooling_kwh", "zone_heating_kwh", "zone_total_hvac_kwh"]:
                    out[f"{metric}_delta"] = float(out[metric]) - float(base[metric])
                    out[f"{metric}_pct_change"] = pct_delta(float(out[metric]), float(base[metric]))
            rows.append(out)

    result = pd.DataFrame(rows)
    result.to_csv(ZONE_RESULTS_CSV, index=False, encoding="utf-8-sig")
    return result


def prediction_vs_eplus(building_results: pd.DataFrame) -> pd.DataFrame:
    reps = pd.read_csv(REPRESENTATIVES_CSV)
    actual_cols = [
        "layout_id",
        "annual_cooling_kwh_pct_change",
        "annual_heating_kwh_pct_change",
        "annual_total_hvac_kwh_pct_change",
        "peak_cooling_kw_pct_change",
        "annual_cooling_kwh",
        "annual_heating_kwh",
        "annual_total_hvac_kwh",
        "peak_cooling_kw",
        "peak_cooling_time",
        "sql_warning_count",
        "sql_severe_count",
        "run_dir",
    ]
    merged = reps.merge(building_results[actual_cols], on="layout_id", how="left", suffixes=("_pred", "_eplus"))
    pairs = [
        ("annual_cooling_kwh_pct_change", "pred_annual_cooling_kwh_pct_change"),
        ("annual_heating_kwh_pct_change", "pred_annual_heating_kwh_pct_change"),
        ("annual_total_hvac_kwh_pct_change", "pred_annual_total_hvac_kwh_pct_change"),
        ("peak_cooling_kw_pct_change", "pred_peak_cooling_kw_pct_change"),
    ]
    for actual_col, pred_col in pairs:
        merged[f"error_{actual_col}"] = merged[actual_col] - merged[pred_col]
        merged[f"abs_error_{actual_col}"] = merged[f"error_{actual_col}"].abs()
    merged.to_csv(PREDICTION_COMPARISON_CSV, index=False, encoding="utf-8-sig")
    return merged


def metric_errors(unique_comparison: pd.DataFrame) -> dict[str, float]:
    metrics = {}
    pairs = [
        ("annual_cooling_kwh_pct_change", "pred_annual_cooling_kwh_pct_change", "cooling"),
        ("annual_heating_kwh_pct_change", "pred_annual_heating_kwh_pct_change", "heating"),
        ("annual_total_hvac_kwh_pct_change", "pred_annual_total_hvac_kwh_pct_change", "total_hvac"),
        ("peak_cooling_kw_pct_change", "pred_peak_cooling_kw_pct_change", "peak_cooling"),
    ]
    for actual_col, pred_col, label in pairs:
        error = unique_comparison[actual_col] - unique_comparison[pred_col]
        metrics[f"{label}_mae_pct_point"] = float(error.abs().mean())
        metrics[f"{label}_rmse_pct_point"] = float(np.sqrt(np.mean(error**2)))
    return metrics


def write_report(building_results: pd.DataFrame, comparison: pd.DataFrame, manifest: pd.DataFrame) -> None:
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    unique_comp = comparison.drop_duplicates(subset=["layout_id"]).copy()
    errors = metric_errors(unique_comp)
    best_total = building_results.loc[building_results["annual_total_hvac_kwh_pct_change"].idxmin()]
    best_peak = building_results.loc[building_results["peak_cooling_kw_pct_change"].idxmin()]
    best_heating = building_results.loc[building_results["annual_heating_kwh_pct_change"].idxmin()]
    runtime = pd.to_numeric(manifest["runtime_sec"], errors="coerce")

    lines = [
        "# EnergyPlus verification of optimization representatives",
        "",
        f"- Representative-role rows: {len(comparison)}.",
        f"- Unique layouts simulated: {building_results['layout_id'].nunique()}.",
        f"- Successful EnergyPlus runs: {manifest['status'].isin(['success', 'skipped_success_exists']).sum()} / {len(manifest)}.",
        f"- Runtime: mean {runtime.mean():.1f} s, median {runtime.median():.1f} s, max {runtime.max():.1f} s per unique layout.",
        "",
        "## Best EnergyPlus-verified layouts",
        "",
        f"- Lowest total HVAC: {best_total['layout_id']} ({best_total['layout_name']}), N={int(best_total['N_tree'])}, total {best_total['annual_total_hvac_kwh_pct_change']:.3f}%, peak {best_total['peak_cooling_kw_pct_change']:.3f}%, heating {best_total['annual_heating_kwh_pct_change']:.3f}%.",
        f"- Lowest peak cooling: {best_peak['layout_id']} ({best_peak['layout_name']}), N={int(best_peak['N_tree'])}, total {best_peak['annual_total_hvac_kwh_pct_change']:.3f}%, peak {best_peak['peak_cooling_kw_pct_change']:.3f}%, heating {best_peak['annual_heating_kwh_pct_change']:.3f}%.",
        f"- Heating-preserving among representatives: {best_heating['layout_id']} ({best_heating['layout_name']}), N={int(best_heating['N_tree'])}, total {best_heating['annual_total_hvac_kwh_pct_change']:.3f}%, peak {best_heating['peak_cooling_kw_pct_change']:.3f}%, heating {best_heating['annual_heating_kwh_pct_change']:.3f}%.",
        "",
        "## Surrogate error on verified representative layouts",
        "",
        f"- Cooling MAE: {errors['cooling_mae_pct_point']:.3f} percentage points.",
        f"- Heating MAE: {errors['heating_mae_pct_point']:.3f} percentage points.",
        f"- Total HVAC MAE: {errors['total_hvac_mae_pct_point']:.3f} percentage points.",
        f"- Peak cooling MAE: {errors['peak_cooling_mae_pct_point']:.3f} percentage points.",
        "",
        "## Output files",
        "",
        f"- Building results: `{BUILDING_RESULTS_CSV}`",
        f"- Zone results: `{ZONE_RESULTS_CSV}`",
        f"- Prediction comparison: `{PREDICTION_COMPARISON_CSV}`",
    ]
    REPORT_PATH.write_text("\n".join(lines), encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--energyplus-exe", type=Path, default=DEFAULT_ENERGYPLUS_EXE)
    parser.add_argument("--epw", type=Path, default=DEFAULT_EPW)
    parser.add_argument("--run-root", type=Path, default=DEFAULT_RUN_ROOT)
    parser.add_argument("--max-workers", type=int, default=max(1, min(4, (os.cpu_count() or 2) // 2)))
    parser.add_argument("--force", action="store_true", help="Rerun successful existing simulations.")
    parser.add_argument("--keep-idf-copy", action="store_true")
    parser.add_argument("--skip-run", action="store_true", help="Extract from the current manifest without launching EnergyPlus.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    TABLE_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    representatives = unique_representatives()
    print(f"Representative roles: {len(pd.read_csv(REPRESENTATIVES_CSV))}", flush=True)
    print(f"Unique layouts to simulate: {len(representatives)}", flush=True)

    idf_manifest = generate_idfs(representatives)
    print(f"Wrote representative IDFs: {len(idf_manifest)} to {OUTPUT_IDF_DIR}", flush=True)

    if args.skip_run:
        manifest = pd.read_csv(RUN_MANIFEST_CSV)
    else:
        manifest = run_energyplus(
            idf_manifest=idf_manifest,
            energyplus_exe=args.energyplus_exe,
            epw=args.epw,
            run_root=args.run_root,
            max_workers=args.max_workers,
            force=args.force,
            keep_idf_copy=args.keep_idf_copy,
        )

    building_results = extract_building_results(manifest)
    zone_results = extract_zone_results(manifest)
    comparison = prediction_vs_eplus(building_results)
    write_report(building_results, comparison, manifest)

    print(f"Wrote building results: {BUILDING_RESULTS_CSV}", flush=True)
    print(f"Wrote zone results: {ZONE_RESULTS_CSV} ({len(zone_results)} rows)", flush=True)
    print(f"Wrote prediction comparison: {PREDICTION_COMPARISON_CSV}", flush=True)
    print(f"Wrote report: {REPORT_PATH}", flush=True)


if __name__ == "__main__":
    start_time = time.time()
    main()
    print(f"Total elapsed: {time.time() - start_time:.1f} s", flush=True)
