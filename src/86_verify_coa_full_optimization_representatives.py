"""EnergyPlus verification for CoA surrogate-optimized representative layouts."""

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

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_81 = PROJECT_ROOT / "src" / "81_coa_complex_applicability_demo.py"
SRC_83 = PROJECT_ROOT / "src" / "83_prepare_coa_full_method_samples.py"

DATA_DIR = PROJECT_ROOT / "data" / "complex_geometry" / "coa_full_method"
REPRESENTATIVES_CSV = PROJECT_ROOT / "outputs" / "tables" / "coa_full_optimization_representatives.csv"
TRAIN_RESULTS_CSV = PROJECT_ROOT / "outputs" / "tables" / "coa_full_eplus_results.csv"
IDF_DIR = DATA_DIR / "optimization_representative_idfs"
RUN_ROOT = Path(r"E:\eplus_runs\coa_full_optimization_representatives_orientation_patterns_601")
TABLE_DIR = PROJECT_ROOT / "outputs" / "tables"
RUN_MANIFEST_CSV = TABLE_DIR / "coa_full_optimization_verification_run_manifest.csv"
VERIFY_RESULTS_CSV = TABLE_DIR / "coa_full_optimization_verification_results.csv"
FIG_PATH = PROJECT_ROOT / "outputs" / "figures" / "nature_coa_full_optimization_verification.png"

MAX_WORKERS = 4
J_TO_KWH = 1.0 / 3_600_000.0


def load_coa_module():
    spec = importlib.util.spec_from_file_location("coa_verify_base", SRC_81)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot load {SRC_81}")
    module = importlib.util.module_from_spec(spec)
    sys.modules["coa_verify_base"] = module
    spec.loader.exec_module(module)
    return module


coa = load_coa_module()
prep = None


def load_prep_module():
    spec = importlib.util.spec_from_file_location("coa_verify_sample_preparation", SRC_83)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot load {SRC_83}")
    module = importlib.util.module_from_spec(spec)
    sys.modules["coa_verify_sample_preparation"] = module
    spec.loader.exec_module(module)
    return module


prep = load_prep_module()


def configure_style() -> None:
    plt.rcParams.update(
        {
            "figure.dpi": 300,
            "savefig.dpi": 300,
            "font.family": "Arial",
            "axes.titlesize": 9.6,
            "axes.labelsize": 8.8,
            "xtick.labelsize": 7.8,
            "ytick.labelsize": 7.8,
            "legend.fontsize": 7.4,
            "axes.linewidth": 0.75,
            "grid.color": "#e9e9e9",
            "grid.linewidth": 0.5,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def successful_run(run_dir: Path) -> bool:
    end = run_dir / "eplusout.end"
    sql = run_dir / "eplusout.sql"
    if not end.exists() or not sql.exists():
        return False
    return "EnergyPlus Completed Successfully" in end.read_text(encoding="utf-8", errors="ignore")


def selected_candidates_from_row(row: dict[str, object], candidates: list[object]) -> list[object]:
    selected_ids = {
        key.removeprefix("z_")
        for key, value in row.items()
        if str(key).startswith("z_") and int(float(value or 0)) == 1
    }
    by_id = {candidate.position_id: candidate for candidate in candidates}
    return [by_id[position_id] for position_id in sorted(selected_ids) if position_id in by_id]


def write_idfs(reps: pd.DataFrame) -> pd.DataFrame:
    IDF_DIR.mkdir(parents=True, exist_ok=True)
    candidates = prep.load_candidates()
    base_text = coa.ensure_outputs(coa.SOURCE_IDF.read_text(encoding="utf-8", errors="ignore"))
    rows = []
    for row in reps.to_dict(orient="records"):
        selected = selected_candidates_from_row(row, candidates)
        out_path = IDF_DIR / f"{row['layout_id']}_{coa.sanitize_filename(str(row['layout_name']))}.idf"
        out_path.write_text(coa.append_tree_shading(base_text, row, selected), encoding="utf-8")
        rows.append(
            {
                "layout_id": row["layout_id"],
                "layout_name": row["layout_name"],
                "representative_type": row["representative_type"],
                "N_tree": int(row["N_tree"]),
                "idf_path": str(out_path),
                "shading_surface_count": len(selected) * 2,
            }
        )
    return pd.DataFrame(rows)


def run_one(row: dict[str, object]) -> dict[str, object]:
    layout_id = str(row["layout_id"])
    layout_name = str(row["layout_name"])
    source_idf = Path(str(row["idf_path"]))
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
    if not successful_run(run_dir):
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
                    "source_idf": str(source_idf),
                    "run_dir": str(run_dir),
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
        "representative_type": row["representative_type"],
        "N_tree": int(row["N_tree"]),
        "run_dir": str(run_dir),
        "status": status,
        "return_code": return_code,
        "runtime_sec": round(time.time() - start, 2),
    }


def run_energyplus(manifest: pd.DataFrame) -> pd.DataFrame:
    RUN_ROOT.mkdir(parents=True, exist_ok=True)
    weather = RUN_ROOT / "weather.epw"
    if not weather.exists() or weather.stat().st_size != coa.SOURCE_EPW.stat().st_size:
        shutil.copy2(coa.SOURCE_EPW, weather)
    rows = []
    with cf.ProcessPoolExecutor(max_workers=MAX_WORKERS) as executor:
        future_map = {executor.submit(run_one, row): row for row in manifest.to_dict(orient="records")}
        for future in cf.as_completed(future_map):
            row = future.result()
            print(f"{row['layout_id']} {row['status']} {row['runtime_sec']}s")
            rows.append(row)
    out = pd.DataFrame(rows).sort_values("layout_id")
    out.to_csv(RUN_MANIFEST_CSV, index=False, encoding="utf-8-sig")
    return out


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


def peak_variable_kw(cur: sqlite3.Cursor, variable_name: str) -> float:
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
    return float(row[0] or 0.0) * J_TO_KWH if row else 0.0


def extract_results(run_df: pd.DataFrame, reps: pd.DataFrame) -> pd.DataFrame:
    base = pd.read_csv(TRAIN_RESULTS_CSV)
    baseline = base[base["layout_id"].eq("CF000")].iloc[0]
    rows = []
    for run in run_df.to_dict(orient="records"):
        con = sqlite3.connect(Path(str(run["run_dir"])) / "eplusout.sql")
        cur = con.cursor()
        cooling = sum_variable_kwh(cur, coa.COOLING_VAR)
        heating = sum_variable_kwh(cur, coa.HEATING_VAR)
        peak = peak_variable_kw(cur, coa.COOLING_VAR)
        con.close()
        rows.append(
            {
                **{k: run[k] for k in ["layout_id", "layout_name", "representative_type", "N_tree", "run_dir"]},
                "verified_annual_cooling_kwh_pct_change": (cooling - baseline["annual_cooling_kwh"]) / baseline["annual_cooling_kwh"] * 100.0,
                "verified_annual_heating_kwh_pct_change": (heating - baseline["annual_heating_kwh"]) / baseline["annual_heating_kwh"] * 100.0,
                "verified_annual_total_hvac_kwh_pct_change": (cooling + heating - baseline["annual_total_hvac_kwh"]) / baseline["annual_total_hvac_kwh"] * 100.0,
                "verified_peak_cooling_kw_pct_change": (peak - baseline["peak_cooling_kw"]) / baseline["peak_cooling_kw"] * 100.0,
            }
        )
    out = pd.DataFrame(rows).merge(
        reps[
            [
                "layout_id",
                "pred_annual_cooling_kwh_pct_change",
                "pred_annual_heating_kwh_pct_change",
                "pred_annual_total_hvac_kwh_pct_change",
                "pred_peak_cooling_kw_pct_change",
                "is_pareto",
            ]
        ],
        on="layout_id",
        how="left",
    )
    out.to_csv(VERIFY_RESULTS_CSV, index=False, encoding="utf-8-sig")
    return out


def plot_results(results: pd.DataFrame) -> None:
    configure_style()
    fig, axes = plt.subplots(1, 2, figsize=(8.2, 3.25), dpi=300, gridspec_kw={"width_ratios": [1.0, 1.45], "wspace": 0.62})
    ax = axes[0]
    ax.scatter(results["verified_annual_total_hvac_kwh_pct_change"], results["pred_annual_total_hvac_kwh_pct_change"], s=32, color="#7DAA92", edgecolors="white", linewidths=0.45, label="Total HVAC")
    ax.scatter(results["verified_peak_cooling_kw_pct_change"], results["pred_peak_cooling_kw_pct_change"], s=32, color="#6A8BB8", edgecolors="white", linewidths=0.45, label="Peak cooling")
    vmin = min(results["verified_annual_total_hvac_kwh_pct_change"].min(), results["verified_peak_cooling_kw_pct_change"].min()) - 0.2
    vmax = max(results["verified_annual_total_hvac_kwh_pct_change"].max(), results["verified_peak_cooling_kw_pct_change"].max()) + 0.2
    ax.plot([vmin, vmax], [vmin, vmax], "--", color="#333333", linewidth=0.8)
    ax.set_xlim(vmin, vmax)
    ax.set_ylim(vmin, vmax)
    ax.set_xlabel("EnergyPlus verified change (%)")
    ax.set_ylabel("Surrogate predicted change (%)")
    ax.set_title("Prediction verification")
    ax.legend(frameon=False)
    ax.grid(True)
    ax.text(-0.18, 1.04, "a", transform=ax.transAxes, fontweight="bold", fontsize=11)

    ax = axes[1]
    y = np.arange(len(results))
    ax.barh(y, -results["verified_annual_total_hvac_kwh_pct_change"], height=0.55, color="#7DAA92", label="Total HVAC")
    ax.barh(y, -results["verified_peak_cooling_kw_pct_change"], height=0.25, color="#6A8BB8", label="Peak cooling")
    ax.set_yticks(y)
    label_map = {
        "Total optimum": "Total opt.",
        "Peak optimum": "Peak opt.",
        "Cost-balanced": "Cost-bal.",
        "Heating-preserving": "Heat-pres.",
    }
    labels = [f"{label_map.get(r.representative_type, r.representative_type)}\n{r.layout_id}, N={int(r.N_tree)}" for r in results.itertuples()]
    ax.set_yticklabels(labels, fontsize=6.8)
    ax.invert_yaxis()
    ax.set_xlabel("Verified reduction (%)")
    ax.set_title("EnergyPlus-verified optimized layouts")
    ax.legend(frameon=False, loc="upper right")
    ax.grid(axis="x")
    ax.text(-0.16, 1.04, "b", transform=ax.transAxes, fontweight="bold", fontsize=11)

    FIG_PATH.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG_PATH, dpi=450, bbox_inches="tight")
    fig.savefig(FIG_PATH.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(FIG_PATH.with_suffix(".svg"), bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    reps = pd.read_csv(REPRESENTATIVES_CSV)
    manifest = write_idfs(reps)
    run_df = run_energyplus(manifest)
    failed = run_df[run_df["status"].eq("failed")]
    if len(failed):
        raise RuntimeError(f"{len(failed)} verification runs failed")
    results = extract_results(run_df, reps)
    plot_results(results)
    print(VERIFY_RESULTS_CSV)
    print(FIG_PATH)
    print(results[["representative_type", "layout_id", "N_tree", "verified_annual_total_hvac_kwh_pct_change", "verified_peak_cooling_kw_pct_change", "verified_annual_heating_kwh_pct_change"]].to_string(index=False))


if __name__ == "__main__":
    main()
