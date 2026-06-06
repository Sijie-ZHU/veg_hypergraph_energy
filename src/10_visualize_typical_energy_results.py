"""Plot first diagnostic EnergyPlus results for typical vegetation layouts.

Outputs:
- outputs/figures/typical_energy_delta_overview.png
- outputs/figures/typical_energy_delta_overview.pdf
"""

from __future__ import annotations

import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[1]
RESULTS_CSV = PROJECT_ROOT / "outputs" / "tables" / "eplus_results_typical.csv"
FIG_DIR = PROJECT_ROOT / "outputs" / "figures"


def read_results(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def as_float(row: dict[str, str], key: str) -> float:
    return float(row[key]) if row.get(key) not in (None, "") else 0.0


def plot_energy_delta_overview() -> tuple[Path, Path]:
    rows = [row for row in read_results(RESULTS_CSV) if row["layout_id"] != "L0000"]
    rows = sorted(rows, key=lambda row: row["layout_id"])

    labels = [row["layout_id"] for row in rows]
    x = np.arange(len(rows))
    cooling = np.array([as_float(row, "annual_cooling_kwh_pct_change") for row in rows])
    heating = np.array([as_float(row, "annual_heating_kwh_pct_change") for row in rows])
    total = np.array([as_float(row, "annual_total_hvac_kwh_pct_change") for row in rows])
    peak = np.array([as_float(row, "peak_cooling_kw_pct_change") for row in rows])

    fig, axes = plt.subplots(4, 1, figsize=(16.0, 11.5), dpi=300, sharex=True)
    series = [
        ("Annual cooling load", cooling, "#0072B2"),
        ("Annual heating load", heating, "#D55E00"),
        ("Annual total HVAC load", total, "#009E73"),
        ("Peak cooling load", peak, "#6A51A3"),
    ]

    for ax, (title, values, color) in zip(axes, series):
        colors = np.where(values <= 0.0, color, "#8f8f8f")
        ax.bar(x, values, color=colors, edgecolor="white", linewidth=0.4)
        ax.axhline(0.0, color="#222222", linewidth=0.8)
        ax.set_ylabel("Change vs.\nno-tree (%)", fontsize=11)
        ax.set_title(title, loc="left", fontsize=13, fontweight="bold", pad=6)
        ax.grid(axis="y", linestyle="--", linewidth=0.5, alpha=0.35)
        ax.tick_params(axis="y", labelsize=10)
        y_min, y_max = ax.get_ylim()
        ax.set_ylim(min(y_min, values.min() - 1.0), max(y_max, values.max() + 1.0))

    axes[-1].set_xticks(x)
    axes[-1].set_xticklabels(labels, rotation=45, ha="right", fontsize=10)
    axes[-1].set_xlabel("Typical layout ID", fontsize=12)
    fig.tight_layout(h_pad=1.25)

    FIG_DIR.mkdir(parents=True, exist_ok=True)
    png = FIG_DIR / "typical_energy_delta_overview.png"
    pdf = FIG_DIR / "typical_energy_delta_overview.pdf"
    fig.savefig(png, bbox_inches="tight")
    fig.savefig(pdf, bbox_inches="tight")
    plt.close(fig)
    return png, pdf


def main() -> None:
    png, pdf = plot_energy_delta_overview()
    print(f"Wrote typical energy delta PNG to: {png}")
    print(f"Wrote typical energy delta PDF to: {pdf}")


if __name__ == "__main__":
    main()
