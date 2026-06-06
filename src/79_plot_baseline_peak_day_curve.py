"""Plot the no-tree baseline peak-cooling day diagnostic curves.

The figure explains why the annual peak cooling load occurs in the morning by
combining building cooling load, zone-group load, window solar gain, and weather
on the peak day.
"""

from __future__ import annotations

import csv
import sqlite3
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
RUN_DIR = Path(r"E:\eplus_runs\typical\L0000_no_tree")
SQL_PATH = RUN_DIR / "eplusout.sql"
WEATHER_PATH = Path(r"E:\eplus_runs\_weather\CHN_JS_Nanjing.582380_TMYx.2009-2023.epw")
FIG_DIR = PROJECT_ROOT / "outputs" / "figures"
TABLE_DIR = PROJECT_ROOT / "outputs" / "tables"

COOLING_VAR = "Zone Ideal Loads Zone Total Cooling Energy"
HEATING_VAR = "Zone Ideal Loads Zone Total Heating Energy"
WINDOW_SOLAR_VAR = "Surface Window Transmitted Solar Radiation Energy"

FACADES = ["South", "East", "North", "West"]
ZONE_GROUPS = ["Core", "South", "East", "North", "West"]

COLORS = {
    "black": "#222222",
    "grey": "#8C8C8C",
    "light_grey": "#EAEAEA",
    "blue": "#5B7DBB",
    "green": "#5A9B73",
    "gold": "#D8B45D",
    "rose": "#B9828A",
    "teal": "#6DB7B2",
    "purple": "#A894C7",
    "orange": "#CF8A4A",
}

FACADE_COLORS = {
    "South": COLORS["blue"],
    "East": COLORS["green"],
    "North": COLORS["purple"],
    "West": COLORS["rose"],
}

ZONE_COLORS = {
    "Core": "#B8A7D6",
    "South": "#8EABD4",
    "East": "#7FB58E",
    "North": "#C8B0D8",
    "West": "#C7838A",
}


def set_style() -> None:
    mpl.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans", "sans-serif"],
            "svg.fonttype": "none",
            "pdf.fonttype": 42,
            "font.size": 9,
            "axes.titlesize": 10,
            "axes.labelsize": 9,
            "xtick.labelsize": 8,
            "ytick.labelsize": 8,
            "legend.fontsize": 7.5,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.linewidth": 0.8,
            "xtick.major.width": 0.7,
            "ytick.major.width": 0.7,
            "legend.frameon": False,
            "figure.dpi": 150,
        }
    )


def get_indices(cur: sqlite3.Cursor, variable_name: str) -> list[int]:
    return [
        int(row[0])
        for row in cur.execute(
            "SELECT ReportDataDictionaryIndex FROM ReportDataDictionary WHERE Name=?",
            (variable_name,),
        ).fetchall()
    ]


def group_zone(key_value: str) -> str:
    key = key_value.upper()
    if "CORE" in key:
        return "Core"
    if "ZN_1" in key:
        return "South"
    if "ZN_2" in key:
        return "East"
    if "ZN_3" in key:
        return "North"
    if "ZN_4" in key:
        return "West"
    return "Other"


def sum_hourly_for_indices(
    cur: sqlite3.Cursor,
    time_ids: list[int],
    hour_by_time: dict[int, int],
    indices: list[int],
) -> dict[int, float]:
    if not indices:
        return {hour: 0.0 for hour in range(1, 25)}
    time_placeholders = ",".join("?" for _ in time_ids)
    idx_placeholders = ",".join("?" for _ in indices)
    rows = cur.execute(
        f"""
        SELECT TimeIndex, SUM(Value) / 3600000.0
        FROM ReportData
        WHERE TimeIndex IN ({time_placeholders})
          AND ReportDataDictionaryIndex IN ({idx_placeholders})
        GROUP BY TimeIndex
        """,
        time_ids + indices,
    ).fetchall()
    values = {hour: 0.0 for hour in range(1, 25)}
    for time_index, value in rows:
        values[hour_by_time[int(time_index)]] = float(value or 0.0)
    return values


def read_sql_peak_day(month: int = 7, day: int = 31) -> pd.DataFrame:
    con = sqlite3.connect(SQL_PATH)
    cur = con.cursor()

    time_rows = cur.execute(
        "SELECT TimeIndex, Hour FROM Time WHERE Month=? AND Day=? ORDER BY Hour",
        (month, day),
    ).fetchall()
    time_ids = [int(row[0]) for row in time_rows]
    hour_by_time = {int(time_index): int(hour) for time_index, hour in time_rows}

    cooling_indices = get_indices(cur, COOLING_VAR)
    heating_indices = get_indices(cur, HEATING_VAR)

    cooling = sum_hourly_for_indices(cur, time_ids, hour_by_time, cooling_indices)
    heating = sum_hourly_for_indices(cur, time_ids, hour_by_time, heating_indices)

    rdd_zone_rows = cur.execute(
        "SELECT ReportDataDictionaryIndex, KeyValue FROM ReportDataDictionary WHERE Name=?",
        (COOLING_VAR,),
    ).fetchall()
    zone_indices: dict[str, list[int]] = {group: [] for group in ZONE_GROUPS}
    for idx, key in rdd_zone_rows:
        group = group_zone(str(key))
        if group in zone_indices:
            zone_indices[group].append(int(idx))
    zone_cooling = {
        group: sum_hourly_for_indices(cur, time_ids, hour_by_time, indices)
        for group, indices in zone_indices.items()
    }

    rdd_solar_rows = cur.execute(
        "SELECT ReportDataDictionaryIndex, KeyValue FROM ReportDataDictionary WHERE Name=?",
        (WINDOW_SOLAR_VAR,),
    ).fetchall()
    solar_indices: dict[str, list[int]] = {facade: [] for facade in FACADES}
    for idx, key in rdd_solar_rows:
        key_u = str(key).upper()
        for facade in FACADES:
            if f"_WALL_{facade.upper()}_WINDOW_" in key_u:
                solar_indices[facade].append(int(idx))
    window_solar = {
        facade: sum_hourly_for_indices(cur, time_ids, hour_by_time, indices)
        for facade, indices in solar_indices.items()
    }

    con.close()

    rows: list[dict[str, float]] = []
    for hour in range(1, 25):
        row: dict[str, float] = {
            "hour": float(hour),
            "cooling_kw": cooling.get(hour, 0.0),
            "heating_kw": heating.get(hour, 0.0),
        }
        for group in ZONE_GROUPS:
            row[f"zone_{group.lower()}_cooling_kw"] = zone_cooling[group].get(hour, 0.0)
        for facade in FACADES:
            row[f"window_solar_{facade.lower()}_kwh"] = window_solar[facade].get(hour, 0.0)
        rows.append(row)
    return pd.DataFrame(rows)


def read_epw_peak_day(month: int = 7, day: int = 31) -> pd.DataFrame:
    rows = []
    with WEATHER_PATH.open("r", encoding="utf-8", errors="ignore", newline="") as f:
        reader = csv.reader(f)
        for _ in range(8):
            next(reader)
        for parts in reader:
            if len(parts) < 22:
                continue
            row_month = int(parts[1])
            row_day = int(parts[2])
            if row_month != month or row_day != day:
                continue
            rows.append(
                {
                    "hour": int(parts[3]),
                    "dry_bulb_c": float(parts[6]),
                    "relative_humidity_pct": float(parts[8]),
                    "ghi_w_m2": float(parts[13]),
                    "dni_w_m2": float(parts[14]),
                    "dhi_w_m2": float(parts[15]),
                    "wind_speed_m_s": float(parts[21]),
                }
            )
    return pd.DataFrame(rows)


def add_workday_schedule(df: pd.DataFrame) -> pd.DataFrame:
    # GB 55015-2021 office/school workday fractions used in the model.
    people_lighting = {
        1: 0.0,
        2: 0.0,
        3: 0.0,
        4: 0.0,
        5: 0.0,
        6: 0.0,
        7: 0.10,
        8: 0.50,
        9: 0.95,
        10: 0.95,
        11: 0.95,
        12: 0.80,
        13: 0.80,
        14: 0.95,
        15: 0.95,
        16: 0.95,
        17: 0.95,
        18: 0.30,
        19: 0.30,
        20: 0.0,
        21: 0.0,
        22: 0.0,
        23: 0.0,
        24: 0.0,
    }
    equipment = dict(people_lighting)
    equipment[12] = 0.50
    equipment[13] = 0.50
    cooling_setpoint = {
        hour: (28.0 if hour == 7 else 26.0 if 8 <= hour <= 18 else np.nan)
        for hour in range(1, 25)
    }
    df = df.copy()
    df["people_lighting_frac"] = df["hour"].map(people_lighting)
    df["equipment_frac"] = df["hour"].map(equipment)
    df["cooling_setpoint_c"] = df["hour"].map(cooling_setpoint)
    return df


def make_figure(df: pd.DataFrame) -> None:
    set_style()
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    peak_row = df.loc[df["cooling_kw"].idxmax()]
    peak_hour = int(peak_row["hour"])
    peak_value = float(peak_row["cooling_kw"])

    fig = plt.figure(figsize=(7.2, 7.0))
    gs = fig.add_gridspec(3, 1, height_ratios=[1.15, 1.05, 1.1], hspace=0.42)
    ax_a = fig.add_subplot(gs[0, 0])
    ax_b = fig.add_subplot(gs[1, 0], sharex=ax_a)
    ax_c = fig.add_subplot(gs[2, 0], sharex=ax_a)

    x = df["hour"].to_numpy()
    xtick_labels = [f"{int(h):02d}:00" for h in x]

    for ax in [ax_a, ax_b, ax_c]:
        ax.axvspan(7, 19, color=COLORS["light_grey"], alpha=0.55, zorder=0)
        ax.grid(axis="y", color="#E7E7E7", linewidth=0.55)
        ax.set_xlim(1, 24)
        ax.set_xticks(np.arange(1, 25, 2))

    ax_a.plot(
        x,
        df["cooling_kw"],
        "-o",
        color=COLORS["black"],
        linewidth=1.8,
        markersize=3.5,
        label="Total cooling load",
    )
    ax_a.plot(
        x,
        df["heating_kw"],
        "--",
        color=COLORS["grey"],
        linewidth=1.0,
        label="Heating load",
    )
    ax_a.scatter([peak_hour], [peak_value], s=58, color=COLORS["rose"], zorder=5)
    ax_a.annotate(
        f"Peak {peak_value:.1f} kW\nhour ending {peak_hour:02d}:00",
        xy=(peak_hour, peak_value),
        xytext=(peak_hour + 1.1, peak_value - 42),
        arrowprops=dict(arrowstyle="-", color=COLORS["rose"], linewidth=0.8),
        color=COLORS["rose"],
        fontsize=8.2,
        ha="left",
        va="top",
    )
    ax_a.set_ylabel("Load (kW)")
    ax_a.set_title("No-tree baseline peak-cooling day: 31 July")
    ax_a.legend(loc="upper right", ncol=2)
    ax_a.text(0.0, 1.04, "a", transform=ax_a.transAxes, fontsize=12, fontweight="bold")
    ax_a.text(7.2, ax_a.get_ylim()[1] * 0.91, "HVAC available", fontsize=7.5, color="#666666")

    stack_values = [df[f"zone_{group.lower()}_cooling_kw"].to_numpy() for group in ZONE_GROUPS]
    ax_b.stackplot(
        x,
        stack_values,
        labels=ZONE_GROUPS,
        colors=[ZONE_COLORS[group] for group in ZONE_GROUPS],
        alpha=0.86,
        linewidth=0.0,
    )
    ax_b.set_ylabel("Cooling load\nby zone group (kW)")
    ax_b.legend(loc="upper right", ncol=5, handlelength=1.2, columnspacing=0.9)
    ax_b.set_title("Zone-group contribution")
    ax_b.text(0.0, 1.04, "b", transform=ax_b.transAxes, fontsize=12, fontweight="bold")

    for facade in FACADES:
        ax_c.plot(
            x,
            df[f"window_solar_{facade.lower()}_kwh"],
            "-o",
            color=FACADE_COLORS[facade],
            linewidth=1.4,
            markersize=3.0,
            label=f"{facade} window solar",
        )
    ax_c.set_ylabel("Window transmitted\nsolar (kWh h$^{-1}$)")
    ax_c.set_xlabel("Simulation hour on 31 July")
    ax_c.set_xticks(np.arange(1, 25, 2))
    ax_c.set_xticklabels([xtick_labels[i - 1] for i in range(1, 25, 2)], rotation=0)
    ax_c.set_title("Solar gains and weather")

    ax_c2 = ax_c.twinx()
    ax_c2.plot(
        x,
        df["dry_bulb_c"],
        color=COLORS["black"],
        linewidth=1.2,
        linestyle=":",
        label="Dry-bulb temperature",
    )
    ax_c2.set_ylabel("Dry-bulb (°C)")
    ax_c2.spines["top"].set_visible(False)
    ax_c2.spines["right"].set_visible(True)
    ax_c2.spines["right"].set_linewidth(0.8)
    lines, labels = ax_c.get_legend_handles_labels()
    lines2, labels2 = ax_c2.get_legend_handles_labels()
    ax_c.legend(lines + lines2, labels + labels2, loc="upper left", ncol=3, columnspacing=1.0)
    ax_c.text(0.0, 1.04, "c", transform=ax_c.transAxes, fontsize=12, fontweight="bold")

    note = (
        "EnergyPlus hourly labels denote the hour-ending interval; "
        "10:00 is the 09:00-10:00 report hour."
    )
    fig.text(0.01, 0.008, note, fontsize=7.5, color="#555555")
    fig.align_ylabels([ax_a, ax_b, ax_c])

    base = FIG_DIR / "baseline_no_tree_peak_day_load_curve"
    fig.savefig(base.with_suffix(".png"), dpi=450, bbox_inches="tight")
    fig.savefig(base.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(base.with_suffix(".svg"), bbox_inches="tight")
    fig.savefig(base.with_suffix(".tiff"), dpi=600, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    if not SQL_PATH.exists():
        raise FileNotFoundError(SQL_PATH)
    if not WEATHER_PATH.exists():
        raise FileNotFoundError(WEATHER_PATH)

    load_df = read_sql_peak_day()
    weather_df = read_epw_peak_day()
    df = load_df.merge(weather_df, on="hour", how="left")
    df = add_workday_schedule(df)

    TABLE_DIR.mkdir(parents=True, exist_ok=True)
    out_csv = TABLE_DIR / "baseline_no_tree_peak_day_hourly_2017_07_31.csv"
    df.to_csv(out_csv, index=False, encoding="utf-8-sig")

    summary = {
        "peak_hour": int(df.loc[df["cooling_kw"].idxmax(), "hour"]),
        "peak_cooling_kw": float(df["cooling_kw"].max()),
        "east_window_solar_at_peak_kwh": float(df.loc[df["cooling_kw"].idxmax(), "window_solar_east_kwh"]),
        "south_window_solar_at_peak_kwh": float(df.loc[df["cooling_kw"].idxmax(), "window_solar_south_kwh"]),
        "west_window_solar_at_peak_kwh": float(df.loc[df["cooling_kw"].idxmax(), "window_solar_west_kwh"]),
        "north_window_solar_at_peak_kwh": float(df.loc[df["cooling_kw"].idxmax(), "window_solar_north_kwh"]),
        "dry_bulb_at_peak_c": float(df.loc[df["cooling_kw"].idxmax(), "dry_bulb_c"]),
    }
    summary_csv = TABLE_DIR / "baseline_no_tree_peak_day_summary.csv"
    pd.DataFrame([summary]).to_csv(summary_csv, index=False, encoding="utf-8-sig")

    make_figure(df)
    print(FIG_DIR / "baseline_no_tree_peak_day_load_curve.png")
    print(out_csv)
    print(summary_csv)
    print(summary)


if __name__ == "__main__":
    main()
