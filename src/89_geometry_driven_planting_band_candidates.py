"""Generate geometry-driven planting-band candidates for the CoA prototype.

This is a trial candidate generator for complex building forms. It avoids
assigning each position to a global facade category. Instead, positions are
sampled from offset planting bands around first-floor exterior wall segments.
The local wall orientation is kept only as metadata; later ray tracing and
hypergraph construction should infer the actual window/zone/time influence.
"""

from __future__ import annotations

import importlib.util
import math
import sys
from dataclasses import dataclass
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_81 = PROJECT_ROOT / "src" / "81_coa_complex_applicability_demo.py"
OUT_DIR = PROJECT_ROOT / "data" / "complex_geometry" / "coa_geometry_band"
OUT_CSV = OUT_DIR / "coa_geometry_band_candidate_positions.csv"
OUT_SUMMARY = PROJECT_ROOT / "outputs" / "tables" / "coa_geometry_band_candidate_summary.csv"
OUT_FIG = PROJECT_ROOT / "outputs" / "figures" / "coa_geometry_band_candidate_distribution.png"
OUT_PDF = OUT_FIG.with_suffix(".pdf")

BANDS = [("near_4m", 4.0), ("far_10m", 10.0)]
SPACING_M = 8.0
EDGE_MARGIN_M = 4.0
MIN_KEEP_DISTANCE_M = 4.0
LINE_MERGE_TOL_M = 0.05
BOUND_TOL_M = 1.25

COLORS = {
    "outer": "#5F8DBB",
    "recess": "#8AB487",
    "corner": "#C9A66B",
    "window": "#158BB8",
    "wall": "#222222",
    "grid": "#EEEEEE",
    "gray": "#777777",
}


@dataclass(frozen=True)
class BandSegment:
    segment_id: str
    orientation: str
    axis: str
    const: float
    start: float
    end: float
    normal_x: float
    normal_y: float
    source_segments: str
    is_recess: bool

    @property
    def length(self) -> float:
        return float(self.end - self.start)


def load_coa_module():
    spec = importlib.util.spec_from_file_location("coa_band_base", SRC_81)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot load {SRC_81}")
    module = importlib.util.module_from_spec(spec)
    sys.modules["coa_band_base"] = module
    spec.loader.exec_module(module)
    return module


coa = load_coa_module()


def configure_style() -> None:
    mpl.rcParams.update(
        {
            "figure.dpi": 300,
            "savefig.dpi": 300,
            "font.family": "Arial",
            "axes.titlesize": 12,
            "axes.labelsize": 10,
            "xtick.labelsize": 8.8,
            "ytick.labelsize": 8.8,
            "legend.fontsize": 8.5,
            "axes.linewidth": 0.9,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def first_floor_wall_segments(surfaces: list[dict]) -> list[dict]:
    rows: list[dict] = []
    for surface in surfaces:
        if surface["surface_type"].lower() != "wall" or surface["outside"].lower() != "outdoors":
            continue
        z_values = [vertex[2] for vertex in surface["vertices"]]
        if min(z_values) > 0.2 or max(z_values) > 4.8:
            continue
        segment = coa.wall_bottom_segment(surface)
        if segment is None:
            continue
        p0, p1 = segment
        xy0 = np.array(p0[:2], dtype=float)
        xy1 = np.array(p1[:2], dtype=float)
        length = float(np.linalg.norm(xy1 - xy0))
        if length < 3.0:
            continue
        normal = np.array(surface["normal"][:2], dtype=float)
        if np.linalg.norm(normal) < 1e-9:
            continue
        normal = normal / np.linalg.norm(normal)
        if abs(xy0[0] - xy1[0]) < 1e-6:
            axis = "y"
            const = float(xy0[0])
            start, end = sorted([float(xy0[1]), float(xy1[1])])
        elif abs(xy0[1] - xy1[1]) < 1e-6:
            axis = "x"
            const = float(xy0[1])
            start, end = sorted([float(xy0[0]), float(xy1[0])])
        else:
            continue
        rows.append(
            {
                "name": surface["name"],
                "orientation": surface["orientation"],
                "axis": axis,
                "const": const,
                "start": start,
                "end": end,
                "normal_x": float(normal[0]),
                "normal_y": float(normal[1]),
            }
        )
    return rows


def merge_collinear_segments(rows: list[dict], surfaces: list[dict]) -> list[BandSegment]:
    points = np.array([vertex for surface in surfaces for vertex in surface["vertices"]], dtype=float)
    x_min, x_max = float(points[:, 0].min()), float(points[:, 0].max())
    y_min, y_max = float(points[:, 1].min()), float(points[:, 1].max())
    buckets: dict[tuple[str, int, int, int, int], list[dict]] = {}
    for row in rows:
        key = (
            row["axis"],
            int(round(row["const"] / LINE_MERGE_TOL_M)),
            int(round(row["normal_x"])),
            int(round(row["normal_y"])),
            hash(row["orientation"]),
        )
        buckets.setdefault(key, []).append(row)

    merged: list[BandSegment] = []
    for (_axis, _const_key, _nx, _ny, _orientation_key), group in buckets.items():
        group = sorted(group, key=lambda item: item["start"])
        current = group[0].copy()
        sources = [str(current["name"])]
        for row in group[1:]:
            if row["start"] <= current["end"] + LINE_MERGE_TOL_M:
                current["end"] = max(float(current["end"]), float(row["end"]))
                sources.append(str(row["name"]))
            else:
                merged.append(make_band_segment(current, sources, len(merged) + 1, x_min, x_max, y_min, y_max))
                current = row.copy()
                sources = [str(current["name"])]
        merged.append(make_band_segment(current, sources, len(merged) + 1, x_min, x_max, y_min, y_max))
    merged = sorted(merged, key=lambda seg: (seg.is_recess, seg.axis, seg.const, seg.start, seg.normal_x, seg.normal_y))
    return [
        BandSegment(
            segment_id=f"BS{i:02d}",
            orientation=seg.orientation,
            axis=seg.axis,
            const=seg.const,
            start=seg.start,
            end=seg.end,
            normal_x=seg.normal_x,
            normal_y=seg.normal_y,
            source_segments=seg.source_segments,
            is_recess=seg.is_recess,
        )
        for i, seg in enumerate(merged, start=1)
    ]


def make_band_segment(row: dict, sources: list[str], idx: int, x_min: float, x_max: float, y_min: float, y_max: float) -> BandSegment:
    axis = str(row["axis"])
    const = float(row["const"])
    if axis == "x":
        on_outer = abs(const - y_min) <= BOUND_TOL_M or abs(const - y_max) <= BOUND_TOL_M
    else:
        on_outer = abs(const - x_min) <= BOUND_TOL_M or abs(const - x_max) <= BOUND_TOL_M
    return BandSegment(
        segment_id=f"BS{idx:02d}",
        orientation=str(row["orientation"]),
        axis=axis,
        const=const,
        start=float(row["start"]),
        end=float(row["end"]),
        normal_x=float(row["normal_x"]),
        normal_y=float(row["normal_y"]),
        source_segments="|".join(sorted(set(sources))),
        is_recess=not on_outer,
    )


def sample_positions_along_segment(length: float) -> list[float]:
    if length <= 2 * EDGE_MARGIN_M:
        return [0.5 * length]
    n_points = max(1, int(math.floor((length - 2 * EDGE_MARGIN_M) / SPACING_M)) + 1)
    if n_points == 1:
        return [0.5 * length]
    return [float(v) for v in np.linspace(EDGE_MARGIN_M, length - EDGE_MARGIN_M, n_points)]


def base_point_on_segment(segment: BandSegment, offset: float) -> np.ndarray:
    value = segment.start + offset
    if segment.axis == "x":
        return np.array([value, segment.const], dtype=float)
    return np.array([segment.const, value], dtype=float)


def segment_bounds(segments: list[BandSegment]) -> tuple[float, float, float, float]:
    xs: list[float] = []
    ys: list[float] = []
    for segment in segments:
        if segment.axis == "x":
            xs.extend([segment.start, segment.end])
            ys.append(segment.const)
        else:
            xs.append(segment.const)
            ys.extend([segment.start, segment.end])
    return min(xs), max(xs), min(ys), max(ys)


def generate_candidates(segments: list[BandSegment]) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for segment in segments:
        # For recesses, the short return walls create nearly coincident planting
        # points with the recess back wall. Keep the main recess wall only.
        if segment.is_recess and segment.length < SPACING_M:
            continue
        offsets = sample_positions_along_segment(segment.length)
        for band_name, distance in BANDS:
            for seq, offset in enumerate(offsets, start=1):
                base = base_point_on_segment(segment, offset)
                point = base + np.array([segment.normal_x, segment.normal_y], dtype=float) * distance
                rows.append(
                    {
                        "position_id": "",
                        "candidate_rule": "geometry_planting_band",
                        "distance_band": band_name,
                        "distance_to_boundary_m": distance,
                        "x": round(float(point[0]), 3),
                        "y": round(float(point[1]), 3),
                        "z": 0.0,
                        "boundary_segment_id": segment.segment_id,
                        "sequence_on_segment": seq,
                        "local_wall_orientation": segment.orientation,
                        "normal_x": segment.normal_x,
                        "normal_y": segment.normal_y,
                        "segment_length_m": round(segment.length, 3),
                        "context": "recess" if segment.is_recess else "outer_envelope",
                        "is_recess": int(segment.is_recess),
                        "source_segments": segment.source_segments,
                        "is_outer_corner": 0,
                        "corner_label": "",
                        "corner_side_distance_m": "",
                        "corner_vertical_distance_m": "",
                    }
                )

    x_min, x_max, y_min, y_max = segment_bounds(segments)
    corner_specs = [
        ("SW", x_min, y_min, -1.0, -1.0),
        ("SE", x_max, y_min, 1.0, -1.0),
        ("NW", x_min, y_max, -1.0, 1.0),
        ("NE", x_max, y_max, 1.0, 1.0),
    ]
    for corner_label, x_base, y_base, x_sign, y_sign in corner_specs:
        for side_band, side_distance in BANDS:
            for vertical_band, vertical_distance in BANDS:
                x = x_base + x_sign * side_distance
                y = y_base + y_sign * vertical_distance
                diagonal = np.array([x_sign, y_sign], dtype=float) / math.sqrt(2.0)
                rows.append(
                    {
                        "position_id": "",
                        "candidate_rule": "geometry_planting_band",
                        "distance_band": side_band,
                        "distance_to_boundary_m": side_distance,
                        "x": round(float(x), 3),
                        "y": round(float(y), 3),
                        "z": 0.0,
                        "boundary_segment_id": f"corner_{corner_label}",
                        "sequence_on_segment": 0 if vertical_band == "near_4m" else 1,
                        "local_wall_orientation": "Corner",
                        "normal_x": round(float(diagonal[0]), 6),
                        "normal_y": round(float(diagonal[1]), 6),
                        "segment_length_m": 0.0,
                        "context": "outer_corner",
                        "is_recess": 0,
                        "source_segments": f"outer_envelope_corner_{corner_label}",
                        "is_outer_corner": 1,
                        "corner_label": corner_label,
                        "corner_side_distance_m": side_distance,
                        "corner_vertical_distance_m": vertical_distance,
                    }
                )

    df = pd.DataFrame(rows)
    keep: list[int] = []
    for idx, row in df.sort_values(["distance_to_boundary_m", "context", "x", "y"]).iterrows():
        point = np.array([float(row["x"]), float(row["y"])])
        close = False
        for kept_idx in keep:
            kept = df.loc[kept_idx]
            if kept["distance_band"] != row["distance_band"]:
                continue
            kept_point = np.array([float(kept["x"]), float(kept["y"])])
            if float(np.linalg.norm(point - kept_point)) < MIN_KEEP_DISTANCE_M:
                close = True
                break
        if not close:
            keep.append(idx)
    out = df.loc[keep].copy().reset_index(drop=True)
    out["position_id"] = [f"GB{i:03d}" for i in range(1, len(out) + 1)]
    return out


def wall_plan_segments(surfaces: list[dict]) -> list[tuple[np.ndarray, np.ndarray]]:
    segments = []
    for surface in surfaces:
        if surface["surface_type"].lower() != "wall" or surface["outside"].lower() != "outdoors":
            continue
        z_values = [vertex[2] for vertex in surface["vertices"]]
        if min(z_values) > 0.2 or max(z_values) > 4.8:
            continue
        segment = coa.wall_bottom_segment(surface)
        if segment is None:
            continue
        p0, p1 = segment
        if np.linalg.norm((p1 - p0)[:2]) >= 3:
            segments.append((p0[:2], p1[:2]))
    return segments


def window_plan_segments(windows: list[dict]) -> list[tuple[np.ndarray, np.ndarray]]:
    segments = []
    for window in windows:
        parent = window.get("parent_surface")
        if parent is None or parent.get("outside", "").lower() != "outdoors":
            continue
        verts = np.array(window["vertices"], dtype=float)
        if verts[:, 2].min() > 4.8:
            continue
        facade = window["orientation"]
        xy = verts[:, :2]
        if facade in {"South", "North"}:
            p0 = np.array([xy[:, 0].min(), xy[:, 1].mean()])
            p1 = np.array([xy[:, 0].max(), xy[:, 1].mean()])
        else:
            p0 = np.array([xy[:, 0].mean(), xy[:, 1].min()])
            p1 = np.array([xy[:, 0].mean(), xy[:, 1].max()])
        segments.append((p0, p1))
    return segments


def plot_candidates(surfaces: list[dict], windows: list[dict], segments: list[BandSegment], df: pd.DataFrame, summary: pd.DataFrame) -> None:
    configure_style()
    fig = plt.figure(figsize=(9.6, 5.2), dpi=300)
    gs = fig.add_gridspec(2, 2, width_ratios=[2.9, 1.05], height_ratios=[1.0, 1.0], hspace=0.45, wspace=0.30)
    ax = fig.add_subplot(gs[:, 0])
    ax_bar = fig.add_subplot(gs[0, 1])
    ax_txt = fig.add_subplot(gs[1, 1])

    for p0, p1 in wall_plan_segments(surfaces):
        ax.plot([p0[0], p1[0]], [p0[1], p1[1]], color=COLORS["wall"], linewidth=1.15, solid_capstyle="round")
    for p0, p1 in window_plan_segments(windows):
        ax.plot([p0[0], p1[0]], [p0[1], p1[1]], color=COLORS["window"], linewidth=2.0, solid_capstyle="round", alpha=0.86)

    context_styles = [
        ("outer_envelope", COLORS["outer"], "Outer envelope"),
        ("recess", COLORS["recess"], "Recess back wall"),
        ("outer_corner", COLORS["corner"], "Outer corner"),
    ]
    for context, color, _label in context_styles:
        sub = df[df["context"].eq(context)]
        for band_name, marker, size in [("near_4m", "o", 52), ("far_10m", "s", 45)]:
            band = sub[sub["distance_band"].eq(band_name)]
            use_marker = "D" if context == "outer_corner" else marker
            use_size = 64 if context == "outer_corner" else size
            ax.scatter(
                band["x"],
                band["y"],
                s=use_size,
                marker=use_marker,
                color=color,
                edgecolors=COLORS["wall"] if context == "outer_corner" else "white",
                linewidths=0.8,
                zorder=5,
                label=f"{context.replace('_', ' ')} / {band_name.replace('_', ' ')}",
            )
    for _, row in df.iterrows():
        ax.text(float(row["x"]) + 0.35, float(row["y"]) + 0.35, str(row["position_id"]), fontsize=4.5, color="#333333")

    points = np.array([vertex for surface in surfaces for vertex in surface["vertices"]], dtype=float)
    all_xy = np.vstack([points[:, :2], df[["x", "y"]].to_numpy(dtype=float)])
    pad = 4.0
    ax.set_xlim(all_xy[:, 0].min() - pad, all_xy[:, 0].max() + pad)
    ax.set_ylim(all_xy[:, 1].min() - pad, all_xy[:, 1].max() + pad)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel("x coordinate (m)")
    ax.set_ylabel("y coordinate (m)")
    ax.set_title("(a) Geometry-driven planting-band candidates", pad=8)
    ax.grid(color=COLORS["grid"], linewidth=0.5)
    handles = [
        plt.Line2D([0], [0], marker="o", color="none", markerfacecolor=COLORS["outer"], markeredgecolor="white", markersize=7, label="Outer envelope"),
        plt.Line2D([0], [0], marker="o", color="none", markerfacecolor=COLORS["recess"], markeredgecolor="white", markersize=7, label="Recess back wall"),
        plt.Line2D([0], [0], marker="D", color="none", markerfacecolor=COLORS["corner"], markeredgecolor=COLORS["wall"], markersize=6.8, label="Outer corner"),
        plt.Line2D([0], [0], marker="o", color="none", markerfacecolor=COLORS["gray"], markeredgecolor="white", markersize=7, label="Near: 4 m"),
        plt.Line2D([0], [0], marker="s", color="none", markerfacecolor=COLORS["gray"], markeredgecolor="white", markersize=7, label="Far: 10 m"),
    ]
    ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=3, frameon=False)

    plot_summary = summary.set_index("context").reindex(["outer_envelope", "recess", "outer_corner"]).fillna(0)
    x = np.arange(len(plot_summary))
    near = plot_summary["near_4m"].to_numpy(dtype=float)
    far = plot_summary["far_10m"].to_numpy(dtype=float)
    ax_bar.bar(x, near, color="#8CB8A5", label="Near")
    ax_bar.bar(x, far, bottom=near, color="#C9A66B", label="Far")
    ax_bar.set_xticks(x)
    ax_bar.set_xticklabels(["Outer", "Recess", "Corner"], rotation=24, ha="right")
    ax_bar.set_ylabel("Candidate count")
    ax_bar.set_title("(b) Count by context")
    ax_bar.grid(axis="y", color=COLORS["grid"], linewidth=0.5)
    ax_bar.legend(frameon=False, loc="upper right")

    orient_counts = df.groupby("local_wall_orientation").size().to_dict()
    lines = [
        "(c) Summary",
        f"Total candidates: {len(df)}",
        f"Boundary segments: {len(segments)}",
        f"Outer-envelope points: {int((df['context'] == 'outer_envelope').sum())}",
        f"Recess back-wall points: {int((df['context'] == 'recess').sum())}",
        f"Outer-corner points: {int((df['context'] == 'outer_corner').sum())}",
        "",
        "Local wall orientation:",
    ]
    for key in ["South", "East", "West", "North"]:
        lines.append(f"{key}: {orient_counts.get(key, 0)}")
    ax_txt.axis("off")
    ax_txt.text(0.0, 1.0, "\n".join(lines), va="top", ha="left", fontsize=8.6, linespacing=1.25)

    OUT_FIG.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_FIG, dpi=450, bbox_inches="tight")
    fig.savefig(OUT_PDF, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    objects = coa.parse_idf(coa.SOURCE_IDF)
    surfaces, windows = coa.read_geometry(objects)
    raw_segments = first_floor_wall_segments(surfaces)
    segments = merge_collinear_segments(raw_segments, surfaces)
    candidates = generate_candidates(segments)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    candidates.to_csv(OUT_CSV, index=False, encoding="utf-8-sig")
    summary = (
        candidates.groupby("context")
        .agg(
            total=("position_id", "count"),
            near_4m=("distance_band", lambda s: int((s == "near_4m").sum())),
            far_10m=("distance_band", lambda s: int((s == "far_10m").sum())),
            segment_count=("boundary_segment_id", "nunique"),
        )
        .reset_index()
    )
    OUT_SUMMARY.parent.mkdir(parents=True, exist_ok=True)
    summary.to_csv(OUT_SUMMARY, index=False, encoding="utf-8-sig")
    plot_candidates(surfaces, windows, segments, candidates, summary)
    print(OUT_CSV)
    print(OUT_FIG)
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
