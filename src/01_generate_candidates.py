"""Generate candidate tree positions for the vegetation layout study.

This script creates the fixed 68-position design space used by the full
perimeter experimental version:

- South facade: 8 positions x 2 planting belts = 16
- North facade: 8 positions x 2 planting belts = 16
- East facade:  5 edge positions x 2 planting belts = 10
- West facade:  5 edge positions x 2 planting belts = 10
- Corner positions: 4 corners x 2 x 2 planting-distance grid = 16

Corner candidates are stored as `facade = Corner` and receive an
`adjacent_facades` field, e.g. SW = South|West. This keeps corners from being
collapsed into east/west while still exposing their two-facade influence.

Outputs:
- data/processed/candidate_positions.csv
- outputs/figures/candidate_positions.png
"""

from __future__ import annotations

import csv
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt


PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUTPUT_CSV = PROJECT_ROOT / "data" / "processed" / "candidate_positions.csv"
OUTPUT_FIG = PROJECT_ROOT / "outputs" / "figures" / "candidate_positions.png"


@dataclass(frozen=True)
class BuildingFootprint:
    """Rectangular footprint using the localized IDF coordinate system."""

    x_west_value: float = 0.0
    x_east_value: float = 49.911
    y_south_value: float = 0.0
    y_north_value: float = 33.274

    @property
    def x_west(self) -> float:
        return self.x_west_value

    @property
    def x_east(self) -> float:
        return self.x_east_value

    @property
    def y_south(self) -> float:
        return self.y_south_value

    @property
    def y_north(self) -> float:
        return self.y_north_value

    @property
    def x_mid(self) -> float:
        return (self.x_west + self.x_east) / 2

    @property
    def y_mid(self) -> float:
        return (self.y_south + self.y_north) / 2


def centered_axis_positions(min_value: float, max_value: float, count: int, spacing: float) -> list[float]:
    """Return evenly spaced candidate coordinates centered on an IDF facade."""

    mid = (min_value + max_value) / 2
    start = mid - spacing * (count - 1) / 2
    return [round(start + i * spacing, 3) for i in range(count)]


def _position_id(index: int) -> str:
    return f"P{index:03d}"


def generate_candidate_positions() -> list[dict[str, object]]:
    """Generate candidate tree positions with stable IDs and metadata."""

    building = BuildingFootprint()
    records: list[dict[str, object]] = []
    pid = 1

    south_xs = centered_axis_positions(building.x_west, building.x_east, count=8, spacing=6.0)
    north_xs = south_xs
    east_west_ys = centered_axis_positions(building.y_south, building.y_north, count=5, spacing=6.0)
    distance_layers = [("Near", 4.0), ("Far", 10.0)]

    def make_record(
        position_id: str,
        facade: str,
        distance_layer: str,
        x: float,
        y: float,
        distance: float,
        sequence: int,
        position_type: str = "Edge",
        corner_label: str = "",
        adjacent_facades: str = "",
        corner_south_distance: object = "",
        corner_north_distance: object = "",
        corner_side_distance: object = "",
    ) -> dict[str, object]:
        adjacent = adjacent_facades or facade
        adjacent_set = set(adjacent.split("|")) if adjacent else set()
        return {
            "position_id": position_id,
            "facade": facade,
            "facade_primary": facade,
            "adjacent_facades": adjacent,
            "distance_layer": distance_layer,
            "x": round(x, 3),
            "y": round(y, 3),
            "z": 0.0,
            "distance_to_facade": distance,
            "sequence_on_facade": sequence,
            "position_type": position_type,
            "corner_label": corner_label,
            "corner_south_distance": corner_south_distance,
            "corner_north_distance": corner_north_distance,
            "corner_side_distance": corner_side_distance,
            "influence_south": int("South" in adjacent_set),
            "influence_east": int("East" in adjacent_set),
            "influence_west": int("West" in adjacent_set),
            "influence_north": int("North" in adjacent_set),
            "is_forbidden": False,
        }

    for distance_layer, distance in distance_layers:
        y = building.y_south - distance
        for sequence, x in enumerate(south_xs, start=1):
            records.append(
                make_record(_position_id(pid), "South", distance_layer, x, y, distance, sequence)
            )
            pid += 1

    for distance_layer, distance in distance_layers:
        x = building.x_east + distance
        for sequence, y in enumerate(east_west_ys, start=1):
            records.append(
                make_record(_position_id(pid), "East", distance_layer, x, y, distance, sequence)
            )
            pid += 1

    for distance_layer, distance in distance_layers:
        x = building.x_west - distance
        for sequence, y in enumerate(east_west_ys, start=1):
            records.append(
                make_record(_position_id(pid), "West", distance_layer, x, y, distance, sequence)
            )
            pid += 1

    for distance_layer, distance in distance_layers:
        y = building.y_north + distance
        for sequence, x in enumerate(north_xs, start=1):
            records.append(
                make_record(_position_id(pid), "North", distance_layer, x, y, distance, sequence)
            )
            pid += 1

    corner_specs = [
        ("SW", "South|West", building.x_west, building.y_south, -1.0, -1.0, "corner_south_distance"),
        ("SE", "South|East", building.x_east, building.y_south, 1.0, -1.0, "corner_south_distance"),
        ("NW", "North|West", building.x_west, building.y_north, -1.0, 1.0, "corner_north_distance"),
        ("NE", "North|East", building.x_east, building.y_north, 1.0, 1.0, "corner_north_distance"),
    ]
    for corner_label, adjacent, x_base, y_base, x_sign, y_sign, vertical_key in corner_specs:
        for side_distance_layer, side_distance in distance_layers:
            for vertical_distance_layer, vertical_distance in distance_layers:
                sequence = 0 if vertical_distance_layer == "Near" else -1
                south_distance = vertical_distance if vertical_key == "corner_south_distance" else ""
                north_distance = vertical_distance if vertical_key == "corner_north_distance" else ""
                records.append(
                    make_record(
                        _position_id(pid),
                        "Corner",
                        side_distance_layer,
                        x_base + x_sign * side_distance,
                        y_base + y_sign * vertical_distance,
                        side_distance,
                        sequence,
                        position_type="Corner",
                        corner_label=corner_label,
                        adjacent_facades=adjacent,
                        corner_south_distance=south_distance,
                        corner_north_distance=north_distance,
                        corner_side_distance=side_distance,
                    )
                )
                pid += 1

    validate_candidate_positions(records, building)
    return records


def validate_candidate_positions(records: list[dict[str, object]], building: BuildingFootprint) -> None:
    """Fail fast if the generated design space does not match the study plan."""

    expected_columns = {
        "position_id",
        "facade",
        "facade_primary",
        "adjacent_facades",
        "distance_layer",
        "x",
        "y",
        "z",
        "distance_to_facade",
        "sequence_on_facade",
        "position_type",
        "corner_label",
        "corner_south_distance",
        "corner_north_distance",
        "corner_side_distance",
        "influence_south",
        "influence_east",
        "influence_west",
        "influence_north",
        "is_forbidden",
    }
    for record in records:
        missing = expected_columns - set(record)
        if missing:
            raise ValueError(f"Missing required columns: {sorted(missing)}")

    if len(records) != 68:
        raise ValueError(f"Expected 68 candidate positions, got {len(records)}")

    position_ids = [str(record["position_id"]) for record in records]
    if len(set(position_ids)) != 68:
        raise ValueError("position_id values must be unique")

    facade_counts = dict(Counter(str(record["facade"]) for record in records))
    if facade_counts != {"South": 16, "East": 10, "West": 10, "North": 16, "Corner": 16}:
        raise ValueError(f"Unexpected facade counts: {facade_counts}")

    layer_counts = dict(Counter(str(record["distance_layer"]) for record in records))
    if layer_counts != {"Near": 34, "Far": 34}:
        raise ValueError(f"Unexpected distance-layer counts: {layer_counts}")

    corner_counts = Counter(str(record["corner_label"]) for record in records if record["position_type"] == "Corner")
    if dict(corner_counts) != {"SW": 4, "SE": 4, "NW": 4, "NE": 4}:
        raise ValueError(f"Unexpected corner counts: {dict(corner_counts)}")

    for corner_label in ["SW", "SE"]:
        combos = {
            (float(record["corner_south_distance"]), float(record["corner_side_distance"]))
            for record in records
            if record["corner_label"] == corner_label
        }
        if combos != {(4.0, 4.0), (4.0, 10.0), (10.0, 4.0), (10.0, 10.0)}:
            raise ValueError(f"Unexpected 2x2 corner grid for {corner_label}: {sorted(combos)}")
    for corner_label in ["NW", "NE"]:
        combos = {
            (float(record["corner_north_distance"]), float(record["corner_side_distance"]))
            for record in records
            if record["corner_label"] == corner_label
        }
        if combos != {(4.0, 4.0), (4.0, 10.0), (10.0, 4.0), (10.0, 10.0)}:
            raise ValueError(f"Unexpected 2x2 corner grid for {corner_label}: {sorted(combos)}")

    bad = []
    for record in records:
        x = float(record["x"])
        y = float(record["y"])
        inside_x = building.x_west <= x <= building.x_east
        inside_y = building.y_south <= y <= building.y_north
        if inside_x and inside_y:
            bad.append(record["position_id"])
    if bad:
        raise ValueError(f"Candidate positions inside building footprint: {bad}")

    expected_ids = [_position_id(i) for i in range(1, 69)]
    if position_ids != expected_ids:
        raise ValueError("Candidate IDs are not in the expected P001-P068 order")


def plot_candidate_positions(records: list[dict[str, object]]) -> None:
    """Create a quick plan-view check figure for the candidate positions."""

    building = BuildingFootprint()
    fig, ax = plt.subplots(figsize=(11.0, 8.0), dpi=180)

    footprint_x = [
        building.x_west,
        building.x_east,
        building.x_east,
        building.x_west,
        building.x_west,
    ]
    footprint_y = [
        building.y_south,
        building.y_south,
        building.y_north,
        building.y_north,
        building.y_south,
    ]
    ax.plot(footprint_x, footprint_y, color="black", linewidth=2.0)
    ax.fill(footprint_x, footprint_y, color="#f1f3f5", alpha=0.85, label="Building footprint")

    style = {
        ("South", "Near"): ("#1f77b4", "o"),
        ("South", "Far"): ("#6baed6", "o"),
        ("East", "Near"): ("#2ca02c", "s"),
        ("East", "Far"): ("#98df8a", "s"),
        ("West", "Near"): ("#d62728", "^"),
        ("West", "Far"): ("#ff9896", "^"),
        ("North", "Near"): ("#8064A2", "D"),
        ("North", "Far"): ("#B3A2C7", "D"),
        ("Corner", "Near"): ("#C47F2E", "P"),
        ("Corner", "Far"): ("#E5B06E", "P"),
    }

    for facade in ["South", "East", "West", "North", "Corner"]:
        for layer in ["Near", "Far"]:
            group = [
                record
                for record in records
                if record["facade"] == facade and record["distance_layer"] == layer
            ]
            if not group:
                continue
            color, marker = style[(facade, layer)]
            ax.scatter(
                [float(record["x"]) for record in group],
                [float(record["y"]) for record in group],
                s=55,
                marker=marker,
                color=color,
                edgecolor="white",
                linewidth=0.8,
                label=f"{facade} {layer}",
                zorder=3,
            )

    for record in records:
        facade = str(record["facade"])
        layer = str(record["distance_layer"])
        x = float(record["x"])
        y = float(record["y"])
        if facade == "South":
            xytext = (0, -8) if layer == "Far" else (0, 8)
            ha = "center"
            va = "top" if layer == "Far" else "bottom"
        elif facade == "North":
            xytext = (0, 8) if layer == "Far" else (0, -8)
            ha = "center"
            va = "bottom" if layer == "Far" else "top"
        elif facade == "East":
            xytext = (8, 0)
            ha = "left"
            va = "center"
        elif facade == "West":
            xytext = (-8, 0)
            ha = "right"
            va = "center"
        else:
            xytext = (-8 if x < building.x_west else 8, -8 if y < building.y_south else 8)
            ha = "right" if x < building.x_west else "left"
            va = "top" if y < building.y_south else "bottom"
        ax.annotate(
            str(record["position_id"]),
            (x, y),
            xytext=xytext,
            textcoords="offset points",
            fontsize=7.2,
            ha=ha,
            va=va,
            color="#222222",
        )

    ax.text(building.x_mid, building.y_south - 2.0, "South facade", ha="center", va="top", fontsize=10)
    ax.text(building.x_mid, building.y_north + 2.0, "North facade", ha="center", va="bottom", fontsize=10)
    ax.text(building.x_east - 1.2, building.y_mid, "East facade", ha="right", va="center", fontsize=10)
    ax.text(building.x_west + 1.2, building.y_mid, "West facade", ha="left", va="center", fontsize=10)

    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel("x coordinate (m, east positive)")
    ax.set_ylabel("y coordinate (m, north positive)")
    ax.set_title("Candidate Tree Positions for Vegetation Layout Optimization")
    ax.grid(True, linestyle="--", linewidth=0.4, alpha=0.45)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.08), ncol=3, frameon=False)

    ax.set_xlim(building.x_west - 13.5, building.x_east + 13.5)
    ax.set_ylim(building.y_south - 14.0, building.y_north + 14.0)

    OUTPUT_FIG.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(OUTPUT_FIG, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    OUTPUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    records = generate_candidate_positions()
    fieldnames = [
        "position_id",
        "facade",
        "facade_primary",
        "adjacent_facades",
        "distance_layer",
        "x",
        "y",
        "z",
        "distance_to_facade",
        "sequence_on_facade",
        "position_type",
        "corner_label",
        "corner_south_distance",
        "corner_north_distance",
        "corner_side_distance",
        "influence_south",
        "influence_east",
        "influence_west",
        "influence_north",
        "is_forbidden",
    ]
    with OUTPUT_CSV.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(records)

    plot_candidate_positions(records)

    print(f"Wrote {len(records)} candidate positions to: {OUTPUT_CSV}")
    print(f"Wrote candidate-position figure to: {OUTPUT_FIG}")
    print("\nFacade counts:")
    for facade, count in sorted(Counter(str(record["facade"]) for record in records).items()):
        print(f"{facade}: {count}")
    print("\nDistance-layer counts:")
    for layer, count in sorted(Counter(str(record["distance_layer"]) for record in records).items()):
        print(f"{layer}: {count}")


if __name__ == "__main__":
    main()
