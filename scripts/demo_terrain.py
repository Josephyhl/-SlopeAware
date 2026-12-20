from argparse import ArgumentParser
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from slopeaware.simulation.roads import ROAD_TYPES, generate_road
from slopeaware.terrain.features import interval_grades, route_features, segment_features

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "outputs"
COLORS = ("#126487", "#b54b15")


def plot_profile(ax, profile, grade, color, label=None):
    if grade:
        ax.stairs(
            interval_grades(profile),
            profile.distance_m,
            baseline=None,
            color=color,
            label=label,
            linewidth=1.8,
        )
    else:
        ax.plot(profile.distance_m, profile.elevation_m, color=color, label=label, linewidth=2)
    ax.grid(axis="x", color="#e0e6ea")
    ax.margins(x=0)


def grade_guides(ax, threshold):
    ax.axhline(0, color="#637480", linewidth=1, zorder=0)
    for value in (-threshold, threshold):
        ax.axhline(value, color="#a24451", linewidth=1, linestyle="--", zorder=0)


def save(fig, name):
    fig.savefig(OUTPUT / name, dpi=220)
    plt.close(fig)


def figures(roads, threshold):
    for grade, name in [(False, "terrain_profiles.png"), (True, "grade_profiles.png")]:
        fig, axes = plt.subplots(7, 1, sharex=True, figsize=(9, 11), layout="constrained")
        title = f"Signed grade   |   dashed lines at ±{threshold:g}%" if grade else "Elevation"
        fig.suptitle(title, fontsize=16)
        for ax, key in zip(axes, ROAD_TYPES):
            ax.set_title(key.replace("_", " ").capitalize(), loc="left", fontsize=11)
            if grade:
                grade_guides(ax, threshold)
            plot_profile(ax, roads[key], grade, COLORS[0])
        lower, upper = np.array([ax.get_ylim() for ax in axes]).T
        for ax in axes:
            ax.set_ylim(lower.min(), upper.max())
        axes[-1].set_xlabel("Horizontal distance (m)")
        fig.supylabel("Signed grade (%)" if grade else "Elevation (m)")
        save(fig, name)

    fig, (top, bottom) = plt.subplots(2, 1, sharex=True, figsize=(8, 6), layout="constrained")
    fig.suptitle("Same 5 m gain over 100 m, different climbs", fontsize=16)
    grade_guides(bottom, threshold)
    for key, color in zip(("Road A", "Road B"), COLORS):
        plot_profile(top, roads[key], False, color, key)
        plot_profile(bottom, roads[key], True, color)
    top.legend(frameon=False)
    top.set_ylabel("Elevation (m)")
    bottom.set_ylabel("Signed grade (%)")
    bottom.set_title(f"Dashed lines at ±{threshold:g}%", loc="left", fontsize=10)
    bottom.set_xticks([0, 25, 50, 75, 100])
    bottom.set_xlabel("Horizontal distance (m)")
    save(fig, "road_comparison.png")


def main():
    parser = ArgumentParser()
    parser.add_argument("--steep-threshold-pct", type=float, default=8)
    threshold = parser.parse_args().steep_threshold_pct
    roads = {key: generate_road(key) for key in ROAD_TYPES}
    roads["Road A"] = generate_road("constant_uphill", road_length_m=100, grade_pct=5)
    roads["Road B"] = generate_road("custom", road_length_m=100, segments=[(75, 0), (25, 20)])
    points, segments, routes = [], [], []
    for key, profile in roads.items():
        points.append(
            pd.DataFrame(
                {
                    "road_id": key,
                    "distance_m": profile.distance_m,
                    "elevation_m": profile.elevation_m,
                }
            )
        )
        segments.extend(
            {"road_id": key, **row}
            for row in segment_features(profile, steep_threshold_pct=threshold)
        )
        routes.append({"road_id": key, **route_features(profile, steep_threshold_pct=threshold)})
    routes = pd.DataFrame(routes)
    raw = ROOT / "data/raw"
    processed = ROOT / "data/processed"
    for folder in (raw, processed, OUTPUT):
        folder.mkdir(parents=True, exist_ok=True)
    pd.concat(points).to_csv(raw / "synthetic_road_profiles.csv", index=False)
    pd.DataFrame(segments).to_csv(processed / "segment_features.csv", index=False)
    routes.to_csv(processed / "route_features.csv", index=False)
    columns = [
        "road_id",
        "avg_grade_pct",
        "max_uphill_grade_pct",
        "max_downhill_grade_pct",
        "grade_std_pct",
        "elevation_gain_m",
        "steep_distance_m",
    ]
    print(routes[columns].to_string(index=False, float_format="{:.2f}".format))
    plt.rcParams.update(
        {
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.spines.left": False,
            "axes.spines.bottom": False,
            "text.color": "#20374a",
            "axes.labelcolor": "#20374a",
        }
    )
    figures(roads, threshold)


if __name__ == "__main__":
    main()
