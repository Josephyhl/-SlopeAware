from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import Normalize
from mpl_toolkits.mplot3d.art3d import Line3DCollection

from slopeaware.simulation.geometry import GEOMETRY_TYPES, generate_geometry
from slopeaware.simulation.roads import generate_road
from slopeaware.terrain.curvature import (
    geometry_route_features,
    geometry_segment_features,
    interval_curvature,
    sharp_mask,
)
from slopeaware.terrain.features import (
    interval_grades,
    route_features,
    segment_features,
    steep_mask,
)

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs"
BLUE = "#195a82"
ORANGE = "#c44a17"
PURPLE = "#774993"


def experiments():
    settings = dict(road_length_m=200, sampling_interval_m=1)
    straight = generate_geometry("straight", **settings)
    curve = generate_geometry(
        "sharp_curve",
        turn_radius_m=30,
        turn_angle_deg=90,
        extra_samples_m=(20, 50, 85, 115),
        **settings,
    )
    settings["sampling_interval_m"] = 200
    uphill = generate_road("constant_uphill", grade_pct=10, **settings)

    def climb(start):
        return generate_road(
            "custom", segments=[(start, 0), (30, 15), (170 - start, 0)], **settings
        )

    return {
        "A": (straight, uphill),
        "B": (curve, uphill),
        "C": (curve, generate_road("flat", **settings)),
        "D": (curve, climb(85)),
        "E": (curve, climb(20)),
    }


def export(roads):
    samples, segments, routes = [], [], []
    for key, (road, profile) in roads.items():
        frame = pd.DataFrame(
            road.coordinates_3d(profile), columns=["distance_m", "x_m", "y_m", "elevation_m"]
        )
        frame.insert(0, "road_id", key)
        samples.append(frame)
        for terrain, geometry in zip(
            segment_features(profile), geometry_segment_features(road, profile), strict=True
        ):
            segments.append({"road_id": key, **terrain, **geometry})
        routes.append(
            {"road_id": key, **route_features(profile), **geometry_route_features(road, profile)}
        )
    data = ROOT / "data"
    pd.concat(samples).to_csv(data / "raw/synthetic_road_geometry.csv", index=False)
    pd.DataFrame(segments).to_csv(data / "processed/geometry_segment_features.csv", index=False)
    table = pd.DataFrame(routes).set_index("road_id")
    table.to_csv(data / "processed/geometry_route_features.csv")
    columns = [
        "avg_grade_pct",
        "max_uphill_grade_pct",
        "elevation_gain_m",
        "min_turn_radius_m",
        "sharp_curve_distance_m",
        "steep_curve_distance_m",
        "steep_curve_ratio",
    ]
    print(table.loc[list("ABCDE"), columns].to_string(float_format="{:.4f}".format))


def save(fig, name):
    fig.savefig(OUT / name, dpi=220)
    plt.close(fig)


def overview(presets):
    for curvature in (False, True):
        fig, axes = plt.subplots(2, 4, figsize=(13, 6.8), layout="constrained")
        for ax, (name, (road, _)) in zip(axes.flat, presets.items()):
            ax.set_title(name.replace("_", " ").capitalize(), loc="left", fontsize=11)
            ax.grid(color="#e3e8eb")
            if curvature:
                ax.axhline(0, color="0.6", lw=0.8)
                for y in [-0.02, 0.02]:
                    ax.axhline(y, color=ORANGE, ls="--", lw=1)
                ax.stairs(interval_curvature(road), road.distance_m, baseline=None, color=BLUE)
                ax.set(xlim=(0, 400), ylim=(-0.06, 0.06))
            else:
                ax.plot(road.x_m, road.y_m, color=BLUE, lw=2)
                ax.scatter(0, 0, color=ORANGE, s=22, zorder=3)
                ax.set_aspect("equal")
                ax.set_xlim(road.x_m.min() - 20, road.x_m.min() + 420)
                ax.set_ylim(road.y_m.min() - 20, road.y_m.min() + 420)
        note = axes.flat[-1]
        note.axis("off")
        note.text(
            0.05,
            0.55,
            "Positive = left turn\nNegative = right turn\n\nDashed lines mark\na 50 m radius."
            if curvature
            else "400 m roads\nOrange marks the start.\n\nStart along +x.\nEqual scales.",
            transform=note.transAxes,
            va="center",
            linespacing=1.5,
        )
        fig.supxlabel("Horizontal distance (m)" if curvature else "Local x (m)")
        fig.supylabel("Signed curvature (1/m)" if curvature else "Local y (m)")
        fig.suptitle("Curvature along the road" if curvature else "Horizontal road geometry")
        save(fig, "curvature_profiles.png" if curvature else "road_geometry.png")


def comparison(cases):
    fig, axes = plt.subplots(5, 2, figsize=(10, 8), layout="constrained", sharex=True)
    axes[0, 0].set_title("Signed grade (%)")
    axes[0, 1].set_title("Signed curvature (1/m)")
    for (key, (road, profile)), (left, right) in zip(cases.items(), axes):
        left.set_ylabel(f"Road {key}")
        grades = interval_grades(profile)
        k = interval_curvature(road)
        left.stairs(grades, profile.distance_m, baseline=None, color=BLUE)
        right.stairs(k, road.distance_m, baseline=None, color=PURPLE)
        left.set(ylim=(-2, 18), yticks=[0, 8, 15])
        right.set(ylim=(-0.005, 0.04), yticks=[0, 0.02, 0.04])
        d = road.coordinates_3d(profile)[:, 0]
        for ax, threshold in ((left, 8), (right, 0.02)):
            ax.axhline(threshold, color="0.5", ls="--", lw=1)
            ax.set_xlim(0, 200)
            ax.grid(axis="x", color=".9")
        overlap = (
            steep_mask(grades, 8)[np.searchsorted(profile.distance_m, d[:-1], "right") - 1]
            & sharp_mask(k, 50)[np.searchsorted(road.distance_m, d[:-1], "right") - 1]
        )
        for ax in (left, right):
            ax.fill_between(
                d,
                0,
                np.r_[overlap, False].astype(float),
                step="post",
                transform=ax.get_xaxis_transform(),
                color=ORANGE,
                alpha=0.2,
            )
    fig.supxlabel("Horizontal distance (m)")
    fig.suptitle("Orange shading marks simultaneous steep grade and sharp curvature")
    save(fig, "terrain_geometry_comparison.png")


def view_3d(cases):
    fig = plt.figure(figsize=(11, 5.5), layout="constrained")
    axes = []
    for i, key in enumerate("DE", 1):
        road, profile = cases[key]
        xyz = road.coordinates_3d(profile)
        grades = abs(interval_grades(profile))
        values = grades[np.searchsorted(profile.distance_m, xyz[:-1, 0], "right") - 1]
        ax = fig.add_subplot(1, 2, i, projection="3d")
        axes.append(ax)
        lines = Line3DCollection(
            np.stack((xyz[:-1, 1:], xyz[1:, 1:]), axis=1),
            cmap="viridis",
            norm=Normalize(0, 15),
            linewidth=4,
        )
        lines.set_array(values)
        ax.add_collection3d(lines)
        ax.set(
            xlim=(0, 110),
            ylim=(0, 110),
            zlim=(300, 305),
            xlabel="x (m)",
            ylabel="y (m)",
            zlabel="Elevation (m)",
            title=f"Road {key}   ·   climb on " + ("curve" if i == 1 else "straight"),
        )
        ax.set_box_aspect((110, 110, 40))
        ax.view_init(25, -55)
    fig.colorbar(
        lines, ax=axes, orientation="horizontal", shrink=0.5, label="Absolute grade (%)", pad=0.08
    )
    fig.suptitle("Same 4.5 m gain over 200 m   ·   vertical scale exaggerated 8×")
    save(fig, "road_3d.png")


def main():
    OUT.mkdir(exist_ok=True)
    plt.rcParams.update(
        {
            "axes.spines.top": False,
            "axes.spines.right": False,
            "text.color": "#20374a",
            "axes.labelcolor": "#20374a",
        }
    )
    presets = {}
    for name in GEOMETRY_TYPES:
        road = generate_geometry(name)
        profile = generate_road(
            "mixed_mountain_road" if name == "mixed_mountain_road" else "flat",
            road_length_m=400,
            sampling_interval_m=2 if name == "mixed_mountain_road" else 400,
        )
        presets[name] = (road, profile)
    cases = experiments()
    export({**presets, **cases})
    overview(presets)
    comparison(cases)
    view_3d(cases)


if __name__ == "__main__":
    main()
