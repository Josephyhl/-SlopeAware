from dataclasses import asdict
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.patches import Patch

from slopeaware.roads.features import (
    forward_grade,
    surface_route_features,
    surface_segment_features,
)
from slopeaware.simulation.surfaces import SCENARIOS, controlled_roads, generate_surface
from slopeaware.terrain.features import interval_grades, steep_mask

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs"
MATERIAL = {"asphalt": "#325873", "gravel": "#c79b52"}
PLOW = {True: "#307889", False: "#bc662f", None: "#dadde1"}
INK = "#21384b"


def export(profile, geometry, roads, root):
    intervals, stops, segments, routes = [], [], [], []
    for key, surface in roads.items():
        for s in surface.intervals:
            intervals.append(
                dict(
                    road_id=key,
                    start_distance_m=s.start_distance_m,
                    end_distance_m=s.end_distance_m,
                    surface_material=s.surface_material.value,
                    **asdict(s.attributes),
                    **asdict(s.policy),
                    **asdict(s.observation),
                )
            )
        for location in surface.stop_locations_m or ():
            stops.append(
                dict(
                    road_id=key,
                    distance_m=location,
                    forward_grade_pct=forward_grade(profile, location),
                )
            )
        segments.extend(
            {"road_id": key, **row} for row in surface_segment_features(surface, profile, geometry)
        )
        routes.append(
            {
                "road_id": key,
                "has_stop_sign": surface.has_stop_sign,
                **surface_route_features(surface, profile, geometry),
            }
        )
    raw = root / "data/raw"
    processed = root / "data/processed"
    raw.mkdir(parents=True, exist_ok=True)
    processed.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(intervals).to_csv(
        raw / "synthetic_surface_profiles.csv", index=False, na_rep="unknown"
    )
    pd.DataFrame(stops, columns=["road_id", "distance_m", "forward_grade_pct"]).to_csv(
        raw / "synthetic_stop_locations.csv", index=False, na_rep="unknown"
    )
    pd.DataFrame(segments).to_csv(
        processed / "surface_segment_features.csv", index=False, na_rep="unknown"
    )
    table = pd.DataFrame(routes).set_index("road_id")
    table.to_csv(processed / "surface_route_features.csv", na_rep="unknown")
    return table


def band(ax, roads, material=False):
    palette = MATERIAL if material else PLOW
    for i, surface in enumerate(roads.values()):
        for section in surface.intervals:
            value = section.surface_material if material else section.observation.is_plowed
            ax.barh(
                i,
                section.end_distance_m - section.start_distance_m,
                left=section.start_distance_m,
                color=palette[value],
                height=0.68,
                edgecolor="#7f8790" if value is None else "none",
                hatch="////" if value is None else None,
            )
        for stop in surface.stop_locations_m or ():
            ax.scatter(stop, i, marker="8", color=INK, edgecolor="white", s=115, zorder=4)
    ax.set_yticks(range(len(roads)), [f"Road {key}" for key in roads])
    ax.invert_yaxis()
    ax.set(xlim=(0, 500), xlabel="Horizontal distance (m)")
    labels = ["Asphalt", "Gravel"] if material else ["Plowed", "Unplowed", "Unknown"]
    handles = [
        Patch(facecolor=c, label=label, hatch="////" if value is None else None)
        for (value, c), label in zip(palette.items(), labels)
    ]
    if any(s.has_stop_sign for s in roads.values()):
        handles.append(plt.Line2D([], [], color=INK, marker="8", ls="", label="Stop sign"))
    ax.legend(
        handles=handles,
        ncol=len(handles),
        loc="upper center",
        bbox_to_anchor=(0.5, -0.18),
        frameon=False,
    )


def save(fig, name):
    fig.savefig(OUT / name, dpi=220)
    plt.close(fig)


def figures(profile, cases, table):
    OUT.mkdir(exist_ok=True)
    plt.rcParams.update(
        {
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.spines.left": False,
            "text.color": INK,
            "axes.labelcolor": INK,
        }
    )
    d = profile.distance_m
    grades = interval_grades(profile)
    for material, title, name in [
        (True, "Surface material", "road_surface_profiles.png"),
        (False, "Plowing in the preceding 24 hours", "maintenance_profiles.png"),
    ]:
        fig, (top, bottom) = plt.subplots(
            2, 1, figsize=(10, 6.5), layout="constrained", height_ratios=(1, 3), sharex=True
        )
        fig.suptitle(title, fontsize=16)
        if material:
            top.plot(d, profile.elevation_m, color=INK, lw=2)
            top.set_ylabel("Elevation (m)")
        else:
            top.stairs(grades, d, baseline=None, color=INK, lw=2)
            top.axhline(8, ls="--", color="0.5", lw=1)
            top.set_ylabel("Grade (%)")
        band(bottom, cases, material)
        save(fig, name)

    fig, axes = plt.subplots(2, 1, sharex=True, sharey=True, figsize=(10, 6), layout="constrained")
    fig.suptitle("Same climb, different stop locations", fontsize=16)
    for ax, key in zip(axes, "GH"):
        surface = cases[key]
        stop = surface.stop_locations_m[0]
        ax.stairs(grades, d, color=INK, lw=2, baseline=None)
        for section in surface.intervals:
            if section.observation.is_plowed is False:
                selected = steep_mask(grades, 8)
                for a, b in zip(d[:-1][selected], d[1:][selected]):
                    left = max(a, section.start_distance_m)
                    right = min(b, section.end_distance_m)
                    if right > left:
                        ax.axvspan(left, right, color="#f1d6bc", lw=0, zorder=0)
        grade = forward_grade(profile, stop)
        ax.scatter(stop, grade, marker="8", s=120, color="#71538b", edgecolor="white", zorder=4)
        ax.set(
            title=f"Road {key}   ·   stop at {stop} m   ·   next 10 m at {grade:.0f}%",
            ylabel="Grade (%)",
            ylim=(-2, 15),
            xlim=(0, 500),
        )
    axes[-1].set_xlabel("Horizontal distance (m)")
    fig.legend(
        handles=[
            Patch(color="#f1d6bc", label="Steep and unplowed"),
            plt.Line2D([], [], marker="8", color="#71538b", ls="", label="Stop sign"),
        ],
        loc="outside lower center",
        ncol=2,
        frameon=False,
    )
    save(fig, "surface_terrain_comparison.png")

    fig, (top, bottom) = plt.subplots(2, 1, figsize=(10, 6.8), layout="constrained")
    fig.suptitle("Plowing across the route and within the 100 m climb", fontsize=15)
    band(top, {key: cases[key] for key in "DEF"})
    bottom.set_title("Plowing on the steep section from 300 to 400 m", fontsize=12)
    for i, key in enumerate("DEF"):
        row = table.loc[key]
        no = row.steep_unplowed_distance_m
        missing = row.steep_unknown_plowing_distance_m
        for state, value in [
            (True, row.steep_distance_m - no - missing),
            (False, no),
            (None, missing),
        ]:
            if value:
                bottom.barh(
                    i,
                    value,
                    height=0.65,
                    color=PLOW[state],
                    hatch="////" if state is None else None,
                    edgecolor="0.5",
                )
    bottom.set_yticks([0, 1, 2], ["Road D", "Road E", "Road F"])
    bottom.invert_yaxis()
    bottom.set(xlim=(0, 100), xlabel="Distance on climb (m)")
    save(fig, "unknown_maintenance_comparison.png")


def main():
    profile, geometry, cases = controlled_roads()
    presets = {key: generate_surface(key, 500) for key in SCENARIOS}
    table = export(profile, geometry, cases | presets, ROOT)
    columns = [
        "unpaved_distance_m",
        "unplowed_distance_m",
        "steep_unpaved_distance_m",
        "steep_unplowed_distance_m",
        "steep_unknown_plowing_distance_m",
        "steep_uphill_stop_count",
        "max_uphill_grade_at_stop_pct",
    ]
    print(table.loc[list(cases), columns].to_string(float_format="{:.2f}".format))
    figures(profile, cases, table)


if __name__ == "__main__":
    main()
