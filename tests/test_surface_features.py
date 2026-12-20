import csv
from dataclasses import replace
from pathlib import Path
from runpy import run_path

import numpy as np
import pytest

from slopeaware.roads.attributes import RoadAttributes, RoadInterval, SurfaceProfile
from slopeaware.roads.features import (
    forward_grade,
    surface_route_features,
    surface_segment_features,
)
from slopeaware.roads.maintenance import MaintenanceObservation
from slopeaware.simulation.geometry import generate_geometry
from slopeaware.simulation.surfaces import SCENARIOS, controlled_roads, generate_surface
from slopeaware.terrain.profile import RoadProfile


@pytest.mark.parametrize(
    "key,expected",
    [
        ("A", (0, 0, 0, 0, 0, 500)),
        ("B", (500, 0, 100, 0, 0, 0)),
        ("C", (500, 500, 100, 100, 0, 0)),
        ("D", (100, 100, 100, 100, 0, 400)),
        ("E", (100, 100, 0, 0, 0, 400)),
        ("F", (100, 0, 100, 0, 100, 400)),
        ("G", (100, 100, 100, 100, 0, 400)),
        ("H", (100, 100, 100, 100, 0, 400)),
    ],
)
def test_controlled(key, expected):
    profile, geometry, cases = controlled_roads()
    stats = surface_route_features(cases[key], profile, geometry)
    assert [
        stats[k]
        for k in (
            "total_distance_m",
            "max_uphill_grade_pct",
            "avg_grade_pct",
            "elevation_gain_m",
            "steep_distance_m",
        )
    ] == pytest.approx([500, 12, 2.4, 12, 100])
    assert (
        tuple(
            stats[k + "_distance_m"]
            for k in (
                "unpaved",
                "unplowed",
                "steep_unpaved",
                "steep_unplowed",
                "steep_unknown_plowing",
                "salted",
            )
        )
        == expected
    )
    assert stats["steep_uphill_stop_count"] == int(key == "G")
    if key in "GH":
        assert stats["max_uphill_grade_at_stop_pct"] == pytest.approx(12 if key == "G" else 0)
    if key == "F":
        assert stats["unknown_plowing_distance_m"] == 100
        assert stats["steep_curve_unknown_plowing_distance_m"] == pytest.approx(15 * np.pi)
        assert np.isnan(stats["max_grade_on_unplowed_pct"])
    if key == "A":
        assert np.isnan(stats["max_curvature_on_unpaved_per_m"])


@pytest.mark.parametrize("key", [*"ABCDEFGH", *SCENARIOS])
def test_reconciliation(key):
    profile, geometry, cases = controlled_roads()
    surface = cases[key] if key in cases else generate_surface(key, 500)
    route = surface_route_features(surface, profile, geometry)
    parts = surface_segment_features(surface, profile, geometry, segment_length_m=43)
    for row in [route, *parts]:
        total = row.get("length_m", row.get("total_distance_m"))
        for group in [
            ("paved", "unpaved", "unknown_surface"),
            ("plowed", "unplowed", "unknown_plowing"),
            ("private", "public", "unknown_ownership"),
        ]:
            assert sum(row[k + "_distance_m"] for k in group) == pytest.approx(total)
        assert all(0 <= v <= 1 for k, v in row.items() if k.endswith("_ratio"))
        assert row["steep_unplowed_distance_m"] <= min(
            row["steep_distance_m"], row["unplowed_distance_m"]
        )
    for k in parts[0]:
        if k.endswith(("_distance_m", "stop_count", "stop_sign_count")) and not k.startswith(
            ("max_", "start_", "end_")
        ):
            assert sum(row[k] for row in parts) == pytest.approx(route[k])


def test_partial_overlap_and_continuity():
    profile = RoadProfile([0, 30, 70, 100], [0, 0, -4, -4])
    geometry = generate_geometry(
        "sharp_curve",
        road_length_m=100,
        turn_radius_m=40,
        turn_angle_deg=np.rad2deg(100 / 40),
        sampling_interval_m=7,
    )
    attr = RoadAttributes(is_private=True)
    obs = MaintenanceObservation(False)
    surface = SurfaceProfile(
        100,
        (
            RoadInterval(15.2, 42.3, "dirt", attr, observation=obs),
            RoadInterval(42.3, 63.7, "gravel", attr, observation=obs),
        ),
    )
    r = surface_route_features(surface, profile, geometry)
    assert r["surface_transition_count"] == 3
    assert r["maintenance_transition_count"] == 2
    assert r["steep_gravel_distance_m"] == pytest.approx(21.4)
    assert r["steep_dirt_distance_m"] == pytest.approx(12.3)
    assert r["steep_downhill_unplowed_distance_m"] == pytest.approx(33.7)
    assert r["steep_curve_unplowed_distance_m"] == pytest.approx(33.7)
    assert r["steep_unknown_surface_distance_m"] == pytest.approx(6.3)
    for key in ("private", "unpaved", "unplowed"):
        assert r[f"longest_{key}_section_m"] == pytest.approx(48.5)
    assert r["max_continuous_steep_unplowed_distance_m"] == pytest.approx(33.7)
    assert (
        surface_route_features(surface, profile, geometry, sharp_radius_m=25)[
            "sharp_unpaved_distance_m"
        ]
        == 0
    )
    assert (
        surface_route_features(surface, profile, geometry, steep_threshold_pct=11)[
            "steep_unplowed_distance_m"
        ]
        == 0
    )


def test_stop_windows():
    profile = RoadProfile([0, 50, 55, 100], [0, 0, 1, -3.5])
    geometry = generate_geometry("straight", road_length_m=100)
    surface = SurfaceProfile(100, stop_locations_m=(45, 50, 99, 100))
    a, b = surface_segment_features(surface, profile, geometry)
    assert a["stop_sign_count"] == 1 and b["stop_sign_count"] == 3
    assert a["max_uphill_grade_at_stop_pct"] == pytest.approx(10)
    assert b["steep_downhill_stop_count"] == 1
    assert forward_grade(profile, 50, 5) == pytest.approx(20)
    assert forward_grade(profile, 99) == pytest.approx(-10)
    assert np.isnan(forward_grade(profile, 100))
    assert np.isnan(
        surface_route_features(replace(surface, stop_locations_m=None), profile, geometry)[
            "stop_sign_count"
        ]
    )
    with pytest.raises(ValueError):
        replace(surface, stop_locations_m=(101,))


def test_csv_round_trip(tmp_path):
    export = run_path(str(Path(__file__).parents[1] / "scripts/demo_surface.py"))["export"]
    p, g, cases = controlled_roads()
    export(p, g, cases, tmp_path)
    with (tmp_path / "data/raw/synthetic_surface_profiles.csv").open() as file:
        rows = list(csv.DictReader(file))
    decode = {"True": True, "False": False, "unknown": None}
    assert [decode[row["is_plowed"]] for row in rows] == [
        part.observation.is_plowed for road in cases.values() for part in road.intervals
    ]
    with (tmp_path / "data/raw/synthetic_stop_locations.csv").open() as file:
        assert [(row["road_id"], float(row["distance_m"])) for row in csv.DictReader(file)] == [
            ("G", 320),
            ("H", 200),
        ]
