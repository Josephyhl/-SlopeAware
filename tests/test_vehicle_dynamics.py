from dataclasses import replace
from math import inf, isnan

import numpy as np
import pandas as pd
import pytest

from slopeaware.friction.model import FrictionEstimate
from slopeaware.roads.attributes import RoadInterval, SurfaceProfile
from slopeaware.roads.maintenance import MaintenanceObservation
from slopeaware.simulation.geometry import generate_geometry
from slopeaware.simulation.roads import generate_road
from slopeaware.simulation.vehicle import (
    BASE,
    CONTROLS,
    fixed_friction,
    terrain_controls,
    winter_road,
    winter_run,
)
from slopeaware.simulation.weather import START, PrecipitationEvent, generate_weather
from slopeaware.surface.state import SurfaceState
from slopeaware.terrain.curvature import interval_curvature
from slopeaware.vehicle.configuration import Assumptions
from slopeaware.vehicle.dynamics import dynamics
from slopeaware.vehicle.features import historical_dynamics, route_dynamics
from slopeaware.vehicle.uncertainty import sample_dynamics, statistics


@pytest.fixture(scope="module")
def road():
    return winter_road()


def test_terrain_interaction():
    d, e = dict(terrain_controls()).values()
    for key in ("max_local_grade_pct", "min_normalized_traction_margin"):
        assert d[2][key] == pytest.approx(e[2][key])
    assert d[2]["max_combined_utilization"] > 1 > e[2]["max_combined_utilization"]
    assert 85 <= d[2]["max_combined_utilization_start_m"] < 115
    assert d[2]["combined_capacity_exceeded_distance_m"] == pytest.approx(30)


def test_winter_integration(road):
    intervals, (rows, segments, route, stops) = winter_run(road)
    assert [i.state.total_snow_depth_cm for i in intervals] == pytest.approx([4, 8.8, 12])
    assert [s["distance_m"] for s in stops] == [700, 950]
    assert stops[0]["surface_material"] == "gravel"
    assert route["dynamics_coverage_ratio"] == 1
    assert route["min_normalized_traction_margin"] == pytest.approx(0.018)
    assert route["min_theoretical_grade_pct"] == pytest.approx(12.2)
    assert route["max_local_grade_pct"] == pytest.approx(12)
    assert route["min_remaining_clearance_mm"] == pytest.approx(20)
    assert route["max_snow_clearance_ratio_start_m"] == 900
    assert route["max_combined_utilization"] == max(r["max_combined_utilization"] for r in segments)
    assert sum(s["length_m"] for s in segments) == 1000
    assert rows[0]["is_plowed"] and rows[-1]["is_plowed"] is False
    assert (
        rows[0]["available_traction_lower_n"]
        < rows[0]["available_traction_force_n"]
        < rows[0]["available_traction_upper_n"]
    )


def test_unknown_evidence(road):
    _, (rows, _, summary, _) = winter_run(road, mode="evidence_only")
    assert summary["dynamics_coverage_ratio"] == 0
    assert summary["unknown_dynamics_distance_m"] == 1000
    assert isnan(summary["combined_capacity_exceeded_distance_m"])
    assert rows[0]["braking_status"] == "unknown"
    assert rows[0]["snow_depth_mm"] == pytest.approx(40)


def test_partial_coverage_and_exact_splits(road):
    surface, profile, geometry, time, _ = road
    surface = replace(surface, stop_locations_m=(13.75, 1000))
    intervals, _ = winter_run(road)
    intervals[:1] = [
        replace(intervals[0], end_distance_m=33.25, estimate=FrictionEstimate()),
        replace(intervals[0], start_distance_m=33.25),
    ]
    args = (BASE, intervals, surface, profile, geometry, time, 5)
    with pytest.raises(ValueError):
        route_dynamics(*args)
    rows, segments, summary, stops = route_dynamics(*args, mode="synthetic")
    assert {13.75, 33.25} <= {r["end_distance_m"] for r in rows}
    assert summary["unknown_dynamics_distance_m"] == 33.25
    assert summary["dynamics_coverage_ratio"] == 0.96675
    assert segments[0]["dynamics_coverage_ratio"] == 0.335
    assert isnan(stops[-1]["hill_start_grade_pct"])
    assert summary["hill_start_margin_n_coverage_ratio"] == 0
    intervals[0] = replace(intervals[0], state=SurfaceState.dry(START, -5))
    with pytest.raises(ValueError):
        route_dynamics(*args, mode="synthetic")


def test_independent_controls(road):
    def summary(v):
        return winter_run(road, v)[1][2]

    base = summary(BASE)
    mass, clearance, drive, tire = [
        summary(CONTROLS[x]) for x in ("mass_only", "clearance_only", "drive_only", "tire_only")
    ]
    assert (
        base["max_combined_utilization"]
        == mass["max_combined_utilization"]
        == clearance["max_combined_utilization"]
    )
    assert clearance["min_remaining_clearance_mm"] > base["min_remaining_clearance_mm"]
    assert drive["max_braking_distance_m"] == base["max_braking_distance_m"]
    assert drive["max_lateral_utilization"] == base["max_lateral_utilization"]
    assert tire["max_braking_distance_m"] != base["max_braking_distance_m"]
    for r in (drive, tire):
        assert r["min_normalized_traction_margin"] > base["min_normalized_traction_margin"]


def test_historical_cutoff():
    w = generate_weather(duration_hours=4, events=(PrecipitationEvent(0, 2, 2, "snow"),))
    cutoff = w.timestamp[2]
    future = replace(w, air_temperature_c=[*w.air_temperature_c[:3], 20, 25])
    obs = MaintenanceObservation(True, hours_since_plowing=3, observation_time=w.timestamp[-1])

    def run(weather, record, history=()):
        section = RoadInterval(0, 100, "asphalt", observation=record, history=history)
        surface = SurfaceProfile(100, (section,))
        rows, _, _, stops = historical_dynamics(
            BASE,
            "route",
            surface,
            generate_road("flat", road_length_m=100),
            generate_geometry("straight", road_length_m=100),
            weather,
            cutoff,
            {0: SurfaceState.dry(START, -5)},
            5,
            mode="synthetic",
        )
        assert stops is None
        return pd.DataFrame(rows)

    initial = run(w, MaintenanceObservation())
    pd.testing.assert_frame_equal(initial, run(future, obs))
    past = replace(obs, observation_time=cutoff, hours_since_plowing=1)
    plowed = run(future, obs, (past,))
    assert plowed.is_plowed.all() and plowed.snow_depth_mm.max() < initial.snow_depth_mm.min()


def test_shared_draws_and_unknowns(road):
    intervals, _ = winter_run(road)
    params = Assumptions(0.6, 0.02)
    sites = [(i.estimate, params, -30, 0) for i in intervals] + [(FrictionEstimate(), params, 0, 0)]
    a, b, _, missing = sample_dynamics(BASE, sites, 10)
    repeat = sample_dynamics(BASE, sites, 10)[0]
    for field in a:
        np.testing.assert_array_equal(a[field], repeat[field])
    key = "available_traction_force_n"
    np.testing.assert_array_equal(np.argsort(a[key]), np.argsort(b[key]))
    stats = statistics(a)
    assert 0 < stats["no_finite_stop_fraction"] < 1
    assert stats["braking_distance_m_p95"] == inf
    assert stats["braking_distance_m_p05"] < stats["braking_distance_m_median"] < inf
    assert isnan(statistics(missing)["no_finite_stop_fraction"])
    assert statistics(missing)["unknown_scenario_fraction"] == 1
    assert isnan(statistics(missing)["combined_exceeded_fraction_of_known"])


def test_csv_round_trip(tmp_path):
    results = [
        dynamics(BASE, f, Assumptions(0.7, 0), -40, 0, 10)
        for f in (fixed_friction(0.3), FrictionEstimate(), fixed_friction(0.5))
    ]
    path = tmp_path / "braking.csv"
    frame = pd.DataFrame(results)
    frame.to_csv(path, index=False)
    loaded = pd.read_csv(path)
    pd.testing.assert_frame_equal(frame, loaded, check_dtype=False)
    assert list(loaded.braking_status) == ["no_finite_stop", "unknown", "finite"]
    assert loaded.braking_distance_m[0] == inf and isnan(loaded.braking_distance_m[1])


@pytest.mark.parametrize("speed", [5, 10])
def test_deficit_distances_and_location(road, speed):
    surface, profile, geometry, time, _ = road
    intervals, _ = winter_run(road)
    low = replace(BASE, ground_clearance_mm=90)
    intervals = [replace(i, estimate=fixed_friction(0.05)) for i in intervals]
    _, _, s, _ = route_dynamics(
        low,
        intervals,
        surface,
        profile,
        geometry,
        time,
        speed,
        mode="synthetic",
        parameters=Assumptions(0.6, 0),
    )
    assert s["traction_deficit_distance_m"] == pytest.approx(400)
    assert s["braking_deficit_distance_m"] == pytest.approx(200)
    assert s["max_braking_distance_m"] == inf
    assert s["max_braking_distance_m_start_m"] == 800
    assert s["clearance_exceeded_distance_m"] == 100
    # Phase 3 curvature also has nonzero transition intervals just outside the arc.
    limit = 0.05 * 9.80665 * np.cos(np.arctan(0.12))
    exceeded = speed**2 * abs(interval_curvature(geometry)) > limit
    expected = np.diff(geometry.distance_m)[exceeded].sum()
    assert s["lateral_capacity_exceeded_distance_m"] == pytest.approx(expected)
    if speed == 5:
        assert expected == pytest.approx(15 * np.pi)
    else:
        assert expected > 15 * np.pi
