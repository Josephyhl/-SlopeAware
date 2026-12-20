from dataclasses import replace
from pathlib import Path
from runpy import run_path

import numpy as np
import pandas as pd
import pytest

from slopeaware.roads.attributes import RoadInterval, SurfaceProfile
from slopeaware.simulation.geometry import generate_geometry
from slopeaware.simulation.surface_state import spatial_experiment, surface_experiments
from slopeaware.simulation.weather import START, generate_weather
from slopeaware.surface.features import surface_state_features
from slopeaware.surface.maintenance import MaintenanceEvent
from slopeaware.surface.simulation import simulate, simulate_route
from slopeaware.surface.state import SurfaceParameters, SurfaceState
from slopeaware.terrain.profile import RoadProfile


@pytest.fixture(scope="module")
def histories():
    return {k: c.run() for k, c in surface_experiments().items()}


def test_controls(histories):
    end = {k: h[-1].state for k, h in histories.items()}
    assert end["A"].accounted_water_mm == 0
    assert end["B"].fresh_snow_swe_mm == pytest.approx(12)
    assert end["B"].ice_swe_mm == end["B"].liquid_water_mm == 0
    assert end["C"].total_snow_depth_cm == 4
    assert end["C"].total_surface_water_equivalent_mm == 12
    assert end["D"].fresh_snow_swe_mm == pytest.approx(2.4)
    assert end["D"].cumulative_plowed_swe_mm == pytest.approx(9.6)
    assert end["E"].ice_swe_mm == pytest.approx(4)
    assert end["F"].liquid_water_mm == pytest.approx(3)
    assert sum(r.latent_heat_released_j_m2 for r in histories["E"]) == pytest.approx(-334000)
    assert sum(r.latent_heat_released_j_m2 for r in histories["F"]) == pytest.approx(668000)
    assert end["G_high"].cumulative_runoff_mm > end["G_low"].cumulative_runoff_mm
    assert end["G_low"].ice_swe_mm > end["G_high"].ice_swe_mm > 0
    assert end["H1"].cumulative_plowed_swe_mm == pytest.approx(8)
    assert end["H2"].cumulative_plowed_swe_mm == 0
    assert end["H1"].total_snow_depth_cm == end["I_late"].total_snow_depth_cm == pytest.approx(4)
    assert end["H2"].total_snow_depth_cm == end["I_none"].total_snow_depth_cm == pytest.approx(12)
    assert end["K"].total_snow_depth_cm is None
    assert histories["K"][-1].status == "missing_weather"


def test_every_step(histories):
    for history in histories.values():
        initial = history[0].state.accounted_water_mm
        for row in history:
            if row.status != "known":
                assert row.state.accounted_water_mm is None
                continue
            s = row.state
            assert (
                min(s.liquid_water_mm, s.fresh_snow_swe_mm, s.packed_snow_swe_mm, s.ice_swe_mm) >= 0
            )
            assert abs(initial + row.cumulative_precipitation_mm - s.accounted_water_mm) < 1e-9
            assert abs(row.water_mass_balance_error_mm) < 1e-9
            assert abs(row.energy_balance_error_j_m2) < 1e-6


def test_spatial():
    road, p, g, _, histories = spatial_experiment()
    states = {a: h[-1].state for a, h in histories.items()}
    assert [s.total_snow_depth_cm for s in states.values()] == pytest.approx([4, 8.8, 12])
    parts, r = surface_state_features(road, p, g, states, segment_length_m=73)
    assert r["avg_snow_depth_cm"] == pytest.approx(5.76)
    assert r["max_continuous_snow_distance_m"] == 1000
    assert r["snow_covered_stop_count"] == 2 and r["steep_uphill_snow_stop_count"] == 1
    assert sum(s["snow_covered_stop_count"] for s in parts) == 2
    assert parts[9]["avg_snow_depth_cm"] == pytest.approx((43 * 4 + 30 * 8.8) / 73)


def test_partial_ice():
    road = SurfaceProfile(
        100, (RoadInterval(0, 33.25, "gravel"), RoadInterval(33.25, 80, "dirt")), (0, 33.25, 50, 80)
    )
    p = RoadProfile([0, 40, 60, 100], [0, 0, 3, -1])
    g = generate_geometry(
        "sharp_curve", road_length_m=100, turn_radius_m=40, turn_angle_deg=np.rad2deg(100 / 40)
    )
    states = {0: SurfaceState.dry(START, 0), 33.25: SurfaceState(START, 0, 1, 0, 0, 1)}
    parts, r = surface_state_features(road, p, g, states)
    assert r["steep_curve_ice_distance_m"] == r["steep_curve_snow_distance_m"] == 40
    assert r["steep_downhill_ice_distance_m"] == r["steep_uphill_ice_distance_m"] == 20
    assert r["max_continuous_icy_distance_m"] == 46.75
    assert r["unknown_surface_state_distance_m"] == 20
    assert r["dry_distance_m"] == 33.25
    assert r["icy_stop_count"] == 2
    assert parts[1]["steep_uphill_icy_stop_count"] == 1
    assert r["unknown_surface_state_stop_count"] == 1


def test_material_overrides():
    w = generate_weather(duration_hours=1)
    road = SurfaceProfile(10, (RoadInterval(0, 5, "asphalt"),))
    p = SurfaceParameters(air_exchange_w_m2_k=0, drainage_per_hour=0)
    s = SurfaceState(START, 5, 0, 0, 5, 0, parameters=p)
    result = simulate_route(road, w, w.timestamp[-1], {0: s, 5: s})
    assert result[5][-1].state.liquid_water_mm is None
    alternative = simulate_route(
        road,
        w,
        w.timestamp[-1],
        {0: s, 5: s},
        materials={"unknown": replace(p, drainage_per_hour=1)},
    )
    assert alternative[5][-1].state.liquid_water_mm < alternative[0][-1].state.liquid_water_mm


def test_cutoff_and_missing_inputs():
    w = generate_weather(duration_hours=4)
    initial = SurfaceState.dry(START, -5)
    cutoff = w.timestamp[2]
    temp = w.air_temperature_c.copy()
    temp[3:] = 50
    altered = replace(w, air_temperature_c=temp)
    future = MaintenanceEvent(w.timestamp[3], "salting")
    assert simulate(w, cutoff, initial) == simulate(altered, cutoff, initial, events=[future])
    partial = simulate(w, cutoff + pd.Timedelta(minutes=5), initial)
    assert partial[-1].state.surface_temperature_c is None
    assert simulate(w, cutoff)[-1].state.total_snow_depth_cm is None
    temp[1] = np.nan
    assert (
        simulate(replace(w, air_temperature_c=temp), cutoff, initial)[-1].status
        == "missing_weather"
    )
    assert simulate(w, cutoff, initial, warmup_hours=1)[0].state.timestamp == w.timestamp[1]


@pytest.mark.parametrize("minutes", [1, 5, 15, 30, 60])
def test_timestep(minutes):
    cases = surface_experiments(minutes)
    for key, expected in [("B", 12), ("H1", 4), ("H2", 12)]:
        assert cases[key].run()[-1].state.total_snow_depth_cm == pytest.approx(expected, abs=1e-9)
    for key in ("G_high", "G_low"):
        final = cases[key].run()[-1].state
        assert final.accounted_water_mm == pytest.approx(12, abs=1e-9)


def test_csv(tmp_path):
    demo = run_path(str(Path(__file__).parents[1] / "scripts/demo_surface_state.py"))
    export = demo["export"]
    cases = surface_experiments(60)
    export(
        cases,
        {k: v.run() for k, v in cases.items()},
        spatial_experiment(60),
        pd.DataFrame(),
        root=tmp_path,
    )
    rows = pd.read_csv(tmp_path / "data/processed/surface_state_history.csv")
    assert not rows.duplicated(["road_id", "timestamp"]).any()
    last = rows.groupby("road_id").tail(1).set_index("road_id")
    assert pd.isna(last.loc["K", "total_snow_depth_cm"])
    assert last.loc["A", "total_snow_depth_cm"] == 0
    assert last.loc["K", "condition"] == "unknown"
    assert last.timestamp.str.endswith("+00:00").all()
