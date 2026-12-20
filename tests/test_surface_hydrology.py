from dataclasses import replace

import pytest

from slopeaware.simulation.weather import START, PrecipitationEvent, generate_weather
from slopeaware.surface.hydrology import redistribute
from slopeaware.surface.simulation import simulate
from slopeaware.surface.state import SurfaceParameters, SurfaceState


def test_compaction():
    p = SurfaceParameters(hourly_compaction_fraction=0.25)
    s = SurfaceState(START, -5, 12, 0, 0, 0, parameters=p)
    once = redistribute(s, 1)
    twice = redistribute(redistribute(s, 0.5), 0.5)
    assert once.fresh_snow_swe_mm == 9
    assert twice.total_snow_depth_cm == pytest.approx(10)
    assert twice.total_surface_water_equivalent_mm == pytest.approx(12)


def test_sinks_and_salt():
    p = SurfaceParameters(
        retention_mm=1, drainage_per_hour=2, infiltration_per_hour=1, salt_washoff_fraction=0.5
    )
    s = SurfaceState(START, 1, 0, 0, 10, 0, 10, parameters=p)
    r = redistribute(s, 100)
    assert r.liquid_water_mm == 1
    assert r.cumulative_runoff_mm == 6
    assert r.cumulative_infiltration_mm == 3
    assert r.surface_salt_mass_g_m2 == 5.5
    assert r.cumulative_salt_removed_g_m2 == 4.5
    assert r.accounted_water_mm == 10
    assert redistribute(replace(s, surface_temperature_c=-1), 1).cumulative_infiltration_mm == 0


def test_mixed_precipitation_and_prescribed_temperature():
    p = SurfaceParameters(hourly_compaction_fraction=0, drainage_per_hour=0)
    w = generate_weather(
        duration_hours=1,
        snow_to_liquid_ratio=20,
        events=(PrecipitationEvent(0, 1, 4, "mixed", 0.5, 0.25),),
    )
    s = simulate(
        w, w.timestamp[-1], SurfaceState.dry(START, 0, p), prescribed_temperature=lambda t: 1
    )[-1].state
    assert s.surface_temperature_c == 1
    assert s.liquid_water_mm == pytest.approx(2)
    assert s.fresh_snow_swe_mm == pytest.approx(2)
    assert s.ice_swe_mm == 0
