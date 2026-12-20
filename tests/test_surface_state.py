from dataclasses import replace

import pytest

from slopeaware.simulation.weather import START
from slopeaware.surface.classification import classify
from slopeaware.surface.state import SurfaceParameters, SurfaceState


@pytest.mark.parametrize(
    "kwargs",
    [
        {"liquid_water_mm": -1},
        {"surface_temperature_c": float("nan")},
        {"ice_swe_mm": float("inf")},
        {"fresh_snow_swe_mm": -1},
        {"surface_salt_mass_g_m2": -1},
        {"timestamp": START.replace(tzinfo=None)},
    ],
)
def test_invalid_state(kwargs):
    with pytest.raises(ValueError):
        replace(SurfaceState.dry(START, -5), **kwargs)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"timestep_minutes": 0},
        {"air_exchange_w_m2_k": -1},
        {"solar_absorptivity": 1.2},
        {"packed_density_kg_m3": 80},
        {"fresh_plow_fraction": 2},
        {"retention_mm": -1},
        {"drainage_per_hour": float("nan")},
        {"heat_capacity_j_m2_k": 0},
        {"relaxation_hours": 0},
    ],
)
def test_parameters(kwargs):
    with pytest.raises(ValueError):
        SurfaceParameters(**kwargs)


@pytest.mark.parametrize(
    "stores,expected",
    [
        ((0, 0, 0, 0), "dry"),
        ((0, 0, 1, 0), "wet"),
        ((1, 0, 0, 0), "fresh_snow"),
        ((0, 1, 0, 0), "packed_snow"),
        ((0, 0, 0, 1), "ice"),
        ((1, 0, 1, 0), "slush"),
        ((1, 0, 1, 1), "mixed"),
        ((None, 0, 0, 0), "unknown"),
    ],
)
def test_categories(stores, expected):
    state = SurfaceState(START, -5, *stores)
    flags = classify(state)
    assert flags["condition"] == expected
    if expected == "mixed":
        assert flags["has_ice"] and flags["has_mixed_water_and_snow"]
        assert state.total_surface_water_equivalent_mm == 3
        assert state.liquid_water_fraction == pytest.approx(1 / 3)


def test_depth_and_threshold():
    state = SurfaceState(START, 0, 12, 12, 0, 0.917)
    assert state.fresh_snow_depth_cm == 12 and state.packed_snow_depth_cm == 4
    assert state.ice_thickness_mm == pytest.approx(1)
    assert (
        classify(replace(state, parameters=SurfaceParameters(threshold_mm=1)))["has_ice"] is False
    )
